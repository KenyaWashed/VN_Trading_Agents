"""Production v8.2 `Momentum-Rotation Autopilot` – event-driven account state machine.

Architecture (deliberately different from the vectorised v10 research engine):

    daily close ──► signal (vote / risk-adj momentum) ──► preset target weights
                │                                       │
                │   weekly rebalance OR trend-break exit │
                ▼                                       ▼
    risk governor: vol-target x soft DD floor (rolling 252d peak) x monthly stop x news throttle
                ▼
    order router: unit rounding, venue minimum notional, fees/taxes ──► next-open fills (backtest)
                                                                     └► limit tickets (live)

The news throttle can only *reduce* exposure (never increases risk on headlines). The monthly stop
flattens the book after a month-to-date loss beyond the preset limit and re-arms on the 1st session of
the next month. Leverage is disabled by default (spot only, ``max_gross = 1``).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.v8_multimarket.multimarket_feed import SPEC_BY_SYMBOL, MultiMarketBundle
from vn_rsi.v82_production.presets import DEFAULT_PRESET, PRESETS, ProductionPreset
from vn_rsi.v82_production.signals import compute_signal_frame, target_weights_row

PRODUCTION_POOLS: tuple[str, ...] = ("US_MACRO_MSCI", "SAFE_HAVEN_MACRO", "CRYPTO_SPOT_24_7")
NEWS_THROTTLE = {"RISK_OFF_DEFENSIVE": 0.5, "NEUTRAL_QUALITY_SCALP": 1.0, "RISK_ON_SELECTIVE": 1.0}


@dataclass
class AccountState:
    cash_vnd: float
    units: dict[str, float] = field(default_factory=dict)
    nav_history: list[float] = field(default_factory=list)  # rolling window for the soft DD floor
    month_key: str = ""
    month_start_nav: float = 0.0
    month_stopped: bool = False
    last_rebalance_date: str = ""
    last_mark_date: str = ""

    def nav(self, prices: dict[str, float]) -> float:
        return self.cash_vnd + sum(u * prices.get(s, 0.0) for s, u in self.units.items())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> AccountState:
        return AccountState(
            cash_vnd=float(d.get("cash_vnd", 0.0)),
            units={str(k): float(v) for k, v in dict(d.get("units", {})).items()},
            nav_history=[float(x) for x in d.get("nav_history", [])][-252:],
            month_key=str(d.get("month_key", "")),
            month_start_nav=float(d.get("month_start_nav", 0.0)),
            month_stopped=bool(d.get("month_stopped", False)),
            last_rebalance_date=str(d.get("last_rebalance_date", "")),
            last_mark_date=str(d.get("last_mark_date", "")),
        )


@dataclass
class OrderTicket:
    symbol: str
    display_name: str
    side: str  # BUY | SELL
    units: float
    ref_price_vnd: float
    limit_price_vnd: float
    notional_vnd: float
    current_weight: float
    target_weight: float
    reason_vi: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MomentumRotationAutopilot:
    def __init__(
        self,
        bundle: MultiMarketBundle,
        preset: ProductionPreset | str = DEFAULT_PRESET,
        *,
        venue_min_order_vnd: float | None = None,
        extra_slippage_bps: float = 3.0,
    ) -> None:
        self.preset = PRESETS[preset] if isinstance(preset, str) else preset
        self.venue_min_order_vnd = venue_min_order_vnd
        self.extra_slippage_bps = extra_slippage_bps
        frames = []
        for sym, df in bundle.bars_by_symbol.items():
            spec = SPEC_BY_SYMBOL.get(sym)
            if spec is None or spec.market_pool not in PRODUCTION_POOLS or len(df) < 260:
                continue
            sub = df[["date", "open_vnd", "close_vnd"]].copy()
            sub["date"] = pd.to_datetime(sub["date"]).dt.normalize()
            sub["symbol"] = sym
            frames.append(sub)
        long = pd.concat(frames, ignore_index=True)
        long = long[long["date"].dt.dayofweek < 5]
        close = long.pivot_table(index="date", columns="symbol", values="close_vnd").sort_index()
        # `printed` = the asset really traded that session; `tradable` = listed & not stale (printed within
        # the last 5 sessions), so US holidays / partial crypto-only bars do not wipe US assets from the book.
        self.printed = close.notna()
        self.tradable = self.printed.astype(float).rolling(5, min_periods=1).max().astype(bool)
        self.close = close.ffill()
        self.open = long.pivot_table(index="date", columns="symbol", values="open_vnd").reindex_like(close).fillna(self.close)
        self.symbols = [str(c) for c in self.close.columns]
        sig = compute_signal_frame(self.close)
        self.vote, self.ram, self.vol, self.rets = sig["vote"], sig["ram"], sig["vol"], sig["rets"]
        self._r = self.rets.to_numpy(dtype=float)
        self.dates = pd.DatetimeIndex(self.close.index)
        iso = self.dates.isocalendar()
        wk = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()
        self.last_of_week = np.ones(len(wk), dtype=bool)
        self.last_of_week[:-1] = wk[:-1] != wk[1:]

    # ------------------------------------------------------------------ helpers
    def _cost_rate(self, sym: str, side: str) -> float:
        spec = SPEC_BY_SYMBOL[sym]
        bps = spec.one_way_cost_bps + self.extra_slippage_bps + (spec.sell_tax_bps if side == "SELL" else 0.0)
        return bps / 10_000.0

    def _min_order(self, sym: str) -> float:
        spec = SPEC_BY_SYMBOL[sym]
        return max(spec.min_order_vnd, self.venue_min_order_vnd or 0.0)

    def _round_units(self, sym: str, units: float) -> float:
        step = SPEC_BY_SYMBOL[sym].min_lot_units
        return math.floor(abs(units) / step) * step * (1.0 if units >= 0 else -1.0)

    def _book_vol(self, w: pd.Series, t: int) -> float:
        lo = max(0, t - 59)
        if t + 1 - lo < 20:
            return 1.0
        wv = w.reindex(self.symbols).fillna(0.0).to_numpy()
        nz = np.flatnonzero(np.abs(wv) > 1e-12)
        if len(nz) == 0:
            return 1.0
        window = self._r[lo : t + 1][:, nz]
        cov = np.atleast_2d(np.cov(window.T)) * 252.0
        wn = wv[nz]
        return float(math.sqrt(max(float(wn @ cov @ wn), 1e-10)))

    # ------------------------------------------------------------------ decision
    def decide(
        self,
        t: int,
        state: AccountState,
        nav: float,
        *,
        news_tone: str | None = None,
        force_rebalance: bool = False,
    ) -> tuple[pd.Series, dict[str, Any]]:
        """Target *exposure* weights (fractions of NAV) decided at close of session ``t``."""
        p = self.preset
        d = self.dates[t]
        info: dict[str, Any] = {"date": str(d.date())}
        mk = f"{d.year}-{d.month:02d}"
        if state.month_key != mk:
            state.month_key, state.month_start_nav, state.month_stopped = mk, nav, False
        mtd = nav / max(state.month_start_nav, 1e-9) - 1.0
        if mtd <= -p.monthly_stop:
            state.month_stopped = True
        info["month_to_date"] = round(mtd, 4)
        info["monthly_stop_active"] = state.month_stopped

        base = target_weights_row(self.vote.iloc[t], self.ram.iloc[t], self.vol.iloc[t], self.tradable.iloc[t], p)
        held = [s for s, u in state.units.items() if abs(u) > 0]
        trend_break = [s for s in held if float(self.vote.iloc[t].get(s, 0.0)) <= 0.0]
        # On the latest bar the next session is unknown -> live rule: rebalance on Friday closes.
        week_end = bool(self.last_of_week[t]) if t < len(self.dates) - 1 else bool(d.dayofweek == 4)
        rebalance_day = week_end or force_rebalance or not state.last_rebalance_date
        info["rebalance_day"] = rebalance_day
        info["trend_break_exits"] = trend_break

        if base.sum() > 0:
            scale = min(p.max_gross, p.target_vol / max(self._book_vol(base, t), 1e-6))
        else:
            scale = 0.0
        hist = state.nav_history[-252:] or [nav]
        peak = max(max(hist), nav)
        floor = (1.0 - p.dd_budget) * peak
        gz = float(np.clip((nav - floor) / (p.dd_budget * nav), p.min_participation, 1.0))
        throttle = NEWS_THROTTLE.get(news_tone or "", 1.0)
        expo = 0.0 if state.month_stopped else scale * gz * throttle
        info.update({"vol_scale": round(scale, 3), "dd_floor_mult": round(gz, 3), "news_throttle": throttle,
                     "gross_exposure": round(expo, 3), "rolling_peak_nav": round(peak, 2)})
        target = base * expo
        if not rebalance_day and not state.month_stopped:
            # Between weekly rebalances keep current weights except forced trend-break exits.
            prices = self.close.iloc[t].fillna(0.0)
            cur = pd.Series({s: state.units.get(s, 0.0) * float(prices[s]) / max(nav, 1e-9) for s in self.symbols})
            for s in trend_break:
                cur[s] = 0.0
            # still respect the drawdown governor: shrink, never grow, between rebalances
            cur_sum = float(cur.sum())
            info["derisk"] = bool(cur_sum > 1.25 * expo + 1e-9 or trend_break)
            if cur_sum > expo + 1e-9 and cur_sum > 0:
                cur *= expo / cur_sum
            target = cur
        return target.reindex(self.symbols).fillna(0.0), info

    # ------------------------------------------------------------------ execution
    def _execute(
        self, state: AccountState, target_w: pd.Series, prices: pd.Series, nav_ref: float, date_str: str,
        trades: list[dict[str, Any]], open_today: set[str] | None = None,
    ) -> float:
        """Trade towards ``target_w`` at ``prices`` (sells first). Returns total fees paid.

        Symbols not in ``open_today`` (market closed that session) are left untouched.
        """
        fees = 0.0
        cur_val = {s: state.units.get(s, 0.0) * float(prices[s]) for s in self.symbols}
        cur_w = pd.Series({s: v / max(nav_ref, 1e-9) for s, v in cur_val.items()})
        if float((target_w - cur_w).abs().sum()) <= self.preset.rebalance_band and not (
            target_w.sum() == 0 and cur_w.sum() > 0
        ):
            # inside no-trade band, except mandatory full exits
            exits = [s for s in self.symbols if target_w[s] == 0 and cur_w[s] > 0]
            if not exits:
                return 0.0
            target_w = cur_w.copy()
            for s in exits:
                target_w[s] = 0.0
        orders = sorted(self.symbols, key=lambda s: target_w[s] - cur_w[s])  # sells first
        for s in orders:
            px = float(prices[s])
            if px <= 0 or (open_today is not None and s not in open_today):
                continue
            delta_val = (target_w[s] - cur_w[s]) * nav_ref
            side = "BUY" if delta_val > 0 else "SELL"
            full_exit = side == "SELL" and target_w[s] == 0
            if abs(delta_val) < self._min_order(s) and not (full_exit and state.units.get(s, 0.0) > 0):
                continue
            rate = self._cost_rate(s, side)
            if side == "BUY":
                spend = min(delta_val, state.cash_vnd / (1.0 + rate))
                units = self._round_units(s, spend / px)
                if units <= 0 or units * px < self._min_order(s):
                    continue
                fee = units * px * rate
                state.cash_vnd -= units * px + fee
                state.units[s] = state.units.get(s, 0.0) + units
            else:
                have = state.units.get(s, 0.0)
                units = have if full_exit else min(have, self._round_units(s, -delta_val / px))
                if units <= 0:
                    continue
                fee = units * px * rate
                state.cash_vnd += units * px - fee
                state.units[s] = have - units
                if state.units[s] <= 1e-12:
                    state.units.pop(s, None)
            fees += fee
            trades.append({"date": date_str, "symbol": s, "side": side, "units": round(units, 8),
                           "price_vnd": round(px, 2), "fee_vnd": round(fee, 2)})
        return fees

    # ------------------------------------------------------------------ backtest
    def backtest(self, *, capital_vnd: float = 100_000.0, start: str = "2020-01-01", end: str | None = None) -> dict[str, Any]:
        state = AccountState(cash_vnd=capital_vnd)
        t0 = int(np.searchsorted(self.dates.values, np.datetime64(pd.Timestamp(start))))
        t1 = len(self.dates) if end is None else int(np.searchsorted(self.dates.values, np.datetime64(pd.Timestamp(end)), side="right"))
        hist: deque[float] = deque(maxlen=252)
        equity: list[tuple[pd.Timestamp, float]] = []
        trades: list[dict[str, Any]] = []
        fees_total = 0.0
        pending: pd.Series | None = None
        pending_nav = capital_vnd
        stop_events = 0
        for t in range(max(t0, 1), t1):
            d = self.dates[t]
            carry: pd.Series | None = None
            if pending is not None:
                opens = self.open.iloc[t].fillna(0.0)
                nav_open = state.nav(opens.to_dict())
                # scale target by NAV at the open (weights are fractions of NAV)
                open_today = {s for s in self.symbols if bool(self.printed.iloc[t][s])}
                fees_total += self._execute(state, pending, opens, nav_open if nav_open > 0 else pending_nav, str(d.date()), trades,
                                            open_today=open_today)
                # Orders for markets closed today (e.g. US holidays) are carried to the next session.
                closed = [s for s in self.symbols if s not in open_today]
                if any(abs(float(pending[s]) * nav_open - state.units.get(s, 0.0) * float(opens[s])) >= self._min_order(s)
                       for s in closed):
                    carry = pending
                pending = None
            closes = self.close.iloc[t].fillna(0.0)
            nav = state.nav(closes.to_dict())
            hist.append(nav)
            state.nav_history = list(hist)
            was_stopped = state.month_stopped
            target, info = self.decide(t, state, nav)
            if state.month_stopped and not was_stopped:
                stop_events += 1
            if info["rebalance_day"] or info.get("derisk") or state.month_stopped:
                if info["rebalance_day"]:
                    state.last_rebalance_date = str(d.date())
                pending, pending_nav = target, nav
            elif carry is not None:
                pending = carry
            equity.append((d, nav))
        eq = pd.Series([v for _, v in equity], index=[k for k, _ in equity]) / capital_vnd
        return {"preset": self.preset.to_dict(), "equity": eq, "trades": trades, "fees_vnd": round(fees_total, 2),
                "monthly_stop_events": stop_events, "final_state": state.to_dict()}

    # ------------------------------------------------------------------ live plan
    def live_plan(
        self,
        state: AccountState,
        *,
        news_tone: str | None = None,
        as_of: str | None = None,
        force_rebalance: bool = False,
    ) -> dict[str, Any]:
        t = len(self.dates) - 1 if as_of is None else int(np.searchsorted(self.dates.values, np.datetime64(pd.Timestamp(as_of)), side="right")) - 1
        # Decide on the last *complete* session (>= half of the universe printed), not a partial
        # crypto-only bar of today or a US holiday.
        counts = self.printed.sum(axis=1).to_numpy()
        while t > 0 and counts[t] < 0.5 * len(self.symbols):
            t -= 1
        closes = self.close.iloc[t].fillna(0.0)
        nav = state.nav(closes.to_dict())
        as_of_str = str(self.dates[t].date())
        if state.last_mark_date != as_of_str:
            state.nav_history = (state.nav_history + [nav])[-252:]
            state.last_mark_date = as_of_str
        target, info = self.decide(t, state, nav, news_tone=news_tone, force_rebalance=force_rebalance)
        cur_w = pd.Series({s: state.units.get(s, 0.0) * float(closes[s]) / max(nav, 1e-9) for s in self.symbols})
        tickets: list[OrderTicket] = []
        warnings: list[str] = []
        inside_band = float((target - cur_w).abs().sum()) <= self.preset.rebalance_band
        mandatory_exit = {s for s in self.symbols if target[s] == 0 and cur_w[s] > 0}
        for s in self.symbols:
            if inside_band and s not in mandatory_exit:
                continue
            dw = float(target[s] - cur_w[s])
            notional = abs(dw) * nav
            if notional < 1.0:
                continue
            spec = SPEC_BY_SYMBOL[s]
            px = float(closes[s])
            side = "BUY" if dw > 0 else "SELL"
            if notional < self._min_order(s) and not (side == "SELL" and target[s] == 0):
                warnings.append(f"{s}: lệnh {notional:,.0f}₫ nhỏ hơn mức tối thiểu sàn {self._min_order(s):,.0f}₫ – bỏ qua.")
                continue
            limit = px * (1.003 if side == "BUY" else 0.997)
            units = self._round_units(s, notional / px)
            if s in trend_break_set(info):
                reason = "Thoát vị thế: xu hướng đa khung đã gãy (vote ≤ 0)."
            elif side == "BUY":
                reason = (f"Động lượng mạnh: vote={float(self.vote.iloc[t][s]):+.2f}, điểm động lượng điều chỉnh rủi ro="
                          f"{float(self.ram.iloc[t][s]):+.2f}.")
            else:
                reason = "Giảm tỷ trọng theo tái cân bằng tuần / quản trị rủi ro."
            tickets.append(OrderTicket(s, spec.display_name, side, round(units, 8), round(px, 2), round(limit, 2),
                                       round(notional, 0), round(float(cur_w[s]), 4), round(float(target[s]), 4), reason))
        ranking = (
            pd.DataFrame({"vote": self.vote.iloc[t], "ram": self.ram.iloc[t], "vol": self.vol.iloc[t], "close_vnd": closes})
            .sort_values("ram", ascending=False)
            .head(8)
        )
        return {
            "as_of": str(self.dates[t].date()),
            "preset": self.preset.to_dict(),
            "nav_vnd": round(nav, 0),
            "governor": info,
            "target_weights": {s: round(float(w), 4) for s, w in target.items() if w > 1e-4},
            "current_weights": {s: round(float(w), 4) for s, w in cur_w.items() if w > 1e-4},
            "tickets": [tk.to_dict() for tk in tickets],
            "warnings": warnings,
            "momentum_ranking": [
                {"symbol": str(i), "display_name": SPEC_BY_SYMBOL[str(i)].display_name, "vote": round(float(r.vote), 2),
                 "risk_adj_mom": round(float(r.ram), 2), "vol_ann": round(float(r.vol), 3), "close_vnd": round(float(r.close_vnd), 2)}
                for i, r in ranking.iterrows()
            ],
        }


def trend_break_set(info: dict[str, Any]) -> set[str]:
    return set(info.get("trend_break_exits", []))
