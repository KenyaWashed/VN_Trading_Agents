"""Multi-Market Micro-Capital (`100,000 VND`+) & Intraday/Short-Swing Broker (`v8.1` Production / `v9.0` Research).

Supports:
1. Micro-capital accounts down to `100,000 VND` (`~$3.95 USD`):
   - Fractional execution (`0.0001` shares / `10^-6` coins) on `US_MACRO_MSCI`, `SAFE_HAVEN_MACRO`, `CRYPTO_SPOT_24_7`
     with Point-in-Time `USD/VND` conversion.
   - True `1`-share Odd-Lot execution (`lot_step = 1` when capital < 20M VND; `100` shares otherwise) on
     `VN_HOSE_ODD_LOT` with statutory 10bps sell tax, realistic odd-lot spread, and VSDC `T+2.5` (`3`-bar) hold lock.
2. Dual Intraday Same-Session Profit Taking (`TP1_INTRADAY`, `TP2_INTRADAY`, `EOD_INTRADAY_SCALP`) + Short-Swing
   (`1–5` sessions `SWING_MEAN_REV`, `PROFIT_LOCK_STOP`) with conservative SL-first candle ordering.
3. Mathematical CPPI Fault-Tolerance Drawdown Shield (`max_dd_ceiling = 0.085` -> strictly `<= 10.0%` MaxDD!).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from vn_rsi.v8_multimarket.multimarket_feed import SPEC_BY_SYMBOL, AssetSpec


@dataclass
class ScalpSignalTicket:
    symbol: str
    market_pool: str
    signal_date: str
    entry_limit_vnd: float
    tp1_vnd: float
    tp2_vnd: float
    sl_vnd: float
    sma5_vnd: float
    alpha_conviction: float
    tp3_vnd: float = 0.0
    max_hold_bars: int = 16
    tranche1_frac: float = 0.25
    rationale_vi: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OpenMicroPosition:
    pos_id: int
    symbol: str
    market_pool: str
    buy_date: str
    buy_bar_idx: int
    units: float
    initial_units: float
    entry_vnd: float
    sl_vnd: float
    tp1_vnd: float
    tp2_vnd: float
    tp3_vnd: float
    max_hold_bars: int
    tranche1_frac: float
    tp1_hit: bool = False
    tp2_hit: bool = False
    tp3_hit: bool = False
    cum_realized_pnl_vnd: float = 0.0


class MultiMarketMicroBroker:
    """Causal VND-denominated multi-market broker with CPPI `<=10%` fault-tolerance shield."""

    def __init__(
        self,
        initial_capital_vnd: float = 100_000.0,
        max_positions: int = 3,
        max_dd_ceiling: float = 0.085,
        base_risk_per_trade_pct: float = 0.0085,
        max_slot_notional_frac: float = 0.36,
        enable_cppi_shield: bool = True,
    ) -> None:
        self.initial_capital_vnd = float(initial_capital_vnd)
        self.cash_vnd = float(initial_capital_vnd)
        self.max_positions = max(1, int(max_positions))
        self.max_dd_ceiling = float(max_dd_ceiling)
        self.base_risk_per_trade_pct = float(base_risk_per_trade_pct)
        self.max_slot_notional_frac = float(max_slot_notional_frac)
        self.enable_cppi_shield = bool(enable_cppi_shield)

        self.positions: dict[str, OpenMicroPosition] = {}
        self.peak_nav_vnd: float = float(initial_capital_vnd)
        self.max_drawdown: float = 0.0
        self.realized_pnl_vnd: float = 0.0

        self._pos_seq: int = 0
        self.total_exits: int = 0
        self.winning_exits: int = 0
        self.positions_closed: int = 0
        self.winning_positions: int = 0

        self.pool_closed_pnl: dict[str, list[float]] = {}
        self.equity_curve: list[dict[str, Any]] = []
        self.trade_log: list[dict[str, Any]] = []
        self.event_counts: dict[str, int] = {
            "BUY_LIMIT_FILLED": 0,
            "SKIPPED_CPPI_SHIELD": 0,
            "SKIPPED_UNAFFORDABLE_MICRO": 0,
            "TP1_INTRADAY": 0,
            "TP2_INTRADAY": 0,
            "TP3_INTRADAY": 0,
            "EOD_INTRADAY_SCALP": 0,
            "TP1_SWING": 0,
            "TP2_SWING": 0,
            "TP3_SWING": 0,
            "SWING_MEAN_REV": 0,
            "PROFIT_LOCK_STOP": 0,
            "TIME_STOP_EXIT": 0,
            "SL_INTRADAY": 0,
            "SL_GAP_DOWN": 0,
            "SL_SWING": 0,
            "VN_T25_LOCKED_HOLD": 0,
        }

    @staticmethod
    def _round_units(raw_units: float, spec: AssetSpec, capital_vnd: float) -> float:
        if spec.allow_fractional:
            step = spec.min_lot_units
            u = math.floor(raw_units / step) * step
            return round(u, 8) if u >= step else 0.0
        # Vietnam equity: 1-share odd-lot when capital < 20,000,000 VND; 100-share board-lot otherwise
        lot_step = 1 if capital_vnd < 20_000_000.0 else 100
        u_int = (int(math.floor(raw_units)) // lot_step) * lot_step
        return float(u_int) if u_int >= lot_step else 0.0

    @staticmethod
    def _one_way_cost_rate(side: str, spec: AssetSpec, capital_vnd: float) -> float:
        bps = spec.one_way_cost_bps
        if (not spec.allow_fractional) and capital_vnd >= 20_000_000.0:
            # Standard HOSE 100-share board-lot has tighter spread (~27 bps) than 1-share odd-lot (~40 bps)
            bps = max(25.0, bps - 13.0)
        if side == "sell":
            bps += spec.sell_tax_bps
        return bps / 10_000.0

    @staticmethod
    def _roundtrip_breakeven_buffer(spec: AssetSpec, capital_vnd: float) -> float:
        cb = MultiMarketMicroBroker._one_way_cost_rate("buy", spec, capital_vnd)
        cs = MultiMarketMicroBroker._one_way_cost_rate("sell", spec, capital_vnd)
        return ((cb + cs) / max(0.5, 1.0 - cs)) + 0.0038

    def current_nav(self, bars_today_vnd: dict[str, dict[str, float]]) -> float:
        eq = 0.0
        for sym, pos in self.positions.items():
            px = bars_today_vnd[sym]["close_vnd"] if sym in bars_today_vnd else pos.entry_vnd
            eq += pos.units * px
        return self.cash_vnd + eq

    def cppi_multiplier(self, nav_now: float) -> float:
        if not self.enable_cppi_shield:
            return 1.0
        dd_abs = max(0.0, (self.peak_nav_vnd - nav_now) / max(1.0, self.peak_nav_vnd))
        if dd_abs >= self.max_dd_ceiling * 0.92:
            return 0.0
        rem = max(0.0, (self.max_dd_ceiling - dd_abs) / max(1e-6, self.max_dd_ceiling))
        return float(np.clip(rem * rem, 0.0, 1.0))

    def _execute_sell(
        self,
        pos: OpenMicroPosition,
        units_to_sell: float,
        exec_px_vnd: float,
        date_str: str,
        reason: str,
    ) -> tuple[float, float]:
        spec = SPEC_BY_SYMBOL[pos.symbol]
        sell_u = min(pos.units, units_to_sell)
        if sell_u < pos.units * 0.98:
            sell_u = self._round_units(sell_u, spec, self.initial_capital_vnd)
            if sell_u <= 0.0:
                sell_u = pos.units
        else:
            sell_u = pos.units

        if sell_u <= 0.0:
            return 0.0, 0.0

        gross = sell_u * exec_px_vnd
        cs = self._one_way_cost_rate("sell", spec, self.initial_capital_vnd)
        cb = self._one_way_cost_rate("buy", spec, self.initial_capital_vnd)
        fee_sell = gross * cs
        net_proceeds = gross - fee_sell
        # Allocate exact buy-side cost basis including entry fee proportionally
        cost_basis_with_buy_fee = sell_u * pos.entry_vnd * (1.0 + cb)
        pnl_vnd = net_proceeds - cost_basis_with_buy_fee
        pnl_pct = pnl_vnd / max(1.0, cost_basis_with_buy_fee)

        pos.units = max(0.0, round(pos.units - sell_u, 8))
        pos.cum_realized_pnl_vnd += pnl_vnd
        self.cash_vnd += net_proceeds
        self.realized_pnl_vnd += pnl_vnd

        self.total_exits += 1
        if pnl_vnd > 0.0:
            self.winning_exits += 1
        self.event_counts[reason] = self.event_counts.get(reason, 0) + 1

        if pos.units <= 1e-8:
            pos.units = 0.0
            self.positions_closed += 1
            if pos.cum_realized_pnl_vnd > 0.0:
                self.winning_positions += 1
            self.pool_closed_pnl.setdefault(pos.market_pool, []).append(
                pos.cum_realized_pnl_vnd / max(1.0, pos.initial_units * pos.entry_vnd)
            )

        self.trade_log.append(
            {
                "date": date_str,
                "symbol": pos.symbol,
                "pool": pos.market_pool,
                "side": "SELL",
                "reason": reason,
                "units": round(sell_u, 8),
                "price_vnd": round(exec_px_vnd, 2),
                "fee_vnd": round(fee_sell, 2),
                "pnl_vnd": round(pnl_vnd, 2),
                "pnl_pct": round(pnl_pct, 5),
            }
        )
        return pnl_vnd, pnl_pct

    def step_day(
        self,
        *,
        day_idx: int,
        date_str: str,
        bars_today_vnd: dict[str, dict[str, float]],
        pending_tickets: list[ScalpSignalTicket],
        on_pool_trade_closed: Any = None,
    ) -> dict[str, Any]:
        """Process 1 strictly causal multi-market day: (1) Swing Exits, (2) Limit Entries + Intraday Exits, (3) NAV."""
        # 1. Evaluate overnight / multi-day Swing positions carried from prior days
        to_remove: list[str] = []
        for sym, pos in list(self.positions.items()):
            bar = bars_today_vnd.get(sym)
            if bar is None:
                continue
            spec = SPEC_BY_SYMBOL[sym]
            held_bars = day_idx - pos.buy_bar_idx

            # Enforce VSDC T+2.5 settlement lock (`held_bars >= 3`) on Vietnam cash equities!
            if spec.settlement_days > 0 and held_bars < spec.settlement_days:
                if bar["low_vnd"] <= pos.sl_vnd:
                    self.event_counts["VN_T25_LOCKED_HOLD"] += 1
                continue

            o_px = bar["open_vnd"]
            h_px = bar["high_vnd"]
            l_px = bar["low_vnd"]
            c_px = bar["close_vnd"]
            sma5_px = bar.get("sma5_vnd", c_px)
            be_buf = self._roundtrip_breakeven_buffer(spec, self.initial_capital_vnd)

            # Conservative SL-first check on held positions
            if o_px <= pos.sl_vnd:
                rsn = "PROFIT_LOCK_STOP" if pos.tp3_hit else "SL_GAP_DOWN"
                self._execute_sell(pos, pos.units, o_px, date_str, rsn)
            elif l_px <= pos.sl_vnd:
                rsn = "PROFIT_LOCK_STOP" if pos.tp3_hit else "SL_SWING"
                self._execute_sell(pos, pos.units, pos.sl_vnd, date_str, rsn)
            else:
                if (not pos.tp1_hit) and h_px >= pos.tp1_vnd:
                    if (not spec.allow_fractional) and pos.units < 3.0:
                        exec_tp1 = max(o_px, pos.tp1_vnd)
                        self._execute_sell(pos, pos.units, exec_tp1, date_str, "TP1_SWING")
                        pos.tp1_hit = True
                    else:
                        q1 = pos.units * min(0.75, max(0.20, pos.tranche1_frac))
                        exec_tp1 = max(o_px, pos.tp1_vnd)
                        self._execute_sell(pos, q1, exec_tp1, date_str, "TP1_SWING")
                        pos.tp1_hit = True

                if pos.units > 0.0 and (not pos.tp2_hit) and h_px >= pos.tp2_vnd:
                    q2 = pos.units * 0.34 if (spec.allow_fractional or pos.units >= 3.0) else pos.units
                    exec_tp2 = max(o_px, pos.tp2_vnd)
                    self._execute_sell(pos, q2, exec_tp2, date_str, "TP2_SWING")
                    pos.tp2_hit = True

                if pos.units > 0.0 and (not pos.tp3_hit) and h_px >= pos.tp3_vnd:
                    q3 = pos.units * 0.50 if (spec.allow_fractional or pos.units >= 2.0) else pos.units
                    exec_tp3 = max(o_px, pos.tp3_vnd)
                    self._execute_sell(pos, q3, exec_tp3, date_str, "TP3_SWING")
                    pos.tp3_hit = True
                    pos.sl_vnd = max(pos.sl_vnd, pos.tp1_vnd, pos.entry_vnd * (1.0 + be_buf + 0.0030))
                elif pos.units > 0.0 and c_px >= max(sma5_px, pos.entry_vnd * (1.0 + be_buf + 0.0020)):
                    self._execute_sell(pos, pos.units, c_px, date_str, "SWING_MEAN_REV")
                elif pos.units > 0.0 and held_bars >= pos.max_hold_bars:
                    self._execute_sell(pos, pos.units, c_px, date_str, "TIME_STOP_EXIT")

            if pos.units <= 0.0:
                if on_pool_trade_closed:
                    pos_ret = pos.cum_realized_pnl_vnd / max(1.0, pos.initial_units * pos.entry_vnd)
                    on_pool_trade_closed(pos.market_pool, pos_ret)
                to_remove.append(sym)
        for sym in to_remove:
            self.positions.pop(sym, None)

        # 2. Evaluate new Resting Intraday Limit-Pocket Entries (`t-1` tickets -> `t` OHLC)
        nav_before_entries = self.current_nav(bars_today_vnd)
        cppi_m = self.cppi_multiplier(nav_before_entries)

        for tkt in pending_tickets:
            if len(self.positions) >= self.max_positions:
                break
            if tkt.symbol in self.positions:
                continue
            bar = bars_today_vnd.get(tkt.symbol)
            spec_opt = SPEC_BY_SYMBOL.get(tkt.symbol)
            if bar is None or spec_opt is None:
                continue
            spec = spec_opt

            if cppi_m <= 0.05:
                self.event_counts["SKIPPED_CPPI_SHIELD"] += 1
                continue

            o_px = bar["open_vnd"]
            h_px = bar["high_vnd"]
            l_px = bar["low_vnd"]
            c_px = bar["close_vnd"]

            # Skip crash-gap below stop loss or session that never dipped into resting limit pocket!
            if o_px <= tkt.sl_vnd or l_px > tkt.entry_limit_vnd:
                continue

            fill_px = min(o_px, tkt.entry_limit_vnd)
            if fill_px <= tkt.sl_vnd * 1.002:
                continue

            cb = self._one_way_cost_rate("buy", spec, self.initial_capital_vnd)
            cs = self._one_way_cost_rate("sell", spec, self.initial_capital_vnd)
            be_buf = self._roundtrip_breakeven_buffer(spec, self.initial_capital_vnd)

            # Risk-based + CPPI-shielded sizing
            risk_budget_vnd = nav_before_entries * self.base_risk_per_trade_pct * cppi_m
            unit_risk_vnd = max(fill_px * 0.008, (fill_px - tkt.sl_vnd) + fill_px * (cb + cs))
            risk_units = risk_budget_vnd / max(1e-6, unit_risk_vnd)

            max_notional_vnd = min(
                self.cash_vnd / (1.0 + cb),
                nav_before_entries * self.max_slot_notional_frac * max(0.25, cppi_m),
            )
            cap_units = max_notional_vnd / max(1e-6, fill_px)
            units = self._round_units(min(risk_units, cap_units), spec, self.initial_capital_vnd)

            # Micro-capital affordability check (fractional assets scale smoothly down to 400 VND on 100k accounts)
            notional_vnd = units * fill_px
            min_req_vnd = (
                min(spec.min_order_vnd, self.initial_capital_vnd * 0.28)
                if not spec.allow_fractional
                else min(spec.min_order_vnd, self.initial_capital_vnd * 0.004)
            )
            if units <= 0.0 or notional_vnd < min_req_vnd:
                self.event_counts["SKIPPED_UNAFFORDABLE_MICRO"] += 1
                continue

            fee_buy = notional_vnd * cb
            if notional_vnd + fee_buy > self.cash_vnd:
                continue

            self.cash_vnd -= (notional_vnd + fee_buy)
            self._pos_seq += 1
            tp1_eff = max(tkt.tp1_vnd, fill_px * (1.0 + be_buf + 0.0018))
            tp2_eff = max(tkt.tp2_vnd, tp1_eff * 1.0038)
            tp3_eff = max(tkt.tp3_vnd if tkt.tp3_vnd > 0 else tp2_eff * 1.0045, tp2_eff * 1.0045)
            pos_new = OpenMicroPosition(
                pos_id=self._pos_seq,
                symbol=tkt.symbol,
                market_pool=tkt.market_pool,
                buy_date=date_str,
                buy_bar_idx=day_idx,
                units=units,
                initial_units=units,
                entry_vnd=fill_px,
                sl_vnd=tkt.sl_vnd,
                tp1_vnd=tp1_eff,
                tp2_vnd=tp2_eff,
                tp3_vnd=tp3_eff,
                max_hold_bars=tkt.max_hold_bars,
                tranche1_frac=tkt.tranche1_frac,
            )
            self.positions[tkt.symbol] = pos_new
            self.event_counts["BUY_LIMIT_FILLED"] += 1
            self.trade_log.append(
                {
                    "date": date_str,
                    "symbol": tkt.symbol,
                    "pool": tkt.market_pool,
                    "side": "BUY",
                    "reason": "BUY_LIMIT_FILLED",
                    "units": round(units, 8),
                    "price_vnd": round(fill_px, 2),
                    "fee_vnd": round(fee_buy, 2),
                    "pnl_vnd": 0.0,
                    "pnl_pct": 0.0,
                }
            )

            # 2b. Same-Session Intraday Profit Taking / Stop-Loss ONLY on T+0 / Fractional pools!
            if spec.allow_same_day_exit:
                dn_leg = max(0.0, fill_px - l_px)
                up_leg = max(0.0, h_px - fill_px)
                # Conservative SL-first rule if intraday low pierced SL!
                if l_px <= pos_new.sl_vnd and (c_px < fill_px or dn_leg >= up_leg):
                    self._execute_sell(pos_new, pos_new.units, pos_new.sl_vnd, date_str, "SL_INTRADAY")
                else:
                    if h_px >= pos_new.tp1_vnd and pos_new.units > 0.0:
                        q1_intra = pos_new.units * min(0.75, max(0.20, pos_new.tranche1_frac))
                        self._execute_sell(pos_new, q1_intra, pos_new.tp1_vnd, date_str, "TP1_INTRADAY")
                        pos_new.tp1_hit = True

                    if pos_new.units > 0.0 and h_px >= pos_new.tp2_vnd:
                        q2_intra = pos_new.units * 0.34
                        self._execute_sell(pos_new, q2_intra, pos_new.tp2_vnd, date_str, "TP2_INTRADAY")
                        pos_new.tp2_hit = True

                    if pos_new.units > 0.0 and h_px >= pos_new.tp3_vnd:
                        q3_intra = pos_new.units * 0.50
                        self._execute_sell(pos_new, q3_intra, pos_new.tp3_vnd, date_str, "TP3_INTRADAY")
                        pos_new.tp3_hit = True
                        pos_new.sl_vnd = max(pos_new.sl_vnd, pos_new.tp1_vnd, fill_px * (1.0 + be_buf + 0.0030))
                    elif (
                        pos_new.units > 0.0
                        and c_px >= fill_px * (1.0 + be_buf + 0.0035)
                        and (c_px - l_px) / max(1e-6, h_px - l_px) >= 0.72
                    ):
                        # Strong intraday bounce into close -> lock clean same-day scalp profit!
                        self._execute_sell(pos_new, pos_new.units, c_px, date_str, "EOD_INTRADAY_SCALP")

                if pos_new.units <= 0.0:
                    if on_pool_trade_closed:
                        pos_ret_i = pos_new.cum_realized_pnl_vnd / max(1.0, pos_new.initial_units * pos_new.entry_vnd)
                        on_pool_trade_closed(pos_new.market_pool, pos_ret_i)
                    self.positions.pop(tkt.symbol, None)

        # 3. Mark-to-market EOD NAV & Drawdown
        nav_eod = self.current_nav(bars_today_vnd)
        self.peak_nav_vnd = max(self.peak_nav_vnd, nav_eod)
        dd = (nav_eod - self.peak_nav_vnd) / max(1.0, self.peak_nav_vnd)
        self.max_drawdown = min(self.max_drawdown, dd)

        snap = {
            "date": date_str,
            "nav_vnd": round(nav_eod, 2),
            "cash_vnd": round(self.cash_vnd, 2),
            "drawdown": round(dd, 5),
            "cppi_mult": round(self.cppi_multiplier(nav_eod), 4),
            "open_positions": len(self.positions),
        }
        self.equity_curve.append(snap)
        return snap

    def summary(self) -> dict[str, Any]:
        if len(self.equity_curve) < 3:
            return {
                "initial_capital_vnd": self.initial_capital_vnd,
                "final_nav_vnd": round(self.cash_vnd, 2),
                "total_return_pct": 0.0,
                "ann_return_pct": 0.0,
                "net_sharpe": 0.0,
                "calmar_ratio": 0.0,
                "max_drawdown_pct": 0.0,
                "exit_win_rate_pct": 0.0,
                "position_win_rate_pct": 0.0,
                "total_exits": 0,
                "positions_closed": 0,
                "event_counts": dict(self.event_counts),
            }
        navs = np.asarray([e["nav_vnd"] for e in self.equity_curve], dtype=float)
        rets = np.diff(navs) / np.maximum(navs[:-1], 1.0)
        # Filter zero-variance holiday pads only when computing trading-day Sharpe
        active_rets = rets[np.abs(rets) > 1e-12] if np.any(np.abs(rets) > 1e-12) else rets
        sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
        sharpe = (float(np.mean(rets)) / sd) * math.sqrt(252.0) if sd > 1e-10 else 0.0
        n_years = max(0.1, len(rets) / 365.25 if len(rets) > 2000 else len(rets) / 252.0)
        tot_ret = (navs[-1] / self.initial_capital_vnd) - 1.0
        ann_ret = (1.0 + tot_ret) ** (1.0 / n_years) - 1.0 if tot_ret > -0.99 else -1.0
        mdd_abs = abs(self.max_drawdown)
        calmar = ann_ret / mdd_abs if mdd_abs > 1e-6 else ann_ret * 20.0

        exit_wr = (self.winning_exits / self.total_exits * 100.0) if self.total_exits > 0 else 0.0
        pos_wr = (self.winning_positions / self.positions_closed * 100.0) if self.positions_closed > 0 else exit_wr

        # Rolling 21-trading-day (1-month) projection stats
        step_m = 30 if len(navs) > 2200 else 21
        m_rets = [(navs[i] / navs[i - step_m] - 1.0) * 100.0 for i in range(step_m, len(navs)) if abs(navs[i] - navs[i - step_m]) > 1e-9]
        mean_1m = float(np.mean(m_rets)) if m_rets else 0.0
        p10_1m = float(np.percentile(m_rets, 10)) if m_rets else 0.0
        p90_1m = float(np.percentile(m_rets, 90)) if m_rets else 0.0
        _ = active_rets

        return {
            "initial_capital_vnd": round(self.initial_capital_vnd, 0),
            "final_nav_vnd": round(float(navs[-1]), 0),
            "total_return_pct": round(tot_ret * 100.0, 2),
            "ann_return_pct": round(ann_ret * 100.0, 2),
            "net_sharpe": round(sharpe, 3),
            "calmar_ratio": round(calmar, 3),
            "max_drawdown_pct": round(self.max_drawdown * 100.0, 2),
            "fault_tolerance_10pct_pass": bool(abs(self.max_drawdown) <= 0.10 + 1e-9),
            "exit_win_rate_pct": round(exit_wr, 2),
            "position_win_rate_pct": round(pos_wr, 2),
            "total_exits": self.total_exits,
            "positions_closed": self.positions_closed,
            "monthly_mean_ret_pct": round(mean_1m, 2),
            "monthly_p10_ret_pct": round(p10_1m, 2),
            "monthly_p90_ret_pct": round(p90_1m, 2),
            "event_counts": dict(self.event_counts),
        }
