"""Virtual Paper-Trading Broker (`1,000,000,000 VND`) with Institutional / ChoBot-Style Bracket Orders.

100% Virtual Shadow Execution — ZERO real brokerage connections or live order routing.
Enforces Vietnamese equity microstructure faithfully:
- T+2.5 settlement queue (`PENDING_T0 -> PENDING_T1 -> PENDING_T2 -> AVAILABLE_T25`)
- Anti-FOMO Gap-Up cancellation (`open > entry_high` -> `CANCELLED_FOMO_GAP`)
- Ceiling-buy block (`+7%` HOSE) & Floor-sell trap (`-7%` `FLOOR_TRAPPED`)
- Realistic gap-down SL execution at `open`
- TP1 (50% partial take-profit + move SL to breakeven), TP2 (100% target), & Trailing Stop
- 100-share board lot, `0.15%` broker commission, `0.10%` sell tax, sqrt ADV slippage
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.data.market_rules import MarketRulesConfig
from vn_rsi.models.maveq_v7_engine import round_hose_tick
from vn_rsi.v7_production.market_calendar import VNMarketCalendar


@dataclass
class SignalTicket:
    symbol: str
    signal_date: str
    action: str  # "BUY_BRACKET" | "HOLD" | "WAIT_OUTSIDE"
    entry_low: float
    entry_high: float
    tp1_price: float
    tp2_price: float
    trailing_stop_pct: float
    stop_loss_price: float
    risk_reward_ratio: float
    position_size_shares: int
    confidence_pct: float
    veteran_rationale_vi: str
    t25_lock_note: str = "Khóa T+2.5 (mua phiên T, chiều T+2 hàng về, bán chủ động từ T+3 EOD)"
    bot_name: str = "MAVE-Q_v7"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VirtualLot:
    lot_id: str
    symbol: str
    shares: int
    buy_date: str
    available_eod_date: str
    entry_price: float
    status: str = "PENDING_T0"  # PENDING_T0 | PENDING_T1 | PENDING_T2 | AVAILABLE_T25


@dataclass
class VirtualPosition:
    symbol: str
    lots: list[VirtualLot]
    tp1_price: float
    tp2_price: float
    stop_loss_price: float
    trailing_stop_pct: float
    tp1_hit: bool = False
    peak_price: float = 0.0
    floor_trapped_events: int = 0
    t25_locked_events: int = 0

    @property
    def total_shares(self) -> int:
        return sum(lot.shares for lot in self.lots)

    @property
    def available_shares(self) -> int:
        return sum(lot.shares for lot in self.lots if lot.status == "AVAILABLE_T25")

    @property
    def avg_entry(self) -> float:
        tot = self.total_shares
        if tot <= 0:
            return 0.0
        return sum(lot.shares * lot.entry_price for lot in self.lots) / float(tot)


@dataclass
class DayBar:
    symbol: str
    exchange: str
    open: float
    high: float
    low: float
    close: float
    ceiling_price: float
    floor_price: float
    adv_20d: float
    hit_ceiling: bool
    hit_floor: bool
    is_halted: bool


class VirtualPaperBroker:
    """Stateful Virtual VND Paper-Trading Account executing Bracket Orders under VN T+2.5 rules."""

    def __init__(
        self,
        bot_name: str,
        market_rules: MarketRulesConfig,
        calendar: VNMarketCalendar | None = None,
        initial_capital_vnd: float = 1_000_000_000.0,
        max_positions: int = 6,
    ) -> None:
        self.bot_name = bot_name
        self.market_rules = market_rules
        self.calendar = calendar or VNMarketCalendar()
        self.initial_capital_vnd = float(initial_capital_vnd)
        self.max_positions = max(1, int(max_positions))

        self.cash_vnd: float = float(initial_capital_vnd)
        self.positions: dict[str, VirtualPosition] = {}
        self.realized_pnl_vnd: float = 0.0
        self.peak_nav_vnd: float = float(initial_capital_vnd)
        self.max_drawdown: float = 0.0

        self.equity_curve: list[dict[str, Any]] = []
        self.trade_log: list[dict[str, Any]] = []
        self.event_counts: dict[str, int] = {
            "BUY_FILLED": 0,
            "CANCELLED_FOMO_GAP": 0,
            "CANCELLED_CEILING_LOCK": 0,
            "CANCELLED_OUT_OF_ZONE": 0,
            "TP1_PARTIAL": 0,
            "TP2_FULL": 0,
            "TRAILING_STOP": 0,
            "SL_HARD": 0,
            "SL_GAP_DOWN": 0,
            "LOCKED_T25": 0,
            "FLOOR_TRAPPED": 0,
        }
        self._lot_seq = 0

    def _sell_available_shares(
        self,
        pos: VirtualPosition,
        shares_to_sell: int,
        exec_price: float,
        bar_date: str,
        bar: DayBar,
        reason: str,
    ) -> float:
        """Sell up to `shares_to_sell` ONLY from AVAILABLE_T25 lots, updating cash & realized PnL."""
        if shares_to_sell <= 0:
            return 0.0
        sold = 0
        cost_basis_sold = 0.0
        new_lots: list[VirtualLot] = []
        for lot in pos.lots:
            if lot.status == "AVAILABLE_T25" and sold < shares_to_sell:
                take = min(lot.shares, shares_to_sell - sold)
                sold += take
                cost_basis_sold += take * lot.entry_price
                rem = lot.shares - take
                if rem > 0:
                    lot.shares = rem
                    new_lots.append(lot)
            else:
                new_lots.append(lot)
        pos.lots = new_lots
        if sold <= 0:
            return 0.0

        gross_proceeds = float(sold) * float(exec_price)
        cost_bps = self.market_rules.one_way_cost_bps("sell", bar.exchange, gross_proceeds, bar.adv_20d)
        fee_vnd = gross_proceeds * (cost_bps / 10_000.0)
        net_proceeds = gross_proceeds - fee_vnd
        pnl_vnd = net_proceeds - cost_basis_sold

        self.cash_vnd += net_proceeds
        self.realized_pnl_vnd += pnl_vnd
        self.event_counts[reason] = self.event_counts.get(reason, 0) + 1
        self.trade_log.append(
            {
                "date": bar_date,
                "bot": self.bot_name,
                "symbol": pos.symbol,
                "side": "SELL",
                "reason": reason,
                "shares": sold,
                "price": round(exec_price, 2),
                "fee_vnd": round(fee_vnd, 0),
                "pnl_vnd": round(pnl_vnd, 0),
                "pnl_pct": round(pnl_vnd / max(1.0, cost_basis_sold), 4),
            }
        )
        return pnl_vnd

    def process_trading_day(
        self,
        bar_date: date,
        bars_today: dict[str, DayBar],
        pending_tickets: list[SignalTicket],
    ) -> dict[str, Any]:
        """Process one trading session strictly causally using t-1 tickets & day-t OHLC."""
        d_str = bar_date.isoformat()

        # 1. Advance T+2.5 settlement stages on all existing lots
        for pos in self.positions.values():
            for lot in pos.lots:
                buy_d = date.fromisoformat(lot.buy_date)
                lot.status = self.calendar.get_settlement_stage(buy_d, bar_date)

        # 2. Evaluate Exits on open positions (ONLY AVAILABLE_T25 shares can be sold!)
        to_delete: list[str] = []
        for sym, pos in list(self.positions.items()):
            bar = bars_today.get(sym)
            if bar is None or bar.is_halted:
                continue

            avail = pos.available_shares
            is_floor_locked = bar.hit_floor or (bar.open <= bar.floor_price * 1.001 and bar.close <= bar.floor_price * 1.001)

            # Check SL breach while T+2.5 locked or floor-trapped
            sl_touched = (bar.open <= pos.stop_loss_price) or (bar.low <= pos.stop_loss_price)
            if avail < 100:
                if sl_touched:
                    pos.t25_locked_events += 1
                    self.event_counts["LOCKED_T25"] += 1
                continue

            if is_floor_locked:
                if sl_touched or pos.tp1_hit:
                    pos.floor_trapped_events += 1
                    self.event_counts["FLOOR_TRAPPED"] += 1
                continue

            # Conservative SL-first evaluation order
            if bar.open <= pos.stop_loss_price:
                self._sell_available_shares(pos, avail, bar.open, d_str, bar, "SL_GAP_DOWN")
            elif bar.low <= pos.stop_loss_price:
                sl_fill = max(bar.floor_price, min(bar.high, pos.stop_loss_price))
                self._sell_available_shares(pos, avail, sl_fill, d_str, bar, "SL_HARD")
            elif pos.tp1_hit and pos.peak_price > 0.0 and bar.low <= pos.peak_price * (1.0 - pos.trailing_stop_pct):
                trail_px = pos.peak_price * (1.0 - pos.trailing_stop_pct)
                trail_fill = max(bar.floor_price, min(bar.open, trail_px) if bar.open < trail_px else trail_px)
                self._sell_available_shares(pos, avail, trail_fill, d_str, bar, "TRAILING_STOP")
            elif bar.high >= pos.tp2_price:
                tp2_fill = min(bar.ceiling_price, max(bar.open, pos.tp2_price))
                self._sell_available_shares(pos, avail, tp2_fill, d_str, bar, "TP2_FULL")
            elif (not pos.tp1_hit) and bar.high >= pos.tp1_price:
                half_lots = (avail // 2 // 100) * 100
                sell_qty = half_lots if half_lots >= 100 else avail
                tp1_fill = min(bar.ceiling_price, max(bar.open, pos.tp1_price))
                self._sell_available_shares(pos, sell_qty, tp1_fill, d_str, bar, "TP1_PARTIAL")
                pos.tp1_hit = True
                # Raise SL to breakeven (+0.2% buffer) after TP1!
                pos.stop_loss_price = max(pos.stop_loss_price, round_hose_tick(pos.avg_entry * 1.002))
                pos.peak_price = max(pos.peak_price, bar.high)

            if pos.total_shares <= 0:
                to_delete.append(sym)
            elif pos.tp1_hit:
                pos.peak_price = max(pos.peak_price, bar.high)

        for sym in to_delete:
            del self.positions[sym]

        # 3. Evaluate BUY_BRACKET entries from t-1 SignalTickets
        buy_tickets = [t for t in pending_tickets if t.action == "BUY_BRACKET"]
        for tkt in buy_tickets:
            if len(self.positions) >= self.max_positions:
                break
            if tkt.symbol in self.positions:
                continue
            bar = bars_today.get(tkt.symbol)
            if bar is None or bar.is_halted:
                continue
            if bar.hit_ceiling or bar.open >= bar.ceiling_price * 0.998:
                self.event_counts["CANCELLED_CEILING_LOCK"] += 1
                continue
            if bar.open > tkt.entry_high:
                self.event_counts["CANCELLED_FOMO_GAP"] += 1
                continue
            if not (bar.low <= tkt.entry_high and bar.high >= tkt.entry_low):
                self.event_counts["CANCELLED_OUT_OF_ZONE"] += 1
                continue

            fill_px = float(np.clip(min(max(bar.open, tkt.entry_low), tkt.entry_high), bar.low, bar.high))
            fill_px = round_hose_tick(fill_px)

            slots_free = max(1, self.max_positions - len(self.positions))
            budget_vnd = min(self.cash_vnd * 0.985, (self.current_nav(bars_today) / float(self.max_positions)) * 1.05)
            budget_vnd = min(budget_vnd, self.cash_vnd / float(slots_free) * 1.35)
            max_adv_vnd = self.market_rules.illiquidity_impact.max_adv_participation * max(bar.adv_20d, 1e8)
            target_notional = min(budget_vnd, max_adv_vnd)
            if tkt.position_size_shares >= 100:
                target_notional = min(target_notional, float(tkt.position_size_shares) * fill_px)

            # Account for one-way buy fee before sizing 100-share board lot
            est_cost_bps = self.market_rules.one_way_cost_bps("buy", bar.exchange, target_notional, bar.adv_20d)
            affordable_notional = min(target_notional, self.cash_vnd / (1.0 + est_cost_bps / 10_000.0))
            shares = (int(math.floor(max(0.0, affordable_notional) / fill_px)) // 100) * 100
            if shares < 100:
                continue

            notional = float(shares) * fill_px
            cost_bps = self.market_rules.one_way_cost_bps("buy", bar.exchange, notional, bar.adv_20d)
            fee_vnd = notional * (cost_bps / 10_000.0)
            total_debit = notional + fee_vnd
            if total_debit > self.cash_vnd:
                continue

            self.cash_vnd -= total_debit
            self._lot_seq += 1
            avail_eod = self.calendar.compute_t25_available_eod_date(bar_date).isoformat()
            lot = VirtualLot(
                lot_id=f"{self.bot_name}_{d_str}_{tkt.symbol}_{self._lot_seq}",
                symbol=tkt.symbol,
                shares=shares,
                buy_date=d_str,
                available_eod_date=avail_eod,
                entry_price=fill_px,
                status="PENDING_T0",
            )
            self.positions[tkt.symbol] = VirtualPosition(
                symbol=tkt.symbol,
                lots=[lot],
                tp1_price=tkt.tp1_price,
                tp2_price=tkt.tp2_price,
                stop_loss_price=tkt.stop_loss_price,
                trailing_stop_pct=tkt.trailing_stop_pct,
                tp1_hit=False,
                peak_price=bar.high,
            )
            self.event_counts["BUY_FILLED"] += 1
            self.trade_log.append(
                {
                    "date": d_str,
                    "bot": self.bot_name,
                    "symbol": tkt.symbol,
                    "side": "BUY",
                    "reason": "BUY_FILLED",
                    "shares": shares,
                    "price": fill_px,
                    "fee_vnd": round(fee_vnd, 0),
                    "pnl_vnd": 0,
                    "pnl_pct": 0.0,
                }
            )

        # 4. End-of-day mark-to-market NAV & Drawdown
        nav = self.current_nav(bars_today)
        self.peak_nav_vnd = max(self.peak_nav_vnd, nav)
        dd = (nav - self.peak_nav_vnd) / max(1.0, self.peak_nav_vnd)
        self.max_drawdown = min(self.max_drawdown, dd)

        snap = {
            "date": d_str,
            "nav_vnd": round(nav, 0),
            "cash_vnd": round(self.cash_vnd, 0),
            "equity_vnd": round(nav - self.cash_vnd, 0),
            "drawdown": round(dd, 5),
            "open_positions": len(self.positions),
        }
        self.equity_curve.append(snap)
        return snap

    def current_nav(self, bars_today: dict[str, DayBar]) -> float:
        eq = 0.0
        for sym, pos in self.positions.items():
            px = bars_today[sym].close if sym in bars_today else pos.avg_entry
            eq += float(pos.total_shares) * px
        return self.cash_vnd + eq

    def performance_summary(self) -> dict[str, Any]:
        if len(self.equity_curve) < 3:
            return {
                "bot_name": self.bot_name,
                "nav_vnd": round(self.cash_vnd, 0),
                "total_return_pct": 0.0,
                "ann_net_return": 0.0,
                "net_sharpe": 0.0,
                "calmar_ratio": 0.0,
                "max_drawdown": 0.0,
                "win_rate": 0.0,
                "trades_closed": 0,
                "event_counts": dict(self.event_counts),
            }
        navs = np.asarray([e["nav_vnd"] for e in self.equity_curve], dtype=float)
        rets = np.diff(navs) / np.maximum(navs[:-1], 1.0)
        mu = float(np.mean(rets))
        sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
        sharpe = (mu / sd) * math.sqrt(252.0) if sd > 1e-10 else 0.0
        n_years = max(0.05, len(rets) / 252.0)
        tot_ret = (navs[-1] / self.initial_capital_vnd) - 1.0
        ann_ret = (1.0 + tot_ret) ** (1.0 / n_years) - 1.0 if tot_ret > -0.99 else -1.0
        calmar = ann_ret / abs(self.max_drawdown) if abs(self.max_drawdown) > 1e-6 else ann_ret * 10.0

        sells = [tr for tr in self.trade_log if tr["side"] == "SELL"]
        wins = sum(1 for tr in sells if float(tr["pnl_vnd"]) > 0.0)
        win_rate = float(wins) / float(len(sells)) if sells else 0.0

        return {
            "bot_name": self.bot_name,
            "nav_vnd": round(float(navs[-1]), 0),
            "total_return_pct": round(tot_ret * 100.0, 2),
            "ann_net_return": round(ann_ret, 4),
            "net_sharpe": round(sharpe, 3),
            "calmar_ratio": round(calmar, 3),
            "max_drawdown": round(self.max_drawdown, 4),
            "win_rate": round(win_rate, 4),
            "trades_closed": len(sells),
            "realized_pnl_vnd": round(self.realized_pnl_vnd, 0),
            "event_counts": dict(self.event_counts),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "bot_name": self.bot_name,
            "initial_capital_vnd": self.initial_capital_vnd,
            "max_positions": self.max_positions,
            "cash_vnd": round(self.cash_vnd, 2),
            "realized_pnl_vnd": round(self.realized_pnl_vnd, 2),
            "peak_nav_vnd": round(self.peak_nav_vnd, 2),
            "max_drawdown": round(self.max_drawdown, 6),
            "lot_seq": self._lot_seq,
            "event_counts": dict(self.event_counts),
            "positions": {
                sym: {
                    "symbol": pos.symbol,
                    "tp1_price": pos.tp1_price,
                    "tp2_price": pos.tp2_price,
                    "stop_loss_price": pos.stop_loss_price,
                    "trailing_stop_pct": pos.trailing_stop_pct,
                    "tp1_hit": pos.tp1_hit,
                    "peak_price": pos.peak_price,
                    "floor_trapped_events": pos.floor_trapped_events,
                    "t25_locked_events": pos.t25_locked_events,
                    "lots": [asdict(lot_item) for lot_item in pos.lots],
                }
                for sym, pos in self.positions.items()
            },
            "equity_curve": self.equity_curve[-400:],
            "trade_log": self.trade_log[-200:],
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        market_rules: MarketRulesConfig,
        calendar: VNMarketCalendar | None = None,
    ) -> VirtualPaperBroker:
        b = cls(
            bot_name=str(data["bot_name"]),
            market_rules=market_rules,
            calendar=calendar,
            initial_capital_vnd=float(data.get("initial_capital_vnd", 1_000_000_000.0)),
            max_positions=int(data.get("max_positions", 6)),
        )
        b.cash_vnd = float(data.get("cash_vnd", b.initial_capital_vnd))
        b.realized_pnl_vnd = float(data.get("realized_pnl_vnd", 0.0))
        b.peak_nav_vnd = float(data.get("peak_nav_vnd", b.initial_capital_vnd))
        b.max_drawdown = float(data.get("max_drawdown", 0.0))
        b._lot_seq = int(data.get("lot_seq", 0))
        b.event_counts.update({str(k): int(v) for k, v in data.get("event_counts", {}).items()})
        b.equity_curve = list(data.get("equity_curve", []))
        b.trade_log = list(data.get("trade_log", []))
        for sym, pd_dict in data.get("positions", {}).items():
            lots = [VirtualLot(**ld) for ld in pd_dict.get("lots", [])]
            b.positions[sym] = VirtualPosition(
                symbol=sym,
                lots=lots,
                tp1_price=float(pd_dict["tp1_price"]),
                tp2_price=float(pd_dict["tp2_price"]),
                stop_loss_price=float(pd_dict["stop_loss_price"]),
                trailing_stop_pct=float(pd_dict["trailing_stop_pct"]),
                tp1_hit=bool(pd_dict.get("tp1_hit", False)),
                peak_price=float(pd_dict.get("peak_price", 0.0)),
                floor_trapped_events=int(pd_dict.get("floor_trapped_events", 0)),
                t25_locked_events=int(pd_dict.get("t25_locked_events", 0)),
            )
        return b


def build_bars_by_date(bars_df: pd.DataFrame) -> tuple[list[date], dict[date, dict[str, DayBar]]]:
    """Index bars DataFrame chronologically into `{date: {symbol: DayBar}}` with causal ADV_20d."""
    df = bars_df.sort_values(["symbol", "date"]).copy()
    df["adv_20d"] = df.groupby("symbol")["turnover_vnd"].transform(
        lambda s: s.rolling(20, min_periods=1).mean()
    ).fillna(1e9)
    by_date: dict[date, dict[str, DayBar]] = {}
    for row in df.itertuples(index=False):
        d = pd.Timestamp(row.date).date()
        if d not in by_date:
            by_date[d] = {}
        by_date[d][str(row.symbol)] = DayBar(
            symbol=str(row.symbol),
            exchange=str(row.exchange),
            open=float(row.open),
            high=float(row.high),
            low=float(row.low),
            close=float(row.close),
            ceiling_price=float(row.ceiling_price),
            floor_price=float(row.floor_price),
            adv_20d=float(row.adv_20d),
            hit_ceiling=bool(row.hit_ceiling),
            hit_floor=bool(row.hit_floor),
            is_halted=bool(row.is_halted),
        )
    return sorted(by_date.keys()), by_date
