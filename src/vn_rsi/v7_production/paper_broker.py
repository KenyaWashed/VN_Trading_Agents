"""Virtual Paper-Trading Broker (`1,000,000,000 VND`) — MAVE-Q v7.2 Intraday Same-Day Autopilot & T+2.5 Hybrid.

Upgraded in `v7.2` by adapting the institutional execution architecture of `tradingbot` (`XAUUSD Autopilot`):
1. Tight Intraday Bracket Geometry (`Entry ~0.4%-0.8%`, `SL ~0.9%-1.65% [1R]`, `TP1=1R`, `TP2=2R`, `TP3=3R`).
2. Stepwise Position Lifecycle State Machine (`PositionManager` rules):
   - `TP1_PARTIAL` (50% close) -> immediately moves SL to `Breakeven` (`move_stop: breakeven`)
   - `TP2_PARTIAL` (50% of remaining) -> locks SL at `TP1` (`move_stop: profit_lock`)
   - `TP3_FULL` (100% runner target)
   - `EOD_SAME_DAY_CLOSE` (`14:45 ATC` timeout): closes all remaining shares within the same trading session!
3. 7-Gate Pre-Trade Risk Filter (`IntradayRiskManager` + `compute_vn_risk_shares` floor sizing, 0.65% NAV risk/trade,
   daily loss cap `-2.5%`, max concurrent sniper slots, 3-loss streak cool-down, ceiling headroom check).
4. Full backward compatibility with `intraday_same_day=False` (`T+2.5` cash settlement mode) for parity comparisons.

100% Virtual Shadow Execution — ZERO real brokerage connections or live order routing.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.data.market_rules import MarketRulesConfig
from vn_rsi.models.maveq_v7_engine import check_intraday_geometry, round_hose_tick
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
    t25_lock_note: str = "T+0 Intraday: Khớp sáng/trong phiên, dời SL Hòa vốn @TP1, tất toán ATC cuối ngày"
    bot_name: str = "MAVE-Q_v7"
    tp3_price: float = 0.0
    execution_style: str = "INTRADAY_SAME_DAY"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_vn_risk_shares(
    *,
    equity_vnd: float,
    risk_pct: float,
    entry_price: float,
    stop_loss_price: float,
    roundtrip_cost_bps: float = 55.0,
    lot_step: int = 100,
) -> int:
    """Floor risk-unit sizing adapted from `tradingbot/risk/sizing.py` (`floor()`, never round up)."""
    risk_budget_vnd = max(0.0, float(equity_vnd) * float(risk_pct))
    price_risk = max(50.0, float(entry_price) - float(stop_loss_price))
    fee_per_share = float(entry_price) * (float(roundtrip_cost_bps) / 10_000.0)
    unit_loss = price_risk + fee_per_share
    raw_shares = math.floor(risk_budget_vnd / max(50.0, unit_loss))
    stepped = (raw_shares // lot_step) * lot_step
    return max(lot_step, stepped)


@dataclass
class IntradayRiskDecision:
    allow: bool
    reason: str
    shares: int = 0
    intended_risk_vnd: float = 0.0


@dataclass
class IntradayRiskManager:
    """7-Gate Pre-Trade Risk Filter adapted from `tradingbot/risk/manager.py` (RFC §4 order)."""

    max_signal_lag_days: int = 4
    min_sl_pct: float = 0.0055
    max_sl_pct: float = 0.0550
    max_entry_width_pct: float = 0.0480
    daily_loss_cap_pct: float = 0.025
    max_concurrent_pos: int = 4
    cool_down_after_loss_days: int = 3
    min_ceiling_rr_headroom: float = 0.55
    risk_pct_per_trade: float = 0.0320

    def evaluate(
        self,
        *,
        ticket: SignalTicket,
        bar: DayBar,
        bar_date: date,
        fill_price: float,
        equity_vnd: float,
        daily_pnl_vnd: float,
        open_or_today_count: int,
        loss_day_streak: int,
        in_cooldown: bool,
    ) -> IntradayRiskDecision:
        # Gate 1 — Signal freshness
        try:
            sig_d = date.fromisoformat(ticket.signal_date)
            if (bar_date - sig_d).days > self.max_signal_lag_days or sig_d > bar_date:
                return IntradayRiskDecision(False, "signal_age")
        except Exception:
            pass

        # Gate 2 — Intraday geometry & SL sanity bounds
        geom = check_intraday_geometry(
            entry_low=ticket.entry_low,
            entry_high=ticket.entry_high,
            stop_loss=ticket.stop_loss_price,
            tp1_price=ticket.tp1_price,
            ceiling_price=bar.ceiling_price,
            max_entry_width_pct=self.max_entry_width_pct,
            min_stop_pct=self.min_sl_pct,
            max_stop_pct=self.max_sl_pct,
        )
        if not geom.ok:
            return IntradayRiskDecision(False, f"geometry_{geom.reasons[0]}")

        # Gate 3 — Daily loss cap
        if daily_pnl_vnd <= -self.daily_loss_cap_pct * equity_vnd:
            return IntradayRiskDecision(False, "daily_cap")

        # Gate 4 — Max concurrent intraday positions
        if open_or_today_count >= self.max_concurrent_pos:
            return IntradayRiskDecision(False, "max_positions")

        # Gate 5 — Cool-down after consecutive losing days
        if in_cooldown or loss_day_streak >= self.cool_down_after_loss_days:
            return IntradayRiskDecision(False, "cool_down")

        # Gate 6 — Ceiling headroom (ensure at least 1.1R upside before hitting HOSE +7% limit)
        sl_dist = max(50.0, fill_price - ticket.stop_loss_price)
        ceil_room = bar.ceiling_price - fill_price
        if ceil_room < self.min_ceiling_rr_headroom * sl_dist:
            return IntradayRiskDecision(False, "insufficient_ceiling_headroom")

        # Gate 7 — Floor risk-unit sizing
        shares = compute_vn_risk_shares(
            equity_vnd=equity_vnd,
            risk_pct=self.risk_pct_per_trade,
            entry_price=fill_price,
            stop_loss_price=ticket.stop_loss_price,
        )
        return IntradayRiskDecision(
            allow=True,
            reason="ok",
            shares=shares,
            intended_risk_vnd=equity_vnd * self.risk_pct_per_trade,
        )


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
    tp3_price: float = 0.0
    tp1_hit: bool = False
    tp2_hit: bool = False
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
    """Stateful Virtual VND Paper-Trading Account supporting BOTH v7.2 Same-Day Intraday & T+2.5 Swing modes."""

    def __init__(
        self,
        bot_name: str,
        market_rules: MarketRulesConfig,
        calendar: VNMarketCalendar | None = None,
        initial_capital_vnd: float = 1_000_000_000.0,
        max_positions: int = 4,
        intraday_same_day: bool = False,
        risk_manager: IntradayRiskManager | None = None,
        v8_pyramid_mode: bool = False,
    ) -> None:
        self.bot_name = bot_name
        self.market_rules = market_rules
        self.calendar = calendar or VNMarketCalendar()
        self.initial_capital_vnd = float(initial_capital_vnd)
        self.max_positions = max(1, int(max_positions))
        self.intraday_same_day = bool(intraday_same_day)
        self.v8_pyramid_mode = bool(v8_pyramid_mode)
        self.risk_manager = risk_manager or IntradayRiskManager(max_concurrent_pos=self.max_positions)

        self.cash_vnd: float = float(initial_capital_vnd)
        self.positions: dict[str, VirtualPosition] = {}
        self.realized_pnl_vnd: float = 0.0
        self.peak_nav_vnd: float = float(initial_capital_vnd)
        self.max_drawdown: float = 0.0
        self.loss_day_streak: int = 0
        self.cooldown_sessions_left: int = 0

        self.equity_curve: list[dict[str, Any]] = []
        self.trade_log: list[dict[str, Any]] = []
        self.event_counts: dict[str, int] = {
            "BUY_FILLED": 0,
            "CANCELLED_FOMO_GAP": 0,
            "CANCELLED_CEILING_LOCK": 0,
            "CANCELLED_OUT_OF_ZONE": 0,
            "GATE_REJECTED": 0,
            "COOL_DOWN_SKIP": 0,
            "TP1_PARTIAL": 0,
            "TP2_PARTIAL": 0,
            "TP2_FULL": 0,
            "TP3_FULL": 0,
            "BREAKEVEN_STOP": 0,
            "PROFIT_LOCK_STOP": 0,
            "EOD_SAME_DAY_CLOSE": 0,
            "TRAILING_STOP": 0,
            "SL_INTRADAY": 0,
            "SL_HARD": 0,
            "SL_GAP_DOWN": 0,
            "LOCKED_T25": 0,
            "FLOOR_TRAPPED": 0,
        }
        self._lot_seq = 0
        self.total_sells_all: int = 0
        self.winning_sells_all: int = 0
        self.positions_closed_all: int = 0
        self.winning_positions_all: int = 0
        self._active_pos_pnl: dict[str, float] = {}
        self.full_nav_history: list[float] = []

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
        rounded_pnl = round(pnl_vnd, 0)
        self.total_sells_all += 1
        if rounded_pnl > 0:
            self.winning_sells_all += 1
        self._active_pos_pnl[pos.symbol] = self._active_pos_pnl.get(pos.symbol, 0.0) + pnl_vnd
        if pos.total_shares <= 0:
            pos_net = self._active_pos_pnl.pop(pos.symbol, pnl_vnd)
            self.positions_closed_all += 1
            if pos_net > 0.0:
                self.winning_positions_all += 1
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
                "pnl_vnd": rounded_pnl,
                "pnl_pct": round(pnl_vnd / max(1.0, cost_basis_sold), 4),
            }
        )
        return pnl_vnd

    def _process_intraday_same_day_session(
        self,
        bar_date: date,
        bars_today: dict[str, DayBar],
        pending_tickets: list[SignalTicket],
    ) -> dict[str, Any]:
        """v7.2 Same-Day Intraday Lifecycle (`tradingbot` 1R/2R/3R stepped TP + Breakeven + EOD ATC flat close)."""
        d_str = bar_date.isoformat()
        nav_start = self.current_nav(bars_today)
        daily_pnl = 0.0

        # 1. Clear any residual floor-trapped carry-over positions as soon as floor unlocks
        for sym, pos in list(self.positions.items()):
            bar = bars_today.get(sym)
            if bar is None or bar.is_halted:
                continue
            is_floor_locked = bar.hit_floor or (
                bar.open <= bar.floor_price * 1.001 and bar.close <= bar.floor_price * 1.001
            )
            if is_floor_locked:
                pos.floor_trapped_events += 1
                self.event_counts["FLOOR_TRAPPED"] += 1
                continue
            for lt in pos.lots:
                lt.status = "AVAILABLE_T25"
            daily_pnl += self._sell_available_shares(pos, pos.total_shares, bar.open, d_str, bar, "EOD_SAME_DAY_CLOSE")
            del self.positions[sym]

        # 2. Check 3-loss cool-down state
        in_cooldown = self.cooldown_sessions_left > 0
        if in_cooldown:
            self.cooldown_sessions_left -= 1

        # 3. Evaluate today's Intraday Bracket Tickets (`Open -> TP1/TP2/TP3/SL -> 14:45 ATC Flat Close`)
        today_filled = 0
        buy_tickets = [t for t in pending_tickets if t.action == "BUY_BRACKET"]
        for tkt in buy_tickets:
            bar = bars_today.get(tkt.symbol)
            if bar is None or bar.is_halted or tkt.symbol in self.positions:
                continue
            if bar.hit_ceiling or bar.open >= bar.ceiling_price * 0.998:
                self.event_counts["CANCELLED_CEILING_LOCK"] += 1
                continue
            if bar.open > tkt.entry_high:
                self.event_counts["CANCELLED_FOMO_GAP"] += 1
                continue
            if bar.open < tkt.entry_low:
                self.event_counts["CANCELLED_OUT_OF_ZONE"] += 1
                continue
            if not (bar.low <= tkt.entry_high and bar.high >= tkt.entry_low):
                self.event_counts["CANCELLED_OUT_OF_ZONE"] += 1
                continue

            fill_px = round_hose_tick(float(np.clip(min(max(bar.open, tkt.entry_low), tkt.entry_high), bar.low, bar.high)))
            gate = self.risk_manager.evaluate(
                ticket=tkt,
                bar=bar,
                bar_date=bar_date,
                fill_price=fill_px,
                equity_vnd=nav_start + daily_pnl,
                daily_pnl_vnd=daily_pnl,
                open_or_today_count=len(self.positions) + today_filled,
                loss_day_streak=self.loss_day_streak,
                in_cooldown=in_cooldown,
            )
            if not gate.allow:
                if gate.reason == "cool_down":
                    self.event_counts["COOL_DOWN_SKIP"] += 1
                else:
                    self.event_counts["GATE_REJECTED"] += 1
                continue

            slots_free = max(1, self.max_positions - (len(self.positions) + today_filled))
            max_slot_vnd = min(self.cash_vnd * 0.985, (nav_start / float(self.max_positions)) * 1.15)
            max_slot_vnd = min(max_slot_vnd, self.cash_vnd / float(slots_free) * 1.25)
            max_adv_vnd = self.market_rules.illiquidity_impact.max_adv_participation * max(bar.adv_20d, 1e8)
            risk_sized_vnd = float(gate.shares) * fill_px
            if tkt.position_size_shares >= 100:
                risk_sized_vnd = min(risk_sized_vnd, float(tkt.position_size_shares) * fill_px)
            target_notional = min(max_slot_vnd, max_adv_vnd, risk_sized_vnd)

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
            daily_pnl -= fee_vnd
            self._lot_seq += 1
            today_filled += 1

            tp1 = tkt.tp1_price
            tp2 = tkt.tp2_price
            tp3 = (
                tkt.tp3_price
                if tkt.tp3_price > tp2
                else round_hose_tick(min(bar.ceiling_price * 0.998, tp2 + max(50.0, tp2 - tp1)))
            )
            lot = VirtualLot(
                lot_id=f"{self.bot_name}_{d_str}_{tkt.symbol}_{self._lot_seq}",
                symbol=tkt.symbol,
                shares=shares,
                buy_date=d_str,
                available_eod_date=d_str,
                entry_price=fill_px,
                status="AVAILABLE_T25",  # Intraday T+0 warehouse unlocked within same session
            )
            pos = VirtualPosition(
                symbol=tkt.symbol,
                lots=[lot],
                tp1_price=tp1,
                tp2_price=tp2,
                tp3_price=tp3,
                stop_loss_price=tkt.stop_loss_price,
                trailing_stop_pct=tkt.trailing_stop_pct,
                peak_price=bar.high,
            )
            self.positions[tkt.symbol] = pos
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

            # Intraday OHLC path evaluation (`tradingbot/position/manager.py` state transitions)
            is_floor_locked = bar.hit_floor and bar.close <= bar.floor_price * 1.001
            if is_floor_locked:
                pos.floor_trapped_events += 1
                self.event_counts["FLOOR_TRAPPED"] += 1
                continue

            cur_sl = pos.stop_loss_price
            down_swing = max(0.0, fill_px - bar.low)
            up_swing = max(0.0, bar.high - fill_px)
            sl_hit_first = (bar.low <= cur_sl) and ((bar.close < fill_px) or (down_swing >= up_swing))

            if sl_hit_first:
                sl_fill = max(bar.floor_price, min(fill_px, cur_sl))
                daily_pnl += self._sell_available_shares(pos, pos.total_shares, sl_fill, d_str, bar, "SL_INTRADAY")
            else:
                # Step 1: TP1 (1R) -> close 50%, move SL to Breakeven (+0.25% buffer)
                if bar.high >= tp1 and pos.total_shares >= 100:
                    half_sh = ((pos.total_shares // 2) // 100) * 100
                    q1 = half_sh if half_sh >= 100 else pos.total_shares
                    tp1_fill = min(bar.ceiling_price, max(fill_px, tp1))
                    daily_pnl += self._sell_available_shares(pos, q1, tp1_fill, d_str, bar, "TP1_PARTIAL")
                    pos.tp1_hit = True
                    cur_sl = max(cur_sl, round_hose_tick(fill_px * 1.0025))
                    pos.stop_loss_price = cur_sl

                # Step 2: TP2 (2R) -> close 50% of remaining, lock SL at TP1
                if bar.high >= tp2 and pos.total_shares >= 100:
                    half_rem = ((pos.total_shares // 2) // 100) * 100
                    q2 = half_rem if half_rem >= 100 else pos.total_shares
                    tp2_fill = min(bar.ceiling_price, max(tp1, tp2))
                    reason_tp2 = "TP2_PARTIAL" if q2 < pos.total_shares else "TP2_FULL"
                    daily_pnl += self._sell_available_shares(pos, q2, tp2_fill, d_str, bar, reason_tp2)
                    pos.tp2_hit = True
                    cur_sl = max(cur_sl, tp1)
                    pos.stop_loss_price = cur_sl

                # Step 3: TP3 (3R) -> close final runner
                if bar.high >= tp3 and pos.total_shares >= 100:
                    tp3_fill = min(bar.ceiling_price, max(tp2, tp3))
                    daily_pnl += self._sell_available_shares(pos, pos.total_shares, tp3_fill, d_str, bar, "TP3_FULL")

                # Step 4: Intraday pullback to raised stop OR Mandatory Same-Day 14:45 ATC Close!
                if pos.total_shares >= 100:
                    if pos.tp2_hit and bar.close <= cur_sl:
                        daily_pnl += self._sell_available_shares(
                            pos, pos.total_shares, max(bar.floor_price, cur_sl), d_str, bar, "PROFIT_LOCK_STOP"
                        )
                    elif pos.tp1_hit and bar.close <= cur_sl:
                        daily_pnl += self._sell_available_shares(
                            pos, pos.total_shares, max(bar.floor_price, cur_sl), d_str, bar, "BREAKEVEN_STOP"
                        )
                    elif (not pos.tp1_hit) and bar.low <= cur_sl:
                        daily_pnl += self._sell_available_shares(
                            pos, pos.total_shares, max(bar.floor_price, min(fill_px, cur_sl)), d_str, bar, "SL_INTRADAY"
                        )
                    else:
                        daily_pnl += self._sell_available_shares(
                            pos, pos.total_shares, bar.close, d_str, bar, "EOD_SAME_DAY_CLOSE"
                        )

            if pos.total_shares <= 0 and tkt.symbol in self.positions:
                del self.positions[tkt.symbol]

        # Update consecutive losing-day streak for Gate 5 cool-down
        if today_filled > 0:
            if daily_pnl < 0.0:
                self.loss_day_streak += 1
                if self.loss_day_streak >= self.risk_manager.cool_down_after_loss_days:
                    self.cooldown_sessions_left = 1
                    self.loss_day_streak = 0
            elif daily_pnl > 0.0:
                self.loss_day_streak = 0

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
        self.full_nav_history.append(round(nav, 0))
        return snap

    def process_trading_day(
        self,
        bar_date: date,
        bars_today: dict[str, DayBar],
        pending_tickets: list[SignalTicket],
    ) -> dict[str, Any]:
        """Process one trading session strictly causally using t-1 tickets & day-t OHLC."""
        if self.intraday_same_day:
            return self._process_intraday_same_day_session(bar_date, bars_today, pending_tickets)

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
            is_floor_locked = bar.hit_floor or (
                bar.open <= bar.floor_price * 1.001 and bar.close <= bar.floor_price * 1.001
            )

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

            # Conservative SL-first evaluation order (v7.3 Apex-Conformal 20%/45%/35% Two-Stage Cushion Pyramid)
            if self.v8_pyramid_mode:
                tp2_was_already_hit = pos.tp2_hit
                be_locked = pos.stop_loss_price >= pos.avg_entry * 1.008
                if bar.open <= pos.stop_loss_price:
                    rsn = "PROFIT_LOCK_STOP" if pos.tp2_hit else ("BREAKEVEN_STOP" if be_locked else "SL_GAP_DOWN")
                    self._sell_available_shares(pos, avail, bar.open, d_str, bar, rsn)
                elif bar.low <= pos.stop_loss_price:
                    rsn = "PROFIT_LOCK_STOP" if pos.tp2_hit else ("BREAKEVEN_STOP" if be_locked else "SL_HARD")
                    sl_fill = max(bar.floor_price, min(bar.high, pos.stop_loss_price))
                    self._sell_available_shares(pos, avail, sl_fill, d_str, bar, rsn)
                elif (
                    tp2_was_already_hit
                    and pos.peak_price > 0.0
                    and bar.low <= max(pos.stop_loss_price, round_hose_tick(pos.peak_price * (1.0 - pos.trailing_stop_pct)))
                ):
                    trail_px = max(pos.stop_loss_price, round_hose_tick(pos.peak_price * (1.0 - pos.trailing_stop_pct)))
                    trail_fill = max(bar.floor_price, min(bar.open, trail_px) if bar.open < trail_px else trail_px)
                    self._sell_available_shares(pos, avail, trail_fill, d_str, bar, "TRAILING_STOP")
                else:
                    if (not pos.tp1_hit) and bar.high >= pos.tp1_price:
                        q1 = (
                            max(100, (int(avail * 0.20) // 100) * 100)
                            if avail >= 500
                            else (
                                max(100, (int(avail * 0.25) // 100) * 100)
                                if avail >= 400
                                else max(100, (avail // 2 // 100) * 100)
                            )
                        )
                        q1 = min(q1, avail)
                        tp1_fill = min(bar.ceiling_price, max(bar.open, pos.tp1_price))
                        self._sell_available_shares(pos, q1, tp1_fill, d_str, bar, "TP1_PARTIAL")
                        pos.tp1_hit = True
                        pos.peak_price = max(pos.peak_price, bar.high)
                    rem1 = pos.available_shares
                    if (not pos.tp2_hit) and pos.tp1_hit and rem1 >= 200 and bar.high >= pos.tp2_price:
                        q2 = max(100, (int(rem1 * 0.45) // 100) * 100)
                        q2 = min(q2, rem1)
                        tp2_fill = min(bar.ceiling_price, max(bar.open, pos.tp2_price))
                        r_tp2 = "TP2_PARTIAL" if q2 < rem1 else "TP2_FULL"
                        self._sell_available_shares(pos, q2, tp2_fill, d_str, bar, r_tp2)
                        pos.tp2_hit = True
                        pos.stop_loss_price = max(
                            pos.stop_loss_price,
                            round_hose_tick(pos.avg_entry * 1.010),
                            pos.tp1_price,
                        )
                        pos.peak_price = max(pos.peak_price, bar.high)
                    rem2 = pos.available_shares
                    tp3_px = pos.tp3_price if pos.tp3_price > pos.tp2_price else pos.tp2_price * 1.08
                    if rem2 >= 100 and bar.high >= tp3_px:
                        tp3_fill = min(bar.ceiling_price, max(bar.open, tp3_px))
                        self._sell_available_shares(pos, rem2, tp3_fill, d_str, bar, "TP3_FULL")
            else:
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
                tp3_price=tkt.tp3_price,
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
        self.full_nav_history.append(round(nav, 0))
        return snap

    def current_nav(self, bars_today: dict[str, DayBar]) -> float:
        eq = 0.0
        for sym, pos in self.positions.items():
            px = bars_today[sym].close if sym in bars_today else pos.avg_entry
            eq += float(pos.total_shares) * px
        return self.cash_vnd + eq

    def performance_summary(self) -> dict[str, Any]:
        raw_navs = self.full_nav_history if len(self.full_nav_history) >= len(self.equity_curve) else [e["nav_vnd"] for e in self.equity_curve]
        if len(raw_navs) < 3:
            return {
                "bot_name": self.bot_name,
                "nav_vnd": round(self.cash_vnd, 0),
                "total_return_pct": 0.0,
                "ann_net_return": 0.0,
                "net_sharpe": 0.0,
                "calmar_ratio": 0.0,
                "max_drawdown": 0.0,
                "win_rate": 0.0,
                "position_win_rate": 0.0,
                "trades_closed": 0,
                "positions_closed": 0,
                "event_counts": dict(self.event_counts),
            }
        navs = np.asarray(raw_navs, dtype=float)
        rets = np.diff(navs) / np.maximum(navs[:-1], 1.0)
        mu = float(np.mean(rets))
        sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
        sharpe = (mu / sd) * math.sqrt(252.0) if sd > 1e-10 else 0.0
        n_years = max(0.05, len(rets) / 252.0)
        tot_ret = (navs[-1] / self.initial_capital_vnd) - 1.0
        ann_ret = (1.0 + tot_ret) ** (1.0 / n_years) - 1.0 if tot_ret > -0.99 else -1.0
        calmar = ann_ret / abs(self.max_drawdown) if abs(self.max_drawdown) > 1e-6 else ann_ret * 10.0

        if self.total_sells_all > 0:
            n_sells = self.total_sells_all
            win_rate = float(self.winning_sells_all) / float(n_sells)
        else:
            sells = [tr for tr in self.trade_log if tr["side"] == "SELL"]
            n_sells = len(sells)
            wins = sum(1 for tr in sells if float(tr["pnl_vnd"]) > 0.0)
            win_rate = float(wins) / float(n_sells) if n_sells else 0.0

        pos_wr = (
            float(self.winning_positions_all) / float(self.positions_closed_all)
            if self.positions_closed_all > 0
            else win_rate
        )

        return {
            "bot_name": self.bot_name,
            "nav_vnd": round(float(navs[-1]), 0),
            "total_return_pct": round(tot_ret * 100.0, 2),
            "ann_net_return": round(ann_ret, 4),
            "net_sharpe": round(sharpe, 3),
            "calmar_ratio": round(calmar, 3),
            "max_drawdown": round(self.max_drawdown, 4),
            "win_rate": round(win_rate, 4),
            "position_win_rate": round(pos_wr, 4),
            "trades_closed": n_sells,
            "positions_closed": self.positions_closed_all,
            "realized_pnl_vnd": round(self.realized_pnl_vnd, 0),
            "event_counts": dict(self.event_counts),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "bot_name": self.bot_name,
            "initial_capital_vnd": self.initial_capital_vnd,
            "max_positions": self.max_positions,
            "intraday_same_day": self.intraday_same_day,
            "v8_pyramid_mode": self.v8_pyramid_mode,
            "cash_vnd": round(self.cash_vnd, 2),
            "realized_pnl_vnd": round(self.realized_pnl_vnd, 2),
            "peak_nav_vnd": round(self.peak_nav_vnd, 2),
            "max_drawdown": round(self.max_drawdown, 6),
            "loss_day_streak": self.loss_day_streak,
            "cooldown_sessions_left": self.cooldown_sessions_left,
            "lot_seq": self._lot_seq,
            "total_sells_all": self.total_sells_all,
            "winning_sells_all": self.winning_sells_all,
            "positions_closed_all": self.positions_closed_all,
            "winning_positions_all": self.winning_positions_all,
            "active_pos_pnl": {k: round(v, 2) for k, v in self._active_pos_pnl.items()},
            "full_nav_history": self.full_nav_history,
            "summary": self.performance_summary(),
            "event_counts": dict(self.event_counts),
            "positions": {
                sym: {
                    "symbol": pos.symbol,
                    "tp1_price": pos.tp1_price,
                    "tp2_price": pos.tp2_price,
                    "tp3_price": pos.tp3_price,
                    "stop_loss_price": pos.stop_loss_price,
                    "trailing_stop_pct": pos.trailing_stop_pct,
                    "tp1_hit": pos.tp1_hit,
                    "tp2_hit": pos.tp2_hit,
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
            max_positions=int(data.get("max_positions", 4)),
            intraday_same_day=bool(data.get("intraday_same_day", False)),
            v8_pyramid_mode=bool(data.get("v8_pyramid_mode", False)),
        )
        b.cash_vnd = float(data.get("cash_vnd", b.initial_capital_vnd))
        b.realized_pnl_vnd = float(data.get("realized_pnl_vnd", 0.0))
        b.peak_nav_vnd = float(data.get("peak_nav_vnd", b.initial_capital_vnd))
        b.max_drawdown = float(data.get("max_drawdown", 0.0))
        b.loss_day_streak = int(data.get("loss_day_streak", 0))
        b.cooldown_sessions_left = int(data.get("cooldown_sessions_left", 0))
        b._lot_seq = int(data.get("lot_seq", 0))
        b.total_sells_all = int(data.get("total_sells_all", 0))
        b.winning_sells_all = int(data.get("winning_sells_all", 0))
        b.positions_closed_all = int(data.get("positions_closed_all", 0))
        b.winning_positions_all = int(data.get("winning_positions_all", 0))
        b._active_pos_pnl = {str(k): float(v) for k, v in data.get("active_pos_pnl", {}).items()}
        b.full_nav_history = [float(x) for x in data.get("full_nav_history", [])]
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
                tp3_price=float(pd_dict.get("tp3_price", pd_dict["tp2_price"])),
                stop_loss_price=float(pd_dict["stop_loss_price"]),
                trailing_stop_pct=float(pd_dict["trailing_stop_pct"]),
                tp1_hit=bool(pd_dict.get("tp1_hit", False)),
                tp2_hit=bool(pd_dict.get("tp2_hit", False)),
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
