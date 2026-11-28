"""Unit tests for MAVE-Q v7 VirtualPaperBroker (Bracket Orders, T+2.5, Floor Traps) & 9 Rival Bots."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from vn_rsi.data.market_rules import load_market_rules
from vn_rsi.data.providers import SyntheticVNMarketProvider
from vn_rsi.dsl.ast_spec import compute_feature_panel
from vn_rsi.v7_production.market_calendar import VNMarketCalendar
from vn_rsi.v7_production.paper_broker import DayBar, SignalTicket, VirtualPaperBroker
from vn_rsi.v7_production.rival_bots import build_9_rival_bots


def _bar(
    sym: str,
    o: float,
    h: float,
    l: float,  # noqa: E741
    c: float,
    ceil: float = 107_000.0,
    flr: float = 93_000.0,
    hit_ceil: bool = False,
    hit_flr: bool = False,
) -> DayBar:
    return DayBar(
        symbol=sym,
        exchange="HOSE",
        open=o,
        high=h,
        low=l,
        close=c,
        ceiling_price=ceil,
        floor_price=flr,
        adv_20d=200_000_000_000.0,
        hit_ceiling=hit_ceil,
        hit_floor=hit_flr,
        is_halted=False,
    )


def _ticket(sym: str, sig_d: str = "2026-11-25") -> SignalTicket:
    return SignalTicket(
        symbol=sym,
        signal_date=sig_d,
        action="BUY_BRACKET",
        entry_low=99_000.0,
        entry_high=101_000.0,
        tp1_price=106_000.0,
        tp2_price=112_000.0,
        trailing_stop_pct=0.04,
        stop_loss_price=95_000.0,
        risk_reward_ratio=2.0,
        position_size_shares=1_000,
        confidence_pct=78.0,
        veteran_rationale_vi="Test bracket",
    )


def test_paper_broker_t25_lock_tp1_tp2_and_floor_trap() -> None:
    rules = load_market_rules("configs/market_rules.yaml")
    cal = VNMarketCalendar()
    broker = VirtualPaperBroker("TestBot", rules, cal, initial_capital_vnd=1_000_000_000.0, max_positions=4)

    # Day 0 (Thu 2026-11-26): Fill inside entry [99k, 101k] -> PENDING_T0
    broker.process_trading_day(date(2026, 11, 26), {"FPT": _bar("FPT", 100_000, 101_500, 99_200, 100_500)}, [_ticket("FPT")])
    assert "FPT" in broker.positions
    assert broker.positions["FPT"].total_shares == 1_000
    assert broker.positions["FPT"].available_shares == 0
    assert broker.event_counts["BUY_FILLED"] == 1

    # Day 1 (Fri 2026-11-27): SL breached intraday (low=94,000 <= 95,000), MUST NOT sell because PENDING_T1!
    broker.process_trading_day(date(2026, 11, 27), {"FPT": _bar("FPT", 98_000, 98_500, 94_000, 96_000)}, [])
    assert broker.positions["FPT"].total_shares == 1_000
    assert broker.event_counts["LOCKED_T25"] == 1

    # Day 2 (Mon 2026-11-30): PENDING_T2 -> still locked EOD
    broker.process_trading_day(date(2026, 11, 30), {"FPT": _bar("FPT", 99_000, 102_000, 98_500, 101_000)}, [])
    assert broker.positions["FPT"].available_shares == 0

    # Day 3 (Tue 2026-12-01): AVAILABLE_T25! Hits TP1=106,000 -> sells 50% (500 shares), raises SL to breakeven!
    broker.process_trading_day(date(2026, 12, 1), {"FPT": _bar("FPT", 102_000, 107_000, 101_500, 106_500, ceil=108_000)}, [])
    assert broker.event_counts["TP1_PARTIAL"] == 1
    assert broker.positions["FPT"].total_shares == 500
    assert broker.positions["FPT"].tp1_hit is True
    assert broker.positions["FPT"].stop_loss_price >= 100_000.0

    # Day 4 (Wed 2026-12-02): Floor-locked (-7%) while SL is below market -> FLOOR_TRAPPED, refuses sell!
    broker.process_trading_day(
        date(2026, 12, 2),
        {"FPT": _bar("FPT", 99_100, 99_100, 99_100, 99_100, flr=99_100, hit_flr=True)},
        [],
    )
    assert broker.event_counts["FLOOR_TRAPPED"] == 1
    assert broker.positions["FPT"].total_shares == 500

    # Day 5 (Thu 2026-12-03): Opens gap-up above TP2=112,000 -> TP2_FULL closes remaining 500 shares!
    broker.process_trading_day(date(2026, 12, 3), {"FPT": _bar("FPT", 112_500, 113_000, 111_500, 112_500, ceil=115_000)}, [])
    assert broker.event_counts["TP2_FULL"] == 1
    assert "FPT" not in broker.positions


def test_paper_broker_anti_fomo_gap_cancel_and_gap_down_sl() -> None:
    rules = load_market_rules("configs/market_rules.yaml")
    cal = VNMarketCalendar()
    broker = VirtualPaperBroker("TestGap", rules, cal, initial_capital_vnd=1_000_000_000.0)

    # Anti-FOMO Gap-Up: open=103,000 > entry_high=101,000 -> CANCELLED_FOMO_GAP!
    broker.process_trading_day(date(2026, 11, 26), {"VCB": _bar("VCB", 103_000, 104_000, 102_500, 103_500)}, [_ticket("VCB")])
    assert "VCB" not in broker.positions
    assert broker.event_counts["CANCELLED_FOMO_GAP"] == 1

    # Enter VCB normally, hold past T+2.5, then gap-down below SL=95,000 -> fills at open=92,000 (SL_GAP_DOWN)!
    broker.process_trading_day(date(2026, 11, 27), {"VCB": _bar("VCB", 100_000, 100_800, 99_500, 100_000)}, [_ticket("VCB")])
    broker.process_trading_day(date(2026, 11, 30), {"VCB": _bar("VCB", 100_000, 100_500, 99_500, 100_000)}, [])
    broker.process_trading_day(date(2026, 12, 1), {"VCB": _bar("VCB", 100_000, 100_500, 99_500, 100_000)}, [])
    broker.process_trading_day(date(2026, 12, 2), {"VCB": _bar("VCB", 92_000, 93_500, 91_500, 93_000, flr=91_000)}, [])
    assert broker.event_counts["SL_GAP_DOWN"] == 1
    assert "VCB" not in broker.positions
    assert broker.trade_log[-1]["price"] == 92_000.0


def test_all_9_rival_bots_strict_causality_atol_1e9() -> None:
    rules = load_market_rules("configs/market_rules.yaml")
    bundle = SyntheticVNMarketProvider().fetch_bundle("vn30", "2019-01-02", "2020-06-30", rules, seed=11)
    panel_a = compute_feature_panel(bundle.bars, bundle.fundamentals_pit)
    dates = pd.DatetimeIndex(panel_a["close"].index)
    cut_dt = dates[180]

    bars_b = bundle.bars.copy()
    mask_fut = bars_b["date"] > cut_dt
    bars_b.loc[mask_fut, "close"] = bars_b.loc[mask_fut, "close"] * 1.45
    bars_b.loc[mask_fut, "high"] = bars_b.loc[mask_fut, "high"] * 1.45
    bars_b.loc[mask_fut, "low"] = bars_b.loc[mask_fut, "low"] * 1.45
    bars_b.loc[mask_fut, "volume"] = bars_b.loc[mask_fut, "volume"] * 3.0
    panel_b = compute_feature_panel(bars_b, bundle.fundamentals_pit)

    bots = build_9_rival_bots()
    assert len(bots) == 9
    for bot in bots:
        sc_a = bot.compute_score_matrix(panel_a).loc[:cut_dt].fillna(0.0).to_numpy()
        sc_b = bot.compute_score_matrix(panel_b).loc[:cut_dt].fillna(0.0).to_numpy()
        diff = float(np.max(np.abs(sc_a - sc_b)))
        assert diff <= 1e-9, f"Look-ahead leakage in {bot.bot_name}: diff={diff}"
