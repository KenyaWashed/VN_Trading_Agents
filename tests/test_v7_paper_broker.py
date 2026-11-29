"""Unit tests for MAVE-Q v7 VirtualPaperBroker (Bracket Orders, T+2.5, Floor Traps) & 9 Rival Bots."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from vn_rsi.data.market_rules import load_market_rules
from vn_rsi.data.providers import SyntheticVNMarketProvider
from vn_rsi.dsl.ast_spec import compute_feature_panel
from vn_rsi.models.maveq_v7_engine import check_intraday_geometry, risk_reward_intraday_take_profits
from vn_rsi.v7_production.market_calendar import VNMarketCalendar
from vn_rsi.v7_production.paper_broker import (
    DayBar,
    SignalTicket,
    VirtualPaperBroker,
    compute_vn_risk_shares,
)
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


def test_v72_intraday_same_day_1r_2r_3r_eod_and_7gate_risk() -> None:
    """Verify v7.2 tradingbot-adapted Intraday Same-Day lifecycle, 7-gate risk filter, & EOD ATC flat close."""
    rules = load_market_rules("configs/market_rules.yaml")
    cal = VNMarketCalendar()
    broker = VirtualPaperBroker(
        "V72Intraday", rules, cal, initial_capital_vnd=1_000_000_000.0, max_positions=3, intraday_same_day=True
    )

    # 1. Geometry gate rejects bloated v7.1 swing SL (-8%) in intraday mode
    bloated = check_intraday_geometry(
        entry_low=99_000.0, entry_high=100_000.0, stop_loss=91_500.0, tp1_price=112_000.0, ceiling_price=107_000.0
    )
    assert bloated.ok is False
    assert "stop_distance_out_of_range" in bloated.reasons

    # 2. Valid tight 1R/2R/3R intraday ticket (`SL=-1.2%`, `TP1=+1.38%`, `TP2=+2.58%`, `TP3=+3.72%`)
    tp1, tp2, tp3 = risk_reward_intraday_take_profits(
        planned_entry=100_000.0, stop_loss=98_800.0, ceiling_price=107_000.0
    )
    shares_risk = compute_vn_risk_shares(
        equity_vnd=1_000_000_000.0, risk_pct=0.0065, entry_price=100_000.0, stop_loss_price=98_800.0
    )
    assert shares_risk >= 1_000 and shares_risk % 100 == 0

    def _intra_tkt(sym: str, sig_d: str, sl: float = 98_800.0) -> SignalTicket:
        return SignalTicket(
            symbol=sym,
            signal_date=sig_d,
            action="BUY_BRACKET",
            entry_low=99_700.0,
            entry_high=100_300.0,
            tp1_price=tp1,
            tp2_price=tp2,
            tp3_price=tp3,
            trailing_stop_pct=0.012,
            stop_loss_price=sl,
            risk_reward_ratio=2.15,
            position_size_shares=2_000,
            confidence_pct=84.0,
            veteran_rationale_vi="v7.2 intraday test",
        )

    # Session 1 (2026-11-23): Hits TP1 & TP2 intraday, closes below TP3 -> remaining 25% exits via EOD_SAME_DAY_CLOSE!
    broker.process_trading_day(
        date(2026, 11, 23),
        {"FPT": _bar("FPT", 100_000, tp2 + 200, 99_600, tp2 - 100)},
        [_intra_tkt("FPT", "2026-11-23")],
    )
    assert broker.event_counts["TP1_PARTIAL"] == 1
    assert broker.event_counts["TP2_PARTIAL"] == 1
    assert broker.event_counts["EOD_SAME_DAY_CLOSE"] == 1
    assert len(broker.positions) == 0  # Strictly flat overnight!

    # Session 2..4: Three consecutive SL_INTRADAY losing days -> triggers Session 5 COOL_DOWN_SKIP!
    for d_loss in (date(2026, 11, 24), date(2026, 11, 25), date(2026, 11, 26)):
        broker.process_trading_day(
            d_loss,
            {"VCB": _bar("VCB", 100_000, 100_200, 98_200, 98_500)},
            [_intra_tkt("VCB", d_loss.isoformat())],
        )
    assert broker.event_counts["SL_INTRADAY"] == 3
    assert broker.cooldown_sessions_left == 1

    # Session 5 (2026-11-27): Cool-down skips entry!
    broker.process_trading_day(
        date(2026, 11, 27),
        {"VCB": _bar("VCB", 100_000, 104_500, 99_800, 104_000)},
        [_intra_tkt("VCB", "2026-11-27")],
    )
    assert broker.event_counts["COOL_DOWN_SKIP"] == 1
    assert len(broker.positions) == 0
