"""Unit tests for MAVE-Q v7 VNMarketCalendar (`UTC+7`) and TradingView-Compatible Market Feed."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from vn_rsi.data.market_rules import load_market_rules
from vn_rsi.data.qa import DataQASuite
from vn_rsi.data.snapshots import MarketSnapshot
from vn_rsi.v7_production.market_calendar import (
    MODE_MARKET_CLOSED_WEEKLY_RSI,
    MODE_TRADING_DAY,
    VN_TZ,
    VNMarketCalendar,
)
from vn_rsi.v7_production.tv_market_feed import (
    TradingViewFeedEngine,
    parse_tradingview_webhook_payload,
    to_lightweight_charts_candles,
)


def test_vn_market_calendar_sessions_holidays_and_t25() -> None:
    cal = VNMarketCalendar()

    # Weekday trading session checks (2026-11-27 is Friday, non-holiday)
    st_morning = cal.get_status(datetime(2026, 11, 27, 10, 15, tzinfo=VN_TZ))
    assert st_morning.is_trading_day is True
    assert st_morning.session_phase == "MORNING_SESSION"
    assert st_morning.operating_mode == MODE_TRADING_DAY

    st_atc = cal.get_status(datetime(2026, 11, 27, 15, 20, tzinfo=VN_TZ))
    assert st_atc.session_phase == "POST_CLOSE_ATC"
    assert st_atc.operating_mode == MODE_TRADING_DAY

    # Saturday -> Weekend Self-Improvement Mode
    st_sat = cal.get_status(datetime(2026, 11, 28, 10, 0, tzinfo=VN_TZ))
    assert st_sat.is_weekend is True
    assert st_sat.operating_mode == MODE_MARKET_CLOSED_WEEKLY_RSI

    # Vietnamese Tet Holiday (2026-02-18) -> Closed Mode
    st_tet = cal.get_status(datetime(2026, 2, 18, 10, 0, tzinfo=VN_TZ))
    assert st_tet.is_vn_holiday is True
    assert st_tet.operating_mode == MODE_MARKET_CLOSED_WEEKLY_RSI

    # No-new-bar exchange holiday auto-detection after 15:05 ICT
    st_nobar = cal.get_status(
        datetime(2026, 11, 27, 15, 10, tzinfo=VN_TZ),
        latest_bar_date=date(2026, 11, 26),
    )
    assert st_nobar.operating_mode == MODE_MARKET_CLOSED_WEEKLY_RSI

    # T+2.5 Settlement skipping weekend (buy on Thursday 2026-11-26 -> T+2 = Monday 2026-11-30, T+3 EOD = Tue 2026-12-01)
    buy_thu = date(2026, 11, 26)
    assert cal.compute_t25_settlement_afternoon_date(buy_thu) == date(2026, 11, 30)
    assert cal.compute_t25_available_eod_date(buy_thu) == date(2026, 12, 1)
    assert cal.get_settlement_stage(buy_thu, buy_thu) == "PENDING_T0"
    assert cal.get_settlement_stage(buy_thu, date(2026, 11, 27)) == "PENDING_T1"
    assert cal.get_settlement_stage(buy_thu, date(2026, 11, 30)) == "PENDING_T2"
    assert cal.get_settlement_stage(buy_thu, date(2026, 12, 1)) == "AVAILABLE_T25"


def test_tradingview_webhook_and_lightweight_charts_schema() -> None:
    payload = {
        "ticker": "HOSE:FPT",
        "time": "2026-11-27T14:45:00+07:00",
        "open": 135000,
        "high": 138500,
        "low": 134500,
        "close": 138000,
        "volume": 3250000,
        "action": "BUY",
    }
    parsed = parse_tradingview_webhook_payload(payload)
    assert parsed["symbol"] == "FPT"
    assert parsed["exchange"] == "HOSE"
    assert parsed["close"] == 138000.0
    assert parsed["time"] == "2026-11-27"

    rules = load_market_rules("configs/market_rules.yaml")
    feed = TradingViewFeedEngine(rate_limit_seconds=0.05)
    raw = pd.DataFrame(
        {
            "date": [pd.Timestamp("2026-11-25") + timedelta(days=i) for i in range(5)],
            "open": [100000.0, 101000.0, 102000.0, 103000.0, 104000.0],
            "high": [101500.0, 102500.0, 103500.0, 104500.0, 105500.0],
            "low": [99500.0, 100500.0, 101500.0, 102500.0, 103500.0],
            "close": [101000.0, 102000.0, 103000.0, 104000.0, 105000.0],
            "volume": [1e6, 1.1e6, 1.2e6, 1.3e6, 1.4e6],
        }
    )
    bars = feed._finalize_symbol_frame(raw, "FPT", "HOSE", "Technology", False, rules)
    candles = to_lightweight_charts_candles(bars, "FPT")
    assert len(candles) == 5
    for c in candles:
        assert {"time", "open", "high", "low", "close", "volume", "ceiling", "floor"}.issubset(c.keys())
        assert c["low"] <= c["close"] <= c["high"]
        assert c["floor"] <= c["close"] <= c["ceiling"]

    snap = MarketSnapshot(
        snapshot_id="test_tv",
        snapshot_dir=pd.Path(".") if hasattr(pd, "Path") else __import__("pathlib").Path("."),
        bars=bars,
        fundamentals_pit=pd.DataFrame(
            columns=["symbol", "fiscal_period_end", "announcement_date", "roe", "pb_ratio", "pe_ratio", "revenue_yoy", "debt_to_equity"]
        ),
        index_membership=pd.DataFrame(),
        benchmark=pd.DataFrame({"date": bars["date"], "symbol": "VNINDEX", "close": 1200.0, "return_1d": 0.002}),
        manifest={},
    )
    qa = DataQASuite(rules).run_all(snap, require_delisted=False)
    assert qa.passed is True
