"""Parity and Web Dashboard tests (`node --check`, Python vs JS bracket parity, smoke check)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

from vn_rsi.data.market_rules import load_market_rules
from vn_rsi.v7_production.market_calendar import VNMarketCalendar
from vn_rsi.v7_production.paper_broker import DayBar, SignalTicket, VirtualPaperBroker

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_js_syntax_and_python_js_bracket_parity() -> None:
    """Verify JS syntax with `node --check` and exact VND/NAV/trade parity with `VirtualPaperBroker`."""
    node_exe = shutil.which("node")
    if node_exe is None:
        raise AssertionError("Node.js binary is required on PATH for web parity verification.")

    for js_rel in ("site/js/v7_bracket_backtester.js", "site/js/v7_app.js"):
        chk = subprocess.run([node_exe, "--check", str(REPO_ROOT / js_rel)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"node --check failed for {js_rel}: {chk.stderr}"

    # Build deterministic 6-session test touching Anti-FOMO Gap, Entry Fill, T+2.5 Lock, TP1 50%, & SL_HARD
    cal = VNMarketCalendar()
    rules = load_market_rules(REPO_ROOT / "configs/market_rules.yaml")
    broker = VirtualPaperBroker("PARITY", rules, calendar=cal, initial_capital_vnd=1_000_000_000.0, max_positions=1)

    start_d = date(2024, 1, 8)  # Monday -> 5 consecutive trading weekdays + next Mon
    dates: list[date] = []
    cur = start_d
    while len(dates) < 6:
        if cal.is_trading_day(cur):
            dates.append(cur)
        cur += timedelta(days=1)

    # Day 0: FOMO gap above entry_high -> CANCELLED_FOMO_GAP
    # Day 1: Normal Entry fill at open=50,000 inside [49,000, 50,500]
    # Day 2 (T+1): Drops below SL=47,000 -> LOCKED_T25!
    # Day 3 (T+2): Rebounds inside band -> still LOCKED_T25/PENDING_T2
    # Day 4 (T+3, AVAILABLE_T25): Spikes to 54,000 >= TP1=53,500 -> TP1_PARTIAL 50% + breakeven SL!
    # Day 5: Drops to 49,500 <= raised breakeven SL (50,100) -> SL_HARD remaining 50%!
    ohlc_seq = [
        (51_000.0, 51_500.0, 50_600.0, 51_000.0),
        (50_000.0, 50_400.0, 49_500.0, 50_200.0),
        (48_500.0, 48_800.0, 46_800.0, 48_000.0),
        (49_200.0, 51_000.0, 49_000.0, 50_800.0),
        (51_200.0, 54_000.0, 51_000.0, 53_800.0),
        (51_000.0, 51_200.0, 49_500.0, 49_600.0),
    ]
    ticket = SignalTicket(
        symbol="FPT",
        signal_date="2024-01-05",
        action="BUY_BRACKET",
        entry_low=49_000.0,
        entry_high=50_500.0,
        tp1_price=53_500.0,
        tp2_price=57_000.0,
        trailing_stop_pct=0.05,
        stop_loss_price=47_000.0,
        risk_reward_ratio=2.0,
        position_size_shares=10_000,
        confidence_pct=82.0,
        veteran_rationale_vi="Parity check",
    )

    js_days: list[dict[str, object]] = []
    for i, d in enumerate(dates):
        o, h, low_p, c = ohlc_seq[i]
        bar = DayBar(
            symbol="FPT",
            exchange="HOSE",
            open=o,
            high=h,
            low=low_p,
            close=c,
            ceiling_price=55_000.0,
            floor_price=45_000.0,
            adv_20d=2e11,
            hit_ceiling=False,
            hit_floor=False,
            is_halted=False,
        )
        pending = [ticket] if i in (0, 1) else []
        broker.process_trading_day(d, {"FPT": bar}, pending)
        js_days.append(
            {
                "date": d.isoformat(),
                "barsBySymbol": {
                    "FPT": {
                        "symbol": "FPT",
                        "exchange": "HOSE",
                        "open": o,
                        "high": h,
                        "low": low_p,
                        "close": c,
                        "ceiling": 55_000.0,
                        "floor": 45_000.0,
                        "adv20d": 2e11,
                        "hitCeiling": False,
                        "hitFloor": False,
                        "isHalted": False,
                    }
                },
                "pendingTickets": (
                    [
                        {
                            "symbol": "FPT",
                            "action": "BUY_BRACKET",
                            "entryLow": 49_000.0,
                            "entryHigh": 50_500.0,
                            "tp1Price": 53_500.0,
                            "tp2Price": 57_000.0,
                            "stopLossPrice": 47_000.0,
                            "trailingStopPct": 0.05,
                            "positionSizeShares": 10_000,
                        }
                    ]
                    if i in (0, 1)
                    else []
                ),
            }
        )

    js_script = (
        "const bt = require('./site/js/v7_bracket_backtester.js');"
        "const days = JSON.parse(process.argv[1]);"
        "const out = bt.simulateTicketsSeries(days, { initialCapitalVnd: 1e9, maxPositions: 1, minHoldBars: 3, enforceT25: true });"
        "console.log(JSON.stringify(out));"
    )
    proc = subprocess.run(
        [node_exe, "-e", js_script, json.dumps(js_days)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node parity run failed: {proc.stderr}"
    js_out = json.loads(proc.stdout)

    assert broker.event_counts["CANCELLED_FOMO_GAP"] == js_out["eventCounts"]["CANCELLED_FOMO_GAP"] == 1
    assert broker.event_counts["LOCKED_T25"] == js_out["eventCounts"]["LOCKED_T25"] == 1
    assert broker.event_counts["TP1_PARTIAL"] == js_out["eventCounts"]["TP1_PARTIAL"] == 1
    assert broker.event_counts["SL_HARD"] == js_out["eventCounts"]["SL_HARD"] == 1
    assert abs(broker.cash_vnd - float(js_out["cashVnd"])) <= 1.0
    assert abs(broker.realized_pnl_vnd - float(js_out["realizedPnlVnd"])) <= 1.0

    # Also verify < 50ms single-stock backtest speed in Node
    bt_proc = subprocess.run(
        [
            node_exe,
            "-e",
            "const bt=require('./site/js/v7_bracket_backtester.js');"
            "const cs=[]; for(let i=0;i<500;i++){cs.push({time:'2023-01-01',open:50000,high:51000,low:49000,close:50200,volume:1e6});}"
            "const r=bt.runBacktest('FPT', cs, {}); console.log(JSON.stringify({ms:r.elapsedMs, n:r.equityCurve.length}));",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bt_proc.returncode == 0
    bt_info = json.loads(bt_proc.stdout)
    assert bt_info["n"] == 500
    assert bt_info["ms"] < 50.0


def test_python_js_v72_intraday_same_day_parity() -> None:
    """Verify exact VND/NAV/event parity between Python `intraday_same_day=True` and JS `intradaySameDay: true`."""
    node_exe = shutil.which("node")
    assert node_exe is not None

    cal = VNMarketCalendar()
    rules = load_market_rules(REPO_ROOT / "configs/market_rules.yaml")
    broker = VirtualPaperBroker(
        "PARITY_V72", rules, calendar=cal, initial_capital_vnd=1_000_000_000.0, max_positions=2, intraday_same_day=True
    )

    # 4 sessions covering: (1) TP1+TP2+EOD_SAME_DAY_CLOSE, (2) TP1+BREAKEVEN_STOP, (3) TP1+TP2+TP3_FULL, (4) SL_INTRADAY
    sessions = [
        (date(2026, 11, 23), (100_000.0, 102_800.0, 99_600.0, 102_200.0)),
        (date(2026, 11, 24), (100_000.0, 101_600.0, 99_700.0, 100_000.0)),
        (date(2026, 11, 25), (100_000.0, 104_200.0, 99_800.0, 104_000.0)),
        (date(2026, 11, 26), (100_000.0, 100_300.0, 98_400.0, 98_600.0)),
    ]
    js_days: list[dict[str, object]] = []
    for d, (o, h, low_p, c) in sessions:
        tkt = SignalTicket(
            symbol="FPT",
            signal_date=d.isoformat(),
            action="BUY_BRACKET",
            entry_low=99_700.0,
            entry_high=100_300.0,
            tp1_price=101_400.0,
            tp2_price=102_600.0,
            tp3_price=103_800.0,
            trailing_stop_pct=0.012,
            stop_loss_price=98_800.0,
            risk_reward_ratio=2.17,
            position_size_shares=2_000,
            confidence_pct=85.0,
            veteran_rationale_vi="v7.2 parity",
        )
        bar = DayBar(
            symbol="FPT",
            exchange="HOSE",
            open=o,
            high=h,
            low=low_p,
            close=c,
            ceiling_price=107_000.0,
            floor_price=93_000.0,
            adv_20d=2e11,
            hit_ceiling=False,
            hit_floor=False,
            is_halted=False,
        )
        broker.process_trading_day(d, {"FPT": bar}, [tkt])
        js_days.append(
            {
                "date": d.isoformat(),
                "barsBySymbol": {
                    "FPT": {
                        "symbol": "FPT",
                        "exchange": "HOSE",
                        "open": o,
                        "high": h,
                        "low": low_p,
                        "close": c,
                        "ceiling": 107_000.0,
                        "floor": 93_000.0,
                        "adv20d": 2e11,
                        "hitCeiling": False,
                        "hitFloor": False,
                        "isHalted": False,
                    }
                },
                "pendingTickets": [
                    {
                        "symbol": "FPT",
                        "action": "BUY_BRACKET",
                        "entryLow": 99_700.0,
                        "entryHigh": 100_300.0,
                        "tp1Price": 101_400.0,
                        "tp2Price": 102_600.0,
                        "tp3Price": 103_800.0,
                        "stopLossPrice": 98_800.0,
                        "trailingStopPct": 0.012,
                        "positionSizeShares": 2_000,
                    }
                ],
            }
        )

    proc = subprocess.run(
        [
            node_exe,
            "-e",
            "const bt = require('./site/js/v7_bracket_backtester.js');"
            "const days = JSON.parse(process.argv[1]);"
            "console.log(JSON.stringify(bt.simulateTicketsSeries(days, { initialCapitalVnd: 1e9, maxPositions: 2, intradaySameDay: true })));",
            json.dumps(js_days),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node v7.2 parity run failed: {proc.stderr}"
    js_out = json.loads(proc.stdout)

    for ev in ("BUY_FILLED", "TP1_PARTIAL", "TP2_PARTIAL", "TP3_FULL", "BREAKEVEN_STOP", "EOD_SAME_DAY_CLOSE", "SL_INTRADAY"):
        assert broker.event_counts[ev] == js_out["eventCounts"][ev], f"Mismatch on {ev}: py={broker.event_counts[ev]} js={js_out['eventCounts'][ev]}"
    assert abs(broker.cash_vnd - float(js_out["cashVnd"])) <= 1.0
    assert abs(broker.realized_pnl_vnd - float(js_out["realizedPnlVnd"])) <= 1.0


def test_site_data_present_if_exported() -> None:
    """When site/data JSONs exist, scripts/serve_v7_dashboard.py --check must pass HTTP 200 smoke test."""
    meta_path = REPO_ROOT / "site/data/meta.json"
    if not meta_path.exists():
        return
    p = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/serve_v7_dashboard.py"), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, f"serve_v7_dashboard --check failed: {p.stdout}\n{p.stderr}"
