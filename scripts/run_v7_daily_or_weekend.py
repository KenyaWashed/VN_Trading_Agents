"""Central Circadian CLI (`scripts/run_v7_daily_or_weekend.py`).

Automatically inspects `VNMarketCalendar` (Asia/Ho_Chi_Minh UTC+7):
- Trading Day (Mon-Fri, non-holiday): runs `run_trading_day_cycle`
- Closed Day (Sat/Sun/VN Holiday): runs `run_weekend_self_improvement_cycle`
Supports `--auto-calendar`, `--force-daily-trade`, `--force-weekend-improve`, and `--replay-full`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from vn_rsi.data import SnapshotManager, load_market_rules
from vn_rsi.v7_production.circadian_daemon import CircadianOrchestrator
from vn_rsi.v7_production.market_calendar import MODE_TRADING_DAY, VNMarketCalendar

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sync_v81_multimarket(weekend_mode: bool = False) -> dict[str, object]:
    """Run Production v8.1 Multi-Market + Live News (MSCI/SPY) + 100k VND Micro-Autopilot alongside VN30 Arena."""
    try:
        import sys

        if str(REPO_ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "scripts"))
        from run_v81_multimarket_autopilot import run_v81_cycle

        return run_v81_cycle(sync_live_bars=False, recompute_cpcv=weekend_mode)
    except Exception as exc:
        return {"status": "WARN", "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="MAVE-Q v7 Circadian Production Runner")
    parser.add_argument("--snapshot-id", default="vn_real_v7_snapshot")
    parser.add_argument("--snapshot-root", default="data/snapshots")
    parser.add_argument("--market-rules", default="configs/market_rules.yaml")
    parser.add_argument("--state-dir", default="artifacts/v7_state")
    parser.add_argument("--ledger-path", default="logs/v7_live_signals_ledger.jsonl")
    parser.add_argument("--auto-calendar", action="store_true")
    parser.add_argument("--force-daily-trade", action="store_true")
    parser.add_argument("--force-weekend-improve", action="store_true")
    parser.add_argument("--replay-full", action="store_true")
    parser.add_argument("--as-of", default=None, help="Optional YYYY-MM-DD override")
    args = parser.parse_args()

    rules = load_market_rules(REPO_ROOT / args.market_rules)
    snap = SnapshotManager(REPO_ROOT / args.snapshot_root).load_snapshot(args.snapshot_id)
    orch = CircadianOrchestrator(
        market_rules=rules,
        state_dir=REPO_ROOT / args.state_dir,
        ledger_path=REPO_ROOT / args.ledger_path,
    )

    if args.replay_full:
        out = orch.run_historical_circadian_replay(snap, enable_weekend_learning=True, reset_accounts=True)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    as_of_d = datetime.fromisoformat(args.as_of).date() if args.as_of else None
    if args.force_weekend_improve:
        res = orch.run_weekend_self_improvement_cycle(snap, as_of_date=as_of_d)
        v81 = _sync_v81_multimarket(weekend_mode=True)
        print(json.dumps({"v7_arena": res, "v81_multimarket": v81}, indent=2, ensure_ascii=False))
        return

    if args.force_daily_trade:
        res = orch.run_trading_day_cycle(snap, as_of_date=as_of_d)
        v81 = _sync_v81_multimarket(weekend_mode=False)
        print(json.dumps({"v7_arena": res, "v81_multimarket": v81}, indent=2, ensure_ascii=False))
        return

    cal = VNMarketCalendar()
    latest_bar_d = snap.bars["date"].max().date()
    st = cal.get_status(latest_bar_date=latest_bar_d)
    if st.operating_mode == MODE_TRADING_DAY:
        res = orch.run_trading_day_cycle(snap, as_of_date=as_of_d)
        v81 = _sync_v81_multimarket(weekend_mode=False)
    else:
        res = orch.run_weekend_self_improvement_cycle(snap, as_of_date=as_of_d)
        v81 = _sync_v81_multimarket(weekend_mode=True)
    print(
        json.dumps(
            {"calendar_status": st.operating_mode, "reason": st.reason, "result": res, "v81_multimarket": v81},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
