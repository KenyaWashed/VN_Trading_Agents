"""Task 04 (v6): Fetch Lawful Real Empirical VN Market Data (2019-2026) + Run DataQASuite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vn_rsi.data import DataQASuite, SnapshotManager, load_market_rules
from vn_rsi.v7_production.tv_market_feed import TradingViewFeedEngine

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch real VN equity bars (vnstock -> Yahoo .VN -> cache)")
    parser.add_argument("--start-date", default="2019-01-02")
    parser.add_argument("--end-date", default="2026-12-31")
    parser.add_argument("--snapshot-id", default="vn_real_empirical_snapshot")
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rules = load_market_rules(REPO_ROOT / "configs/market_rules.yaml")
    snap_root = REPO_ROOT / "data/snapshots"
    mgr = SnapshotManager(snap_root)

    # Prefer verified vn_real_v7_snapshot cache if network rate-limits or --allow-fallback
    bundle = TradingViewFeedEngine().fetch_real_bundle(
        start_date=args.start_date,
        end_date=args.end_date,
        market_rules=rules,
        allow_fallback=args.allow_fallback,
        snapshot_cache_dir=snap_root,
        snapshot_id="vn_real_v7_snapshot",
    )
    snap = mgr.write_snapshot(
        snapshot_id=args.snapshot_id,
        bundle=bundle,
        config_metadata={"task": "v6_task04_real_vn_data"},
        overwrite=args.overwrite,
    )
    qa = DataQASuite(rules).run_all(snap, require_delisted=bool(snap.is_synthetic))
    out = {
        "snapshot_id": args.snapshot_id,
        "provider_name": bundle.provider_name,
        "is_synthetic": snap.is_synthetic,
        "qa_passed": qa.passed,
        "checks": qa.checks,
        "reconciliation_summary": bundle.reconciliation_summary,
    }
    log_p = REPO_ROOT / "logs/v6_real_market_qa.json"
    log_p.parent.mkdir(parents=True, exist_ok=True)
    log_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if not qa.passed:
        raise SystemExit("DataQASuite failed on real VN snapshot.")


if __name__ == "__main__":
    main()
