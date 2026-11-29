"""Sync Daily / Historical Real VN Market Data (`2019-01-02` -> Today) into Immutable Parquet Snapshot."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from vn_rsi.data import DataQASuite, SnapshotManager, load_market_rules
from vn_rsi.v7_production.tv_market_feed import TradingViewFeedEngine

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 02: Sync Real VN Market Data (TradingView-compatible)")
    parser.add_argument("--start", default="2019-01-02")
    parser.add_argument("--end", default="auto")
    parser.add_argument("--snapshot-id", default="vn_real_v7_snapshot")
    parser.add_argument("--snapshot-root", default="data/snapshots")
    parser.add_argument("--market-rules", default="configs/market_rules.yaml")
    parser.add_argument("--rate-limit", type=float, default=0.15)
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    end_str = date.today().isoformat() if args.end == "auto" else args.end
    rules = load_market_rules(REPO_ROOT / args.market_rules)
    snap_root = REPO_ROOT / args.snapshot_root

    feed = TradingViewFeedEngine(rate_limit_seconds=args.rate_limit)
    bundle = feed.fetch_real_bundle(
        start_date=args.start,
        end_date=end_str,
        market_rules=rules,
        allow_fallback=args.allow_fallback,
        snapshot_cache_dir=snap_root,
        snapshot_id=args.snapshot_id,
    )

    mgr = SnapshotManager(snap_root)
    snap = mgr.write_snapshot(
        snapshot_id=args.snapshot_id,
        bundle=bundle,
        config_metadata={"start": args.start, "end": end_str, "pipeline": "v7_production"},
        overwrite=args.overwrite,
    )
    qa = DataQASuite(rules).run_all(snap, require_delisted=False)
    if not qa.passed:
        raise SystemExit(f"DataQASuite FAILED on {args.snapshot_id}: {qa.checks}")

    summary = {
        "snapshot_id": snap.snapshot_id,
        "provider_name": bundle.provider_name,
        "is_synthetic": snap.is_synthetic,
        "symbols_count": snap.manifest.get("symbols_count"),
        "row_counts": snap.manifest.get("row_counts"),
        "date_min": snap.manifest.get("date_min"),
        "date_max": snap.manifest.get("date_max"),
        "reconciliation_summary": bundle.reconciliation_summary,
        "qa_passed": qa.passed,
        "qa_checks": qa.checks,
    }
    qa_path = REPO_ROOT / "logs/v7_real_market_qa.json"
    qa_path.parent.mkdir(parents=True, exist_ok=True)
    qa_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
