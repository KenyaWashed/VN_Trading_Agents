"""CLI for Task 05 (v6): Run Live-Action 10-Bot Arena (`live-step` or `event-replay`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vn_rsi.data import SnapshotManager, load_market_rules
from vn_rsi.live_arena.stream_arena import run_live_arena
from vn_rsi.models.attention_nas import HybridCellGenome
from vn_rsi.utils import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="MAVE-Q v6 Live-Action 10-Bot Arena")
    parser.add_argument("--mode", choices=("live-step", "event-replay"), default="live-step")
    parser.add_argument("--snapshot-id", default="vn_real_v7_snapshot")
    parser.add_argument("--out", default="logs/v6_live_bot_arena.json")
    args = parser.parse_args()

    rules = load_market_rules(REPO_ROOT / "configs/market_rules.yaml")
    snap_mgr = SnapshotManager(REPO_ROOT / "data/snapshots")
    snap_id = args.snapshot_id if (REPO_ROOT / "data/snapshots" / args.snapshot_id).exists() else "vn_real_empirical_snapshot"
    snap = snap_mgr.load_snapshot(snap_id)
    v6_cfg = load_yaml(REPO_ROOT / "configs/maveq_v6.yaml")
    genome = HybridCellGenome.from_dict(v6_cfg["champion_genome"]) if "champion_genome" in v6_cfg else None

    res = run_live_arena(snap, rules, mode=args.mode, champion_genome=genome)
    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "LIVE_ARENA_DONE", "mode": args.mode, "latency_ms": res["latency_ms"], "top3": res.get("leaderboard", [])[:3]}, indent=2))


if __name__ == "__main__":
    main()
