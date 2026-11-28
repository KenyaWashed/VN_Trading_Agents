"""Unit tests for MAVE-Q v6 Live-Action 10-Bot Arena & Stateful T+2.5 Blotter."""

from __future__ import annotations

from pathlib import Path

from vn_rsi.data.market_rules import load_market_rules
from vn_rsi.data.providers import SyntheticVNMarketProvider
from vn_rsi.data.snapshots import MarketSnapshot
from vn_rsi.live_arena import StatefulT25Blotter, build_9_rival_bots, run_live_arena
from vn_rsi.live_arena.live_blotter import verify_live_forward_ledger


def test_live_bot_arena_causal_replay_and_sha256_ledger(tmp_path: Path) -> None:
    rules = load_market_rules("configs/market_rules.yaml")
    assert len(build_9_rival_bots()) == 9
    blotter = StatefulT25Blotter("TEST_BOT", rules)
    assert blotter.blotter_snapshot()["cash_vnd"] == 1_000_000_000.0

    bundle = SyntheticVNMarketProvider().fetch_bundle("vn30", "2019-01-02", "2020-07-31", rules, seed=42)
    snap = MarketSnapshot("test_v6_live", tmp_path, bundle.bars, bundle.fundamentals_pit, bundle.index_membership, bundle.benchmark, {})

    ledger = tmp_path / "live_forward_signals.jsonl"
    out = run_live_arena(snap, rules, mode="live-step", state_dir=tmp_path / "arena_state", ledger_path=ledger)
    assert len(out["leaderboard"]) == 10
    ok, cnt = verify_live_forward_ledger(ledger)
    assert ok is True and cnt == 1
