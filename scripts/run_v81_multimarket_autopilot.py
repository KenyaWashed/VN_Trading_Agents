"""Daily / Weekend Circadian Autopilot for Production `MAVE-Q v8.1` & Research `MAVE-Q v9.0`.

Executes:
1. Lawful multi-market data load/refresh (`US_MACRO_MSCI`, `SAFE_HAVEN_MACRO`, `CRYPTO_SPOT_24_7`, `VN_HOSE_ODD_LOT`).
2. Live online RSS news harvesting (`Yahoo SPY/MSCI/GLD/BTC`, `Google News MSCI/SPY/Fed`, `VnExpress Kinh Doanh`)
   with anti-sycophancy rumor discounting.
3. Causal `SelfLearningMarketAllocator` market-pool selection + `100,000 VND` (`100k` -> `1B VND`) resting
   liquidity-pocket ticket generation and SHA-256 tamper-evident ledger append.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vn_rsi.models.maveq_v9_research import (
    DEFAULT_V9_CHAMPION,
    V9MultiMarketEngine,
    run_v9_cpcv_pbo_and_falsification,
)
from vn_rsi.v8_multimarket import (
    LiveNewsMacroHarvester,
    MultiMarketFeedSynchronizer,
    SelfLearningMarketAllocator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _append_sha256_ledger(ledger_path: Path, payload: dict[str, Any]) -> str:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    prev_hash = "0" * 64
    if ledger_path.exists():
        lines = [ln.strip() for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            prev_hash = str(json.loads(lines[-1]).get("sha256_seal", prev_hash))

    record = {**payload, "prev_hash": prev_hash}
    canonical = json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")
    seal = hashlib.sha256(canonical).hexdigest()
    record["sha256_seal"] = seal
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return seal


def run_v81_cycle(
    *,
    sync_live_bars: bool = False,
    recompute_cpcv: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    if verbose:
        print("[MAVE-Q v8.1] [1/4] Đồng bộ dữ liệu đa thị trường (26 mã Global + VN30)...", file=sys.stderr, flush=True)
    state_dir = REPO_ROOT / "artifacts/v81_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "v81_v9_multimarket_state.json"
    news_path = state_dir / "latest_news_intelligence.json"
    ledger_path = REPO_ROOT / "logs/v81_multimarket_signals_ledger.jsonl"

    bundle = MultiMarketFeedSynchronizer(REPO_ROOT).sync_or_load(
        "2019-01-02",
        None,
        force_refresh=sync_live_bars,
        verbose=verbose,
    )
    if verbose:
        print(
            "[MAVE-Q v8.1] [2/4] Quét tin tức trực tuyến (Yahoo SPY/MSCI, Google News, VnExpress)...",
            file=sys.stderr,
            flush=True,
        )
    news_digest = LiveNewsMacroHarvester(news_path).fetch_live_digest(allow_cached_fallback=True)
    if verbose:
        print(
            f"[MAVE-Q v8.1] [3/4] Đã lọc {news_digest.get('headlines_count', 0)} tin ({news_digest.get('news_regime_tone')}); đang chạy định tuyến Bandit & ví 100,000 VNĐ...",
            file=sys.stderr,
            flush=True,
        )

    existing: dict[str, Any] = {}
    if state_path.exists() and not recompute_cpcv:
        try:
            existing = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    if recompute_cpcv or not existing.get("leaderboard"):
        cpcv_rep = run_v9_cpcv_pbo_and_falsification(bundle, capital_vnd=100_000.0)
        champ_eng = V9MultiMarketEngine(bundle, DEFAULT_V9_CHAMPION)
        capital_tiers: dict[str, dict[str, Any]] = {}
        for cap in (100_000.0, 1_000_000.0, 10_000_000.0, 1_000_000_000.0):
            res = champ_eng.run_backtest(initial_capital_vnd=cap, start_date="2019-07-01")
            capital_tiers[f"{int(cap)}"] = {
                k: v for k, v in res.items() if k not in ("equity_curve", "trade_log")
            }
        champ_100k = cpcv_rep["champion_full_run"]
        existing = {
            "cpcv_pbo": cpcv_rep["global_pbo"],
            "pbo_gate_passed": cpcv_rep["pbo_gate_passed"],
            "leaderboard": cpcv_rep["leaderboard"],
            "cpcv_splits": cpcv_rep["splits"],
            "capital_tiers": capital_tiers,
            "champion_100k_summary": {
                k: v for k, v in champ_100k.items() if k not in ("equity_curve", "trade_log")
            },
            "champion_100k_equity_curve": champ_100k["equity_curve"],
            "champion_100k_recent_trades": champ_100k["trade_log"][-250:],
        }
    else:
        champ_eng = V9MultiMarketEngine(bundle, DEFAULT_V9_CHAMPION)
        champ_100k = champ_eng.run_backtest(initial_capital_vnd=100_000.0, start_date="2019-07-01")
        existing["champion_100k_summary"] = {
            k: v for k, v in champ_100k.items() if k not in ("equity_curve", "trade_log")
        }
        existing["champion_100k_equity_curve"] = champ_100k["equity_curve"]
        existing["champion_100k_recent_trades"] = champ_100k["trade_log"][-250:]
        existing.setdefault("capital_tiers", {})["100000"] = existing["champion_100k_summary"]

    alloc = SelfLearningMarketAllocator()
    for pool_k, sc_k in existing["champion_100k_summary"].get("pool_skills", {}).items():
        alloc.skill_log[pool_k] = float(sc_k)

    latest_date = champ_eng.all_dates[-1]
    live_tickets, pool_decisions = champ_eng.generate_tickets_for_next_session(
        as_of_date=latest_date,
        allocator=alloc,
        capital_vnd=100_000.0,
        live_news_digest=news_digest,
        max_tickets=6,
    )
    watchlist_levels = champ_eng.generate_live_watchlist_levels(
        as_of_date=latest_date,
        pool_decisions=pool_decisions,
        capital_vnd=100_000.0,
        max_items=6,
    )

    seal = _append_sha256_ledger(
        ledger_path,
        {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "as_of_date": latest_date,
            "production_version": "v8.1",
            "research_version": "v9.0",
            "news_regime_tone": news_digest.get("news_regime_tone", "NEUTRAL"),
            "active_pools": [d["pool"] for d in pool_decisions if d["allocation_weight"] > 0.04],
            "tickets_100k": [t.to_dict() for t in live_tickets],
        },
    )

    state_payload = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "production_version": "v8.1",
        "research_version": "v9.0",
        "is_synthetic": bundle.is_synthetic,
        "date_min": bundle.date_min,
        "date_max": bundle.date_max,
        "as_of_date": latest_date,
        "sha256_seal": seal,
        "symbols_count": bundle.manifest["symbols_count"],
        "total_bars": bundle.manifest["total_bars"],
        "cpcv_pbo": existing["cpcv_pbo"],
        "pbo_gate_passed": existing["pbo_gate_passed"],
        "leaderboard": existing["leaderboard"],
        "cpcv_splits": existing["cpcv_splits"],
        "capital_tiers": existing["capital_tiers"],
        "pool_decisions_live": pool_decisions,
        "live_tickets_100k": [t.to_dict() for t in live_tickets],
        "watchlist_resting_levels": watchlist_levels,
        "champion_100k_summary": existing["champion_100k_summary"],
        "champion_100k_equity_curve": existing["champion_100k_equity_curve"],
        "champion_100k_recent_trades": existing["champion_100k_recent_trades"],
    }
    state_path.write_text(json.dumps(state_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        print(f"[MAVE-Q v8.1] [4/4] Hoàn tất! Niêm phong SHA-256: {seal[:16]}...", file=sys.stderr, flush=True)
    return {
        "status": "OK",
        "as_of_date": latest_date,
        "headlines_fetched": news_digest.get("headlines_count", 0),
        "news_regime_tone": news_digest.get("news_regime_tone"),
        "active_pools": [d["pool"] for d in pool_decisions if d["allocation_weight"] > 0.04],
        "live_tickets_count": len(live_tickets),
        "sha256_seal": seal,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MAVE-Q v8.1 / v9.0 Multi-Market & Live News Autopilot")
    parser.add_argument("--sync-live", action="store_true", help="Refresh Yahoo Finance global bars + FX + VIX")
    parser.add_argument("--recompute-cpcv", action="store_true", help="Re-run full 15-split CPCV(6,2) audit")
    args = parser.parse_args()
    out = run_v81_cycle(sync_live_bars=args.sync_live, recompute_cpcv=args.recompute_cpcv)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
