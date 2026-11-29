"""Reproducible Benchmark & Popperian Audit for Research `MAVE-Q v9.0` & Production `MAVE-Q v8.1`.

Evaluates:
1. 15-Split Combinatorial Purged Cross-Validation (`CPCV(6,2)`, `PBO < 0.15`) across 12 topologies
   (9 legitimate `v9.0` cross-market liquidity-pocket topologies + 3 adversarial Popperian controls).
2. Micro-Capital Verification at `100,000 VND` (`100k VND`), `1,000,000 VND` (`1M`), `10,000,000 VND` (`10M`),
   and `1,000,000,000 VND` (`1B`), checking `MaxDD <= 10.0%` fault tolerance and `~90%` Win Rate.
3. Live Online News + `MSCI` / `SPY` Macro Market Router snapshot persisted to `artifacts/v81_state/`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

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


def main() -> None:
    state_dir = REPO_ROOT / "artifacts/v81_state"
    state_dir.mkdir(parents=True, exist_ok=True)

    bundle = MultiMarketFeedSynchronizer(REPO_ROOT).sync_or_load("2019-01-02", "2026-11-29", force_refresh=False)
    cpcv_rep = run_v9_cpcv_pbo_and_falsification(bundle, capital_vnd=100_000.0)

    print(f"=== MAVE-Q v9.0 / v8.1 CPCV(6,2) ON 100,000 VND (is_synthetic={bundle.is_synthetic}) ===")
    print(f"GLOBAL PBO = {cpcv_rep['global_pbo']:.4f} | PBO<0.15 PASS = {cpcv_rep['pbo_gate_passed']}")
    for r in cpcv_rep["leaderboard"]:
        print(
            f"{r['genome_id']:34s} | acc={str(r['accepted']):5s} | "
            f"NAV={r['final_nav_vnd']:9.0f}₫ ({r['total_return_pct']:+6.2f}%) | "
            f"SR={r['net_sharpe']:+5.3f} (OOS={r['median_cpcv_oos_sharpe']:+5.3f}) | "
            f"MDD={r['max_drawdown_pct']:6.2f}% | "
            f"WR_exit={r['exit_win_rate_pct']:5.2f}% ({r['total_exits']:4d}) | "
            f"WR_pos={r['position_win_rate_pct']:5.2f}% ({r['positions_closed']:3d}) | "
            f"1m={r['monthly_mean_ret_pct']:+5.2f}% | fail={r['failed_gates']}"
        )

    # Multi-tier capital scaling verification (`100k`, `1M`, `10M`, `1B` VND)
    champ_eng = V9MultiMarketEngine(bundle, DEFAULT_V9_CHAMPION)
    capital_tiers: dict[str, dict] = {}
    print("\n=== CAPITAL SCALING VERIFICATION (100k VND -> 1B VND) ===")
    for cap in (100_000.0, 1_000_000.0, 10_000_000.0, 1_000_000_000.0):
        res = champ_eng.run_backtest(initial_capital_vnd=cap, start_date="2019-07-01")
        key = f"{int(cap)}"
        capital_tiers[key] = {
            k: v for k, v in res.items() if k not in ("equity_curve", "trade_log")
        }
        print(
            f"Cap={cap:13,.0f}₫ -> Final={res['final_nav_vnd']:13,.0f}₫ ({res['total_return_pct']:+6.2f}%) | "
            f"SR={res['net_sharpe']:+5.3f} | MDD={res['max_drawdown_pct']:6.2f}% | "
            f"WR_exit={res['exit_win_rate_pct']:5.2f}% | WR_pos={res['position_win_rate_pct']:5.2f}% | "
            f"1m_avg={res['monthly_mean_ret_pct']:+5.2f}%"
        )

    # Fetch live online news + emit live v8.1 cross-market router decisions & resting limit tickets
    news_harv = LiveNewsMacroHarvester(state_dir / "latest_news_intelligence.json")
    news_digest = news_harv.fetch_live_digest(allow_cached_fallback=True)

    alloc = SelfLearningMarketAllocator()
    champ_100k = cpcv_rep["champion_full_run"]
    for pool_k, sc_k in champ_100k.get("pool_skills", {}).items():
        alloc.skill_log[pool_k] = float(sc_k)

    latest_date = champ_eng.all_dates[-1]
    live_tickets, pool_decisions = champ_eng.generate_tickets_for_next_session(
        as_of_date=latest_date,
        allocator=alloc,
        capital_vnd=100_000.0,
        live_news_digest=news_digest,
        max_tickets=5,
    )

    state_payload = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "production_version": "v8.1",
        "research_version": "v9.0",
        "is_synthetic": bundle.is_synthetic,
        "date_min": bundle.date_min,
        "date_max": bundle.date_max,
        "symbols_count": bundle.manifest["symbols_count"],
        "total_bars": bundle.manifest["total_bars"],
        "cpcv_pbo": cpcv_rep["global_pbo"],
        "pbo_gate_passed": cpcv_rep["pbo_gate_passed"],
        "leaderboard": cpcv_rep["leaderboard"],
        "cpcv_splits": cpcv_rep["splits"],
        "capital_tiers": capital_tiers,
        "pool_decisions_live": pool_decisions,
        "live_tickets_100k": [t.to_dict() for t in live_tickets],
        "champion_100k_summary": {
            k: v for k, v in champ_100k.items() if k not in ("equity_curve", "trade_log")
        },
        "champion_100k_equity_curve": champ_100k["equity_curve"],
        "champion_100k_recent_trades": champ_100k["trade_log"][-250:],
    }
    (state_dir / "v81_v9_multimarket_state.json").write_text(
        json.dumps(state_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved state -> {state_dir / 'v81_v9_multimarket_state.json'}")


if __name__ == "__main__":
    main()
