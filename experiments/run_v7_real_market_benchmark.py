"""Task 08 CLI: Real Vietnam Market Benchmark (`2019-2026`, `is_synthetic=false`), 4 Crisis Regimes,
Weekend Self-Improvement Ablation (`Circadian` vs `Frozen`), 10-Bot Arena, & `CPCV PBO < 0.15`.

Saves structured benchmark report to `logs/v7_real_market_benchmark.json`, appends RunLogger record
`phase17_v7_real_market_benchmark` to `logs/experiment_registry.jsonl`, and updates `site/data/`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.data import SnapshotManager, load_market_rules
from vn_rsi.models.maveq_v7_engine import V7ATMOSNASSelector
from vn_rsi.sandbox.seal import EvaluatorSeal
from vn_rsi.utils import (
    RunLogger,
    compute_config_hash,
    get_git_commit_hash,
    load_yaml,
    set_global_seed,
)
from vn_rsi.v7_production.circadian_daemon import CircadianOrchestrator

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "phase17_v7_real_market_benchmark"

REGIMES: list[tuple[str, str, str, str]] = [
    ("COVID_2020", "COVID-19 Crash & Rebound (2020)", "2020-01-02", "2020-08-31"),
    ("Bull_2021", "VN Retail Liquidity Bull (2021)", "2021-01-04", "2021-12-31"),
    ("BondFreeze_2022", "Real-Estate & Bond Liquidity Freeze (2022)", "2022-01-04", "2022-12-30"),
    ("Recovery_2023_2026", "Recovery & Live Era (2023-2026)", "2023-01-03", "2026-12-31"),
    ("Full_2019_2026", "Full Out-of-Warmup Real Track (2019-2026)", "2019-06-01", "2026-12-31"),
]


def _slice_equity_metrics(curve: list[dict[str, Any]], bot_name: str, start_s: str, end_s: str) -> dict[str, Any]:
    pts = [p for p in curve if start_s <= str(p["date"]) <= end_s]
    if len(pts) < 5:
        return {
            "bot_name": bot_name,
            "nav_vnd": 1_000_000_000.0,
            "total_return_pct": 0.0,
            "ann_net_return": 0.0,
            "net_sharpe": 0.0,
            "max_drawdown": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar_ratio": 0.0,
        }
    navs = np.asarray([float(p["nav_vnd"]) for p in pts], dtype=float)
    nav_norm = (navs / max(navs[0], 1.0)) * 1_000_000_000.0
    rets = np.diff(nav_norm) / np.maximum(nav_norm[:-1], 1.0)
    mu = float(np.mean(rets))
    sd = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    sharpe = (mu / sd) * math.sqrt(252.0) if sd > 1e-10 else 0.0
    tot_ret = (nav_norm[-1] / nav_norm[0]) - 1.0
    n_years = max(0.08, len(rets) / 252.0)
    ann_ret = (1.0 + tot_ret) ** (1.0 / n_years) - 1.0 if tot_ret > -0.99 else -1.0
    pk = np.maximum.accumulate(nav_norm)
    mdd = float(np.min((nav_norm - pk) / np.maximum(pk, 1.0)))
    calmar = ann_ret / abs(mdd) if abs(mdd) > 1e-6 else ann_ret * 10.0
    return {
        "bot_name": bot_name,
        "nav_vnd": round(float(nav_norm[-1]), 0),
        "total_return_pct": round(tot_ret * 100.0, 2),
        "ann_net_return": round(ann_ret, 4),
        "net_sharpe": round(sharpe, 3),
        "max_drawdown": round(mdd, 4),
        "max_drawdown_pct": round(mdd * 100.0, 2),
        "calmar_ratio": round(calmar, 3),
    }


def _equal_weight_buy_hold_curve(bars_df: pd.DataFrame, dates: list[str]) -> list[dict[str, Any]]:
    piv = bars_df.pivot(index="date", columns="symbol", values="close").sort_index().ffill()
    ret_ew = piv.pct_change().fillna(0.0).mean(axis=1)
    ret_map = {str(pd.Timestamp(dt).date()): float(val) for dt, val in ret_ew.items()}
    nav = 1_000_000_000.0
    out: list[dict[str, Any]] = []
    for d in dates:
        nav *= 1.0 + ret_map.get(d, 0.0)
        out.append({"date": d, "nav_vnd": nav})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 08: Real VN 2019-2026 Arena & Weekend Ablation Benchmark")
    parser.add_argument("--snapshot-id", default="vn_real_v7_snapshot")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save-live-state", action="store_true", help="Also persist v7.1 replay into artifacts/v7_state/")
    args = parser.parse_args()

    set_global_seed(args.seed)
    rules = load_market_rules(REPO_ROOT / "configs/market_rules.yaml")
    snap = SnapshotManager(REPO_ROOT / "data/snapshots").load_snapshot(args.snapshot_id)
    assert snap.is_synthetic is False, "Expected real empirical VN snapshot!"

    protected: list[str | Path] = [
        REPO_ROOT / "src" / "vn_rsi" / "sandbox",
        REPO_ROOT / "src" / "vn_rsi" / "eval",
        REPO_ROOT / "configs" / "sandbox.yaml",
        REPO_ROOT / "configs" / "market_rules.yaml",
    ]
    seal_hash = EvaluatorSeal(protected).verify_intact()

    # 1. Run full real VN Attention-NAS CPCV PBO < 0.15 verification
    nas_sel = V7ATMOSNASSelector(rules, snap.bars, snap.fundamentals_pit, seed=args.seed)
    nas_rep = nas_sel.run(fast_noise_mode=True)

    # 2. Run Circadian (Weekend Self-Improving) vs Frozen Ablation
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_p = Path(tmpdir)
        if args.save_live_state:
            live_state_dir = REPO_ROOT / "artifacts/v7_state"
            live_ledger = REPO_ROOT / "logs/v7_live_signals_ledger.jsonl"
            for f_rm in (
                live_state_dir / "weekly_self_improvement_log.json",
                live_state_dir / "episodic_trap_memory.json",
                live_state_dir / "accounts_state.json",
                live_ledger,
            ):
                if f_rm.exists():
                    f_rm.unlink()
            circ_dir, circ_ledger = live_state_dir, live_ledger
        else:
            circ_dir, circ_ledger = tmp_p / "circ", tmp_p / "circ_ledger.jsonl"

        orch_circ = CircadianOrchestrator(
            market_rules=rules,
            state_dir=circ_dir,
            ledger_path=circ_ledger,
            seed=args.seed,
        )
        orch_circ.run_historical_circadian_replay(
            snap, warmup_days=120, refit_every_days=60, weekend_nas_every_days=550, enable_weekend_learning=True, reset_accounts=True
        )
        if args.save_live_state:
            # Record full 2026-11-27 NAS verification in latest_nas_report & weekend log cleanly
            orch_circ.run_weekend_self_improvement_cycle(snap, override_nas_report=nas_rep)

        orch_froz = CircadianOrchestrator(
            market_rules=rules,
            state_dir=tmp_p / "froz",
            ledger_path=tmp_p / "froz_ledger.jsonl",
            seed=args.seed,
        )
        orch_froz.run_historical_circadian_replay(
            snap, warmup_days=120, refit_every_days=60, enable_weekend_learning=False, reset_accounts=True
        )

        curves: dict[str, list[dict[str, Any]]] = {
            "MAVE-Q_v7_Circadian": list(orch_circ.brokers["MAVE-Q_v7"].equity_curve),
            "MAVE-Q_v7_Frozen": list(orch_froz.brokers["MAVE-Q_v7"].equity_curve),
        }
        for nm, br in orch_circ.brokers.items():
            if nm != "MAVE-Q_v7":
                curves[nm] = list(br.equity_curve)
        dates_all = [str(p["date"]) for p in curves["MAVE-Q_v7_Circadian"]]
        curves["VN30_EW_BuyHold"] = _equal_weight_buy_hold_curve(snap.bars, dates_all)

    regimes_out: dict[str, Any] = {}
    for rkey, rlabel, s_d, e_d in REGIMES:
        rows = [_slice_equity_metrics(c, nm, s_d, e_d) for nm, c in curves.items()]
        rows.sort(key=lambda r: r["net_sharpe"], reverse=True)
        for rk_i, row in enumerate(rows, start=1):
            row["rank"] = rk_i
        by_bot = {r["bot_name"]: r for r in rows}
        regimes_out[rkey] = {
            "label": rlabel,
            "start_date": s_d,
            "end_date": e_d,
            "leaderboard": rows,
            "by_bot": by_bot,
        }

    payload: dict[str, Any] = {
        "run_id": RUN_ID,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "is_synthetic_data": False,
        "provider_name": snap.manifest.get("provider_name", "RealEmpiricalVNFeed"),
        "date_min": str(pd.Timestamp(snap.bars["date"].min()).date()),
        "date_max": str(pd.Timestamp(snap.bars["date"].max()).date()),
        "symbols_count": int(snap.bars["symbol"].nunique()),
        "evaluator_seal_hash": seal_hash,
        "nas_report": {
            "n_topologies_evaluated": nas_rep.n_topologies_evaluated,
            "n_accepted": nas_rep.n_accepted,
            "n_rejected": nas_rep.n_rejected,
            "global_pbo": nas_rep.global_pbo,
            "is_oos_rank_corr": nas_rep.is_oos_rank_corr,
            "champion_genome": nas_rep.champion_genome.to_dict(),
            "champion_pbo": nas_rep.champion_metrics.pbo_assigned,
            "records": nas_rep.records,
        },
        "regimes": regimes_out,
    }

    out_path = REPO_ROOT / "logs/v7_real_market_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    cfg_hash = compute_config_hash(load_yaml(REPO_ROOT / "configs/market_rules.yaml"))[:16]
    logger = RunLogger(
        run_id=RUN_ID,
        logs_dir=REPO_ROOT / "logs",
        git_commit=get_git_commit_hash(REPO_ROOT),
        config_hash=cfg_hash,
        evaluator_seal_hash=seal_hash,
        metadata={"phase": 17, "is_synthetic": False, "global_pbo": nas_rep.global_pbo},
    )
    logger.finalize_summary(payload)

    # Re-export web dashboard JSONs with the new 4-regime benchmark included
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts/export_v7_site_data.py")], cwd=REPO_ROOT, check=True)
    print(json.dumps({"status": "REAL_VN_BENCHMARK_DONE", "global_pbo": nas_rep.global_pbo, "full_top3": regimes_out["Full_2019_2026"]["leaderboard"][:3]}, indent=2))


if __name__ == "__main__":
    main()
