"""Task 03 CLI: Evolutionary & Bayesian Attention-Unit Hyper-Search (`ATMOS-NAS`) inside `search` ONLY.

STRICT `--dev` / SEARCH + VALIDATION + OOD PROTOCOL:
- NEVER touches `sealed_test` or `logs/sealed_test_ledger.jsonl`!
- Evaluates >= 24 Attention-Unit & Hybrid Cell topologies across 15 CPCV splits (`N=6, k=2`, purge=5, embargo=5).
- Enforces 5-Layer `AntiOverfitGuard`: PBO < 0.15 (>= 0.20 rejected!), IS->OOS Haircut <= 35%,
  Gaussian feature noise (`sigma=0.10`) drop <= 20%, `1.5x` & `2.0x` friction shock, and MDL penalty.
- Logs rejected/falsified topologies to `logs/v6_nas_falsified_topologies.jsonl`.
- Freezes winning `MAVE-Q v6 ATMOS-NAS Champion` into `configs/maveq_v6.yaml` and verifies
  8-seed Validation (`11,22,33,44,55,66,77,2026`) + 3 zero-retuning OOD markets (`VN100_10d`,
  `US_LIQUID_T1`, `CSI_EMERGING_T1`).
- Saves full results to `logs/v6_architecture_search_results.json` & logs `phase14_v6_nas_search`.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from vn_rsi.benchmarks.extended_metrics import compute_extended_metrics
from vn_rsi.benchmarks.multi_market import MultiMarketLoader
from vn_rsi.data import SnapshotManager, load_market_rules
from vn_rsi.dsl.ast_spec import compute_feature_panel
from vn_rsi.eval import SealedEvaluator
from vn_rsi.eval.baselines import run_all_baselines
from vn_rsi.models.attention_nas import HybridCellGenome
from vn_rsi.models.maveq_v6_atmos import ATMOSNASOptimizer, MAVEQv6Engine
from vn_rsi.sandbox.seal import EvaluatorSeal
from vn_rsi.utils import (
    RunLogger,
    compute_config_hash,
    get_git_commit_hash,
    load_yaml,
    set_global_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "phase14_v6_nas_search"


def _run_v6_val_seed(args: tuple[int, dict[str, Any], dict[str, Any], str]) -> dict[str, Any]:
    s, cfg, genome_dict, preset = args
    rules = load_market_rules(REPO_ROOT / "configs/market_rules.yaml")
    sandbox_cfg = copy.deepcopy(load_yaml(REPO_ROOT / "configs/sandbox.yaml"))
    sandbox_cfg["ledger_path"] = str(REPO_ROOT / "logs/dev/v6_nas_dev_unused_ledger.jsonl")
    data_cfg = load_yaml(REPO_ROOT / "configs/data.yaml")
    snap = SnapshotManager(REPO_ROOT / str(data_cfg.get("snapshot_root", "data/snapshots"))).load_snapshot(
        str(data_cfg["snapshot_id"])
    )
    c_run = copy.deepcopy(cfg)
    c_run["seed"] = s
    ev = SealedEvaluator(snap, rules, sandbox_cfg)
    res = MAVEQv6Engine(ev, c_run, genome_override=HybridCellGenome.from_dict(genome_dict), preset=preset).run(
        run_id=f"v6_nas_val_s{s}", score_sealed=False
    )
    ext = res.champion_validation_extended
    gc.collect()
    return {
        "seed": s,
        "rank_ic": float(ext["rank_ic"]),
        "icir": float(ext["icir"]),
        "net_sharpe": float(ext["net_sharpe"]),
        "calmar": float(ext["calmar_ratio"]),
        "ann_net_return": float(ext["ann_net_return"]),
        "max_drawdown": float(ext["max_drawdown"]),
        "daily_turnover": float(ext["daily_turnover"]),
        "dsr": float(ext["deflated_sharpe_prob"]),
        "capm_beta": float(ext.get("capm_beta", 0.0)),
    }


def _eval_v6_8seed_validation(cfg: dict[str, Any], genome: HybridCellGenome, seeds: list[int], preset: str) -> dict[str, Any]:
    g_dict = genome.to_dict()
    with ProcessPoolExecutor(max_workers=min(4, len(seeds))) as pool:
        rows = list(pool.map(_run_v6_val_seed, [(s, cfg, g_dict, preset) for s in seeds]))

    summary: dict[str, Any] = {"n_seeds": len(rows), "per_seed": rows}
    for k in ("rank_ic", "icir", "net_sharpe", "calmar", "ann_net_return", "max_drawdown", "daily_turnover", "dsr"):
        arr = np.asarray([r[k] for r in rows], dtype=float)
        summary[f"{k}_mean"] = round(float(arr.mean()), 4)
        summary[f"{k}_std"] = round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4)
    return summary


def _eval_v6_ood(cfg: dict[str, Any], genome: HybridCellGenome, preset: str, seed: int = 2026) -> dict[str, Any]:
    loader = MultiMarketLoader(REPO_ROOT / "data/snapshots")
    ood_specs = [
        ("VN100_10d", "VN_HOSE_T25", "vn100", 10),
        ("US_LIQUID_T1", "US_LIQUID_T1", "us30", 5),
        ("CSI_EMERGING_T1", "CSI_EMERGING_T1", "csi30", 5),
    ]
    v5_ood_ref: dict[str, Any] = {}
    v5_ood_path = REPO_ROOT / "logs/v5_ablation_and_ood.json"
    if v5_ood_path.exists():
        v5_ood_ref = json.loads(v5_ood_path.read_text(encoding="utf-8")).get("ood_3_markets", {})
    out: dict[str, Any] = {}

    for label, prof, tier, h_days in ood_specs:
        env = loader.load_or_build(
            profile=prof,
            start_date="2019-01-02",
            end_date="2025-12-31",
            mode="offline_fixture",
            universe_tier=tier,
            seed=20261123 if prof == "VN_HOSE_T25" else 20261199,
        )
        sandbox_cfg = copy.deepcopy(load_yaml(REPO_ROOT / "configs/sandbox.yaml"))
        sandbox_cfg["ledger_path"] = str(REPO_ROOT / f"logs/dev/v6_ood_{label.lower()}_unused.jsonl")
        sandbox_cfg["prediction_horizon_days"] = h_days
        if prof != "VN_HOSE_T25":
            sandbox_cfg["rebalance_every_days"] = 3

        def _ev(e: Any = env, sc: dict[str, Any] = sandbox_cfg) -> SealedEvaluator:
            return SealedEvaluator(e.snapshot, e.market_rules, sc)

        c6 = copy.deepcopy(cfg)
        c6["seed"] = seed
        res6 = MAVEQv6Engine(_ev(), c6, genome_override=genome, preset=preset).run(run_id=f"v6_ood_{label}", score_sealed=False)
        e6 = res6.champion_validation_extended

        ev_b = _ev()
        bm_val_df = ev_b.zone_guard._slice_zone(env.snapshot.benchmark, "validation").sort_values("date")
        bm_val = pd.Series(bm_val_df["return_1d"].to_numpy(dtype=float), index=bm_val_df["date"])
        bars_val = ev_b.zone_guard._slice_zone(env.snapshot.bars, "validation")
        b_outs = run_all_baselines(ev_b, zone="validation", run_id=f"v6_ood_{label}_bm", score_sealed_test=False)
        bh_ext = (
            compute_extended_metrics(b_outs["vnindex_buy_hold"], bm_val, bars_slice=bars_val, n_trials=1, n_boot=120).to_dict()
            if "vnindex_buy_hold" in b_outs
            else {}
        )

        ref_models = v5_ood_ref.get(label, {}).get("models", {})
        e5 = ref_models.get("MAVE-Q_v5", {})
        e4 = ref_models.get("MAVE-Q_v4", {})
        out[label] = {
            "MAVE-Q_v6": {
                "rank_ic": e6["rank_ic"],
                "net_sharpe": e6["net_sharpe"],
                "calmar": e6["calmar_ratio"],
                "ann_net_return": e6["ann_net_return"],
                "max_drawdown": e6["max_drawdown"],
                "dsr": e6["deflated_sharpe_prob"],
            },
            "MAVE-Q_v5": {
                "rank_ic": e5.get("rank_ic", 0.0),
                "net_sharpe": e5.get("net_sharpe", 0.0),
                "calmar": e5.get("calmar", 0.0),
                "max_drawdown": e5.get("max_drawdown", 0.0),
            },
            "MAVE-Q_v4": {
                "rank_ic": e4.get("rank_ic", 0.0),
                "net_sharpe": e4.get("net_sharpe", 0.0),
                "calmar": e4.get("calmar", 0.0),
                "max_drawdown": e4.get("max_drawdown", 0.0),
            },
            "Buy_Hold": {
                "net_sharpe": bh_ext.get("net_sharpe", 0.0),
                "max_drawdown": bh_ext.get("max_drawdown", 0.0),
            },
        }
        gc.collect()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 03: ATMOS-NAS CPCV/PBO Hyper-Search (--dev ONLY)")
    parser.add_argument("--config", default="configs/maveq_v6.yaml")
    parser.add_argument("--min-topologies", type=int, default=26)
    parser.add_argument("--seeds", default="11,22,33,44,55,66,77,2026")
    parser.add_argument("--preset", default="auto")
    parser.add_argument("--dev", action="store_true", help="Dev/Search+Val+OOD only (never accesses sealed_test)")
    args = parser.parse_args()

    t0 = time.time()
    v6_cfg = load_yaml(REPO_ROOT / args.config)
    sandbox_cfg = copy.deepcopy(load_yaml(REPO_ROOT / "configs/sandbox.yaml"))
    sandbox_cfg["ledger_path"] = str(REPO_ROOT / "logs/dev/v6_nas_dev_unused_ledger.jsonl")
    data_cfg = load_yaml(REPO_ROOT / "configs/data.yaml")
    rules = load_market_rules(REPO_ROOT / "configs/market_rules.yaml")
    seed = int(v6_cfg.get("seed", 2026))
    set_global_seed(seed)

    protected = [
        REPO_ROOT / "src" / "vn_rsi" / "sandbox",
        REPO_ROOT / "src" / "vn_rsi" / "eval",
        REPO_ROOT / "configs" / "sandbox.yaml",
        REPO_ROOT / "configs" / "market_rules.yaml",
    ]
    seal_hash = EvaluatorSeal(protected).verify_intact()

    snap = SnapshotManager(REPO_ROOT / str(data_cfg.get("snapshot_root", "data/snapshots"))).load_snapshot(
        str(data_cfg["snapshot_id"])
    )
    ev = SealedEvaluator(snap, rules, sandbox_cfg, protected_paths=protected)

    search_bars = ev.zone_guard.get_agent_visible_bars(snap.bars, "search")
    search_end = pd.Timestamp(sandbox_cfg["zones"]["search"]["end"])
    pit_search = snap.fundamentals_pit[snap.fundamentals_pit["announcement_date"] <= search_end].copy()
    search_panel = compute_feature_panel(search_bars, pit_search)
    s_close = search_panel["close"]
    search_dates = pd.DatetimeIndex(s_close.index)
    safe_dates = search_dates[: max(1, len(search_dates) - ev.horizon_days)]
    search_fwd = (s_close.shift(-ev.horizon_days) / s_close - 1.0).reindex(index=safe_dates)

    print(f"=== [Task 03 --dev] ATMOS-NAS CPCV(N=6, k=2 -> 15 splits) Hyper-Search (>={args.min_topologies} topologies) ===", flush=True)
    opt = ATMOSNASOptimizer(
        market_rules=rules,
        search_panel=search_panel,
        search_bars=search_bars,
        safe_dates=safe_dates,
        search_fwd=search_fwd,
        cfg=v6_cfg,
        top_k=ev.top_k,
        rebalance_every_days=ev.rebalance_every_days,
        capital_vnd=ev.capital_vnd,
        seed=seed,
    )
    nas_res = opt.run_search(min_topologies=args.min_topologies, progress_cb=lambda msg: print(msg, flush=True))

    print(
        f"\n[ATMOS-NAS Summary] Evaluated={nas_res.n_topologies_evaluated} | Accepted={nas_res.n_accepted} | "
        f"Rejected={nas_res.n_rejected} | Global PBO={nas_res.global_pbo:.4f} | Champion={nas_res.champion_genome.genome_id} "
        f"(PBO={nas_res.champion_metrics.pbo_assigned:.4f}, CPCV_OOS_SR={nas_res.champion_metrics.median_cpcv_oos_sharpe:.3f}, "
        f"IC={nas_res.champion_metrics.mean_cpcv_oos_ic:.4f}, J_NAS={nas_res.champion_metrics.nas_objective:.3f})",
        flush=True,
    )

    # Freeze winning champion genome into configs/maveq_v6.yaml
    v6_cfg["champion_genome"] = nas_res.champion_genome.to_dict()
    (REPO_ROOT / args.config).write_text(yaml.safe_dump(v6_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    val_8seed = _eval_v6_8seed_validation(v6_cfg, nas_res.champion_genome, seeds=seeds, preset=args.preset)
    print(
        f"[8-Seed Validation] Val IC={val_8seed['rank_ic_mean']:.4f}±{val_8seed['rank_ic_std']:.4f} | "
        f"Val Sharpe={val_8seed['net_sharpe_mean']:.3f}±{val_8seed['net_sharpe_std']:.3f} | "
        f"Calmar={val_8seed['calmar_mean']:.2f} | MaxDD={val_8seed['max_drawdown_mean']*100:.1f}%",
        flush=True,
    )

    ood_res = _eval_v6_ood(v6_cfg, nas_res.champion_genome, preset=args.preset, seed=seed)
    for lbl, od in ood_res.items():
        m6 = od["MAVE-Q_v6"]
        m5 = od["MAVE-Q_v5"]
        print(
            f"[OOD {lbl:15s}] v6 SR={m6['net_sharpe']:+.3f} (IC={m6['rank_ic']:.4f}, Cal={m6['calmar']:+.2f}, MDD={m6['max_drawdown']*100:.1f}%) "
            f"vs v5 SR={m5['net_sharpe']:+.3f}",
            flush=True,
        )

    payload: dict[str, Any] = {
        "run_id": RUN_ID,
        "mode": "dev_search_cpcv_val_ood_only_zero_sealed_access",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "evaluator_seal_hash": seal_hash,
        "is_synthetic_data": snap.is_synthetic,
        "n_topologies_evaluated": nas_res.n_topologies_evaluated,
        "n_accepted": nas_res.n_accepted,
        "n_rejected": nas_res.n_rejected,
        "global_pbo": nas_res.global_pbo,
        "global_pbo_median_logit": nas_res.global_pbo_median_logit,
        "global_is_oos_rank_corr": nas_res.global_is_oos_rank_corr,
        "champion_genome": nas_res.champion_genome.to_dict(),
        "champion_cpcv_metrics": asdict(nas_res.champion_metrics),
        "leaderboard": [asdict(r) for r in nas_res.leaderboard],
        "validation_8seed": val_8seed,
        "ood_3markets": ood_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = REPO_ROOT / "logs/v6_architecture_search_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    logger = RunLogger(
        run_id=RUN_ID,
        logs_dir=REPO_ROOT / "logs",
        git_commit=get_git_commit_hash(REPO_ROOT),
        config_hash=compute_config_hash(v6_cfg)[:16],
        evaluator_seal_hash=seal_hash,
        metadata={"phase": 14, "n_topologies": nas_res.n_topologies_evaluated, "global_pbo": nas_res.global_pbo},
    )
    logger.finalize_summary(payload)
    print(f"Saved {out_path} in {payload['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
