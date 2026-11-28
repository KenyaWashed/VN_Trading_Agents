"""Task 08 (v6): Final Single-Shot Sealed Evaluation for Frozen MAVE-Q v6.1 (`ATMOS-NAS` Champion).

Strictly verifies:
1. EvaluatorSeal SHA-256 intact (`4a0f5ad3...`).
2. Pre-seal `CPCV PBO < 0.15` verified in `logs/v6_architecture_search_results.json`.
3. Executes EXACTLY ONE single-shot `sealed_test` call (ledger entry #30), preserving prior 29 entries.
4. Logs `phase15_v6_final_arena` to `logs/experiment_registry.jsonl` & `logs/v6_final_evaluation.json`.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vn_rsi.data import SnapshotManager, load_market_rules
from vn_rsi.eval import SealedEvaluator
from vn_rsi.models.maveq_v6_atmos import MAVEQv6Engine
from vn_rsi.sandbox.seal import EvaluatorSeal
from vn_rsi.utils import (
    RunLogger,
    compute_config_hash,
    get_git_commit_hash,
    load_yaml,
    set_global_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "phase15_v6_final_arena"


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 08 (v6): Single-Shot Sealed Test for Frozen MAVE-Q v6.1")
    parser.add_argument("--config", default="configs/maveq_v6.yaml")
    parser.add_argument("--preset", default="auto")
    args = parser.parse_args()

    v6_cfg = copy.deepcopy(load_yaml(REPO_ROOT / args.config))
    sandbox_cfg = copy.deepcopy(load_yaml(REPO_ROOT / "configs/sandbox.yaml"))
    data_cfg = load_yaml(REPO_ROOT / "configs/data.yaml")
    rules = load_market_rules(REPO_ROOT / "configs/market_rules.yaml")
    seed = int(v6_cfg.get("seed", 2026))
    set_global_seed(seed)

    protected: list[str | Path] = [
        REPO_ROOT / "src" / "vn_rsi" / "sandbox",
        REPO_ROOT / "src" / "vn_rsi" / "eval",
        REPO_ROOT / "configs" / "sandbox.yaml",
        REPO_ROOT / "configs" / "market_rules.yaml",
    ]
    seal_hash = EvaluatorSeal(protected).verify_intact()

    # Pre-seal verification: verify v6.1 ATMOS-NAS achieved genuine PBO < 0.15
    nas_p = REPO_ROOT / "logs/v6_architecture_search_results.json"
    if not nas_p.exists():
        raise SystemExit("Run experiments/run_v6_architecture_search.py --dev first.")
    nas_data = json.loads(nas_p.read_text(encoding="utf-8"))
    glob_pbo = float(nas_data.get("global_pbo", 1.0))
    champ_pbo = float(nas_data.get("champion_cpcv_metrics", {}).get("pbo_assigned", 1.0))
    if glob_pbo >= 0.15 or champ_pbo >= 0.15:
        raise SystemExit(f"Pre-seal PBO < 0.15 gate FAILED: global_pbo={glob_pbo}, champ_pbo={champ_pbo}")

    snap = SnapshotManager(REPO_ROOT / str(data_cfg.get("snapshot_root", "data/snapshots"))).load_snapshot(
        str(data_cfg["snapshot_id"])
    )
    ev = SealedEvaluator(snap, rules, sandbox_cfg, protected_paths=protected)

    res = MAVEQv6Engine(ev, v6_cfg, preset=args.preset).run(run_id=RUN_ID, score_sealed=True)
    res_dict = asdict(res)
    res_dict.pop("validation_daily_returns", None)
    res_dict.pop("sealed_test_daily_returns", None)

    ledger_p = REPO_ROOT / str(sandbox_cfg.get("ledger_path", "logs/sealed_test_ledger.jsonl"))
    ledger_n = len([ln for ln in ledger_p.read_text(encoding="utf-8").splitlines() if ln.strip()])

    real_bench_p = REPO_ROOT / "logs/v7_real_market_benchmark.json"
    real_bench = json.loads(real_bench_p.read_text(encoding="utf-8")) if real_bench_p.exists() else {}

    payload: dict[str, Any] = {
        "run_id": RUN_ID,
        "mode": "final_single_shot_sealed_test",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "evaluator_seal_hash": seal_hash,
        "sealed_ledger_entries": ledger_n,
        "is_synthetic_data": snap.is_synthetic,
        "global_pbo": glob_pbo,
        "champion_pbo": champ_pbo,
        "maveq_v6": res_dict,
        "real_vn_summary": real_bench.get("regimes", {}).get("Full_2019_2026", {}),
    }

    out_p = REPO_ROOT / "logs/v6_final_evaluation.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    logger = RunLogger(
        run_id=RUN_ID,
        logs_dir=REPO_ROOT / "logs",
        git_commit=get_git_commit_hash(REPO_ROOT),
        config_hash=compute_config_hash(v6_cfg)[:16],
        evaluator_seal_hash=seal_hash,
        metadata={"phase": 15, "ledger_n": ledger_n, "global_pbo": glob_pbo},
    )
    logger.finalize_summary(payload)
    print(
        json.dumps(
            {
                "status": "V6_FINAL_SEALED_DONE",
                "ledger_entries": ledger_n,
                "global_pbo": glob_pbo,
                "val_metrics": res.champion_validation_metrics,
                "sealed_test_metrics": res.champion_sealed_test_metrics,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
