"""Unit tests for MAVE-Q v7 CircadianOrchestrator (Daily Cycle, Weekend PBO Gate, SHA-256 Chain)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from vn_rsi.benchmarks.anti_overfit import AntiOverfitMetrics
from vn_rsi.data.market_rules import load_market_rules
from vn_rsi.data.providers import SyntheticVNMarketProvider
from vn_rsi.data.snapshots import MarketSnapshot
from vn_rsi.models.attention_nas import HybridCellGenome
from vn_rsi.models.maveq_v7_engine import V7NASReport
from vn_rsi.v7_production.circadian_daemon import CircadianOrchestrator, verify_v7_signal_ledger


def _mock_nas_report(genome_id: str, pbo: float, glob_pbo: float, obj: float, passed: bool) -> V7NASReport:
    g = HybridCellGenome(
        genome_id=genome_id,
        layers=(("DiffAttnUnit", "MLAUnit"),),
        use_gdca_skip=True,
        d_model=24,
        window=12,
        ridge_l2_frac=0.40,
        deep_blend=0.72,
    )
    m = AntiOverfitMetrics(
        candidate_id=genome_id,
        eff_params=4200,
        cpcv_is_sharpes=[1.6] * 15,
        cpcv_oos_sharpes=[1.5] * 15,
        cpcv_oos_ics=[0.12] * 15,
        mean_cpcv_is_sharpe=1.6,
        median_cpcv_oos_sharpe=1.5,
        mean_cpcv_oos_sharpe=1.5,
        mean_cpcv_oos_ic=0.12,
        haircut_ratio=0.06,
        noise_base_ic=0.12,
        noise_perturbed_ic=0.118,
        noise_ic_drop_ratio=0.015,
        base_search_sharpe=1.55,
        shock_1p5x_sharpe=1.35,
        shock_2p0x_sharpe=1.18,
        friction_drop_1p5x=0.13,
        friction_drop_2p0x=0.24,
        mdl_penalty=0.14,
        pbo_assigned=pbo,
        nas_objective=obj,
        passed_all_gates=passed,
        failed_gates=[] if passed else ["PBO_OVERFITTING_GATE"],
    )
    return V7NASReport(
        n_topologies_evaluated=18,
        n_accepted=1 if passed else 0,
        n_rejected=17 if passed else 18,
        global_pbo=glob_pbo,
        is_oos_rank_corr=0.65 if passed else 0.05,
        champion_genome=g,
        champion_metrics=m,
        records=[],
    )


def test_circadian_daily_cycle_and_weekend_anti_overfit_gate(tmp_path: Path) -> None:
    rules = load_market_rules("configs/market_rules.yaml")
    bundle = SyntheticVNMarketProvider().fetch_bundle("vn30", "2019-01-02", "2020-08-31", rules, seed=42)
    snap = MarketSnapshot("test_v7", tmp_path, bundle.bars, bundle.fundamentals_pit, bundle.index_membership, bundle.benchmark, {})

    state_dir = tmp_path / "v7_state"
    ledger_path = tmp_path / "v7_ledger.jsonl"
    orch = CircadianOrchestrator(rules, state_dir=state_dir, ledger_path=ledger_path)

    # 1. Run two daily trading-day cycles -> verify SHA-256 chain & state persistence
    res1 = orch.run_trading_day_cycle(snap, as_of_date=date(2020, 8, 27))
    res2 = orch.run_trading_day_cycle(snap, as_of_date=date(2020, 8, 28))
    assert res1["mode"] == "MODE_TRADING_DAY"
    assert res2["as_of_date"] == "2020-08-28"
    ok_chain, cnt = verify_v7_signal_ledger(ledger_path)
    assert ok_chain is True and cnt == 2

    # 2. Weekend Gate MUST REJECT overfitted candidate (PBO=0.42 >= 0.15)
    orig_id = orch.active_genome.genome_id
    bad_rep = _mock_nas_report("bad_overfit_cell", pbo=0.42, glob_pbo=0.45, obj=2.50, passed=False)
    wk_bad = orch.run_weekend_self_improvement_cycle(snap, as_of_date=date(2020, 8, 28), override_nas_report=bad_rep)
    assert wk_bad["promoted"] is False
    assert wk_bad["gate_status"] == "REJECTED_ANTI_OVERFIT"
    assert orch.active_genome.genome_id == orig_id

    # 3. Weekend Gate MUST PROMOTE valid low-PBO superior candidate (PBO=0.06 < 0.15)
    good_rep = _mock_nas_report("good_v7_champion", pbo=0.06, glob_pbo=0.07, obj=1.45, passed=True)
    wk_good = orch.run_weekend_self_improvement_cycle(snap, as_of_date=date(2020, 8, 28), override_nas_report=good_rep)
    assert wk_good["promoted"] is True
    assert wk_good["gate_status"] == "PROMOTED_NEW_CHAMPION"
    assert orch.active_genome.genome_id == "good_v7_champion"

    # 4. Reload from disk preserves promoted genome & brokers
    orch2 = CircadianOrchestrator(rules, state_dir=state_dir, ledger_path=ledger_path)
    assert orch2.active_genome.genome_id == "good_v7_champion"
    assert len(orch2.brokers) == 10
