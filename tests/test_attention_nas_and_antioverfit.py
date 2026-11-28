"""Unit tests for MAVE-Q v6 AntiOverfitGuard (CPCV + PBO) and 8-Unit Attention NAS Space."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vn_rsi.benchmarks.anti_overfit import CombinatorialPurgedCV, compute_pbo_cscv
from vn_rsi.models.attention_nas import (
    UNIT_NAMES,
    HeterogeneousAttentionBackbone,
    HybridCellGenome,
    build_unit,
)
from vn_rsi.models.cloud_presets import HardwareSafetyGuard


def test_all_8_attention_units_strictly_causal_atol_1e9() -> None:
    """Perturbing input strictly after t_cutoff MUST yield identical outputs for t <= t_cutoff (atol=1e-9)."""
    rng = np.random.default_rng(2026)
    b, t_len, d = 6, 40, 24
    t_cut = 22
    x_clean = rng.normal(0.0, 1.0, size=(b, t_len, d)).astype(np.float32)
    x_pert = x_clean.copy()
    x_pert[:, t_cut + 1 :, :] += rng.normal(0.0, 5.0, size=(b, t_len - t_cut - 1, d)).astype(np.float32)

    for idx, uname in enumerate(UNIT_NAMES):
        unit = build_unit(uname, d_model=d, seed=100 + idx, window=10, n_heads=4)
        bank_clean = [x_clean * 0.5, x_clean] if uname == "GDCAUnit" else None
        bank_pert = [x_pert * 0.5, x_pert] if uname == "GDCAUnit" else None
        y_clean = unit.forward(x_clean, layer_bank=bank_clean)
        y_pert = unit.forward(x_pert, layer_bank=bank_pert)
        assert y_clean.shape == (b, t_len, d)
        assert y_clean.dtype == np.float32
        assert np.all(np.isfinite(y_clean))
        max_diff = float(np.max(np.abs(y_clean[:, : t_cut + 1, :] - y_pert[:, : t_cut + 1, :])))
        assert max_diff <= 1e-9, f"Causality leak in {uname}: max_diff={max_diff}"
        assert unit.param_count() > 0


def test_heterogeneous_hybrid_genome_causal_and_fit_predict() -> None:
    """Composite multi-stage hybrid cell genome preserves causality (atol=1e-9) and fits cleanly."""
    genome = HybridCellGenome(
        genome_id="test_hybrid",
        layers=(
            ("CrossVariateStockAttnUnit", "HypersphereQKNormUnit"),
            ("DiffAttnUnit", "MLAUnit"),
            ("GLADeltaUnit", "Mamba2SSDUnit", "KanSplineSwiGLUUnit"),
        ),
        use_gdca_skip=True,
        d_model=24,
        window=8,
        n_heads=4,
    )
    bb = HeterogeneousAttentionBackbone(genome, seed=42, n_features=16, preset="local_safe_20m")
    assert bb.effective_param_count() > 0

    rng = np.random.default_rng(7)
    t_len, s_len, f_dim = 45, 10, 16
    t_cut = 25
    dates = pd.bdate_range("2020-01-02", periods=t_len)
    syms = [f"SYM{i}" for i in range(s_len)]
    tensor_a = rng.normal(0.0, 1.0, size=(t_len, s_len, f_dim)).astype(np.float32)
    tensor_b = tensor_a.copy()
    tensor_b[t_cut + 1 :, :, :] += 10.0

    enc_a = bb.encode_tensor(tensor_a)
    enc_b = bb.encode_tensor(tensor_b)
    assert float(np.max(np.abs(enc_a[: t_cut + 1] - enc_b[: t_cut + 1]))) <= 1e-9

    fwd = pd.DataFrame(rng.normal(0.0, 0.03, size=(t_len, s_len)), index=dates, columns=syms)
    bb.fit_on_dates(tensor_a, dates, syms, dates[:30], fwd)
    sig_a = bb.predict_tensor(tensor_a, dates, syms)
    sig_b = bb.predict_tensor(tensor_b, dates, syms)
    diff_pre = float(np.max(np.abs(sig_a.iloc[: t_cut + 1].to_numpy() - sig_b.iloc[: t_cut + 1].to_numpy())))
    assert diff_pre <= 1e-9


def test_cpcv_15_splits_purge_and_embargo_zero_overlap() -> None:
    """CPCV(N=6, k=2) yields exactly 15 splits with strict purge & embargo boundaries."""
    dates = pd.bdate_range("2019-01-02", periods=240)
    cpcv = CombinatorialPurgedCV(n_splits=6, n_test_splits=2, purge_days=5, embargo_days=5)
    splits = cpcv.split(dates)
    assert len(splits) == 15

    date_to_pos = {d: i for i, d in enumerate(dates)}
    for sp in splits:
        tr_pos = {date_to_pos[d] for d in sp.train_dates}
        te_pos = {date_to_pos[d] for d in sp.test_dates}
        assert len(tr_pos & te_pos) == 0
        # Verify every test date has at least 5-day purge before and 5-day embargo after (unless boundary)
        for seg in sp.test_segments:
            s_p = date_to_pos[seg[0]]
            e_p = date_to_pos[seg[-1]]
            for p in range(max(0, s_p - 5), s_p):
                assert p not in tr_pos
            for p in range(e_p + 1, min(len(dates), e_p + 6)):
                assert p not in tr_pos


def test_pbo_cscv_separates_true_signal_from_curve_fit_noise() -> None:
    """PBO -> 0 when IS skill tracks OOS skill; PBO >= 0.5 when IS winner is pure curve-fitting noise."""
    rng = np.random.default_rng(123)
    c_cnt, g_cnt = 15, 20
    # True signal: candidate 0 has persistent positive skill in both IS and OOS
    true_skill = np.linspace(1.5, -0.5, g_cnt)[None, :]
    is_good = true_skill + rng.normal(0.0, 0.12, size=(c_cnt, g_cnt))
    oos_good = true_skill + rng.normal(0.0, 0.15, size=(c_cnt, g_cnt))
    res_good = compute_pbo_cscv(is_good, oos_good)
    assert res_good.pbo < 0.15

    # Pure overfitting: IS has strong noise winner that reverses/randomizes OOS
    is_bad = rng.normal(0.0, 1.0, size=(c_cnt, g_cnt))
    oos_bad = -0.7 * is_bad + rng.normal(0.0, 0.5, size=(c_cnt, g_cnt))
    res_bad = compute_pbo_cscv(is_bad, oos_bad)
    assert res_bad.pbo >= 0.50


def test_hardware_safety_guard_blocks_oversized_local_allocation() -> None:
    guard = HardwareSafetyGuard()
    res = guard.resolve_safe_preset("sub1b_flagship_900m")
    if guard.is_low_ram_local():
        assert res.resolved_preset == "local_safe_20m"
        assert res.was_clamped is True
        assert res.allow_physical_instantiation is False
        assert res.max_local_ram_mb <= 1200.0


def test_anti_overfit_guard_noise_and_friction_gates() -> None:
    """Verify AntiOverfitGuard runs 15 CPCV splits, noise jitter, and 1.5x/2.0x friction shocks without mutating rules."""
    from vn_rsi.benchmarks.anti_overfit import AntiOverfitGuard
    from vn_rsi.data.market_rules import load_market_rules
    from vn_rsi.data.providers import SyntheticVNMarketProvider
    from vn_rsi.dsl.ast_spec import compute_feature_panel

    rules = load_market_rules("configs/market_rules.yaml")
    orig_comm = rules.transaction_costs.broker_commission_bps
    bundle = SyntheticVNMarketProvider().fetch_bundle("vn30", "2019-01-02", "2020-06-30", rules, seed=42)
    panel = compute_feature_panel(bundle.bars, bundle.fundamentals_pit)
    close = panel["close"]
    dates = pd.DatetimeIndex(close.index)
    safe_dates = dates[:-5]
    fwd = (close.shift(-5) / close - 1.0).reindex(index=safe_dates)

    guard = AntiOverfitGuard(rules, bundle.bars, safe_dates, fwd, purge_days=5, embargo_days=5)
    assert len(guard.splits) == 15

    # Genuine causal alpha signal (momentum + PIT quality)
    mom = close.pct_change(15, fill_method=None).fillna(0.0)
    pit = panel["pit_value_quality"].reindex_like(close).fillna(0.0)
    good_sig = (mom + 0.5 * pit).reindex(index=dates)

    def _pred_split(tr: pd.DatetimeIndex, te: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
        return good_sig.reindex(index=tr), good_sig.reindex(index=te)

    def _noise_pred(sigma: float, seed: int) -> pd.DataFrame:
        if sigma <= 0.0:
            return good_sig.reindex(index=safe_dates)
        rng = np.random.default_rng(seed)
        arr = good_sig.reindex(index=safe_dates).to_numpy() + rng.normal(0.0, sigma * 0.1, size=(len(safe_dates), len(close.columns)))
        return pd.DataFrame(arr, index=safe_dates, columns=close.columns)

    m = guard.evaluate_candidate("good_alpha", eff_params=5000, predict_for_split_fn=_pred_split, noise_predict_fn=_noise_pred, full_signal_wide=good_sig)
    assert len(m.cpcv_oos_sharpes) == 15
    assert m.mdl_penalty > 0.0
    assert rules.transaction_costs.broker_commission_bps == orig_comm

    # Verify fast pre-pivoted simulator matches VNPortfolioSimulator to atol=1e-10
    sim_ref = guard.base_sim.simulate(good_sig.reindex(index=guard._all_dates), bundle.bars)
    sig_mat = good_sig.reindex(index=guard._all_dates, columns=guard._all_syms).to_numpy(dtype=float)
    row_idx = np.arange(len(guard._all_dates), dtype=int)
    n_r, g_r, t_r = guard._simulate_idx_slice(sig_mat, row_idx, guard.base_rules)
    assert float(np.max(np.abs(n_r - sim_ref.daily_net_returns.to_numpy(dtype=float)))) <= 1e-10
    assert float(np.max(np.abs(g_r - sim_ref.daily_gross_returns.to_numpy(dtype=float)))) <= 1e-10
    assert float(np.max(np.abs(t_r - sim_ref.daily_turnover.to_numpy(dtype=float)))) <= 1e-10


def test_maveq_v6_engine_causal_shift_invariance() -> None:
    """MAVEQv6Engine.build_full_causal_signal must be strictly invariant (atol=1e-9) to future perturbations."""
    from vn_rsi.data.market_rules import load_market_rules
    from vn_rsi.data.providers import SyntheticVNMarketProvider
    from vn_rsi.dsl.ast_spec import compute_feature_panel
    from vn_rsi.eval import SealedEvaluator
    from vn_rsi.models.maveq_v6_atmos import MAVEQv6Engine
    from vn_rsi.utils import load_yaml

    rules = load_market_rules("configs/market_rules.yaml")
    sandbox_cfg = load_yaml("configs/sandbox.yaml")
    sandbox_cfg["ledger_path"] = "logs/dev/test_v6_causal_unused.jsonl"
    v6_cfg = load_yaml("configs/maveq_v6.yaml")
    bundle = SyntheticVNMarketProvider().fetch_bundle("vn30", "2019-01-02", "2025-12-31", rules, seed=42)

    from pathlib import Path

    from vn_rsi.data.snapshots import MarketSnapshot

    snap = MarketSnapshot("test_snap", Path("."), bundle.bars, bundle.fundamentals_pit, bundle.index_membership, bundle.benchmark, {})
    ev = SealedEvaluator(snap, rules, sandbox_cfg)
    eng = MAVEQv6Engine(ev, v6_cfg, preset="auto")
    basis = eng._select_diverse_basis(max_basis=3) or []
    w_list = [float(x) for x in eng._solve_prior_weights(basis)] if basis else []
    cp = eng._controller_grid()[0]

    panel_a = compute_feature_panel(bundle.bars, bundle.fundamentals_pit)
    bars_b = bundle.bars.copy()
    cut_date = pd.Timestamp("2024-06-03")
    mask_fut = bars_b["date"] > cut_date
    bars_b.loc[mask_fut, "close"] = bars_b.loc[mask_fut, "close"] * 1.35
    bars_b.loc[mask_fut, "high"] = bars_b.loc[mask_fut, "high"] * 1.35
    bars_b.loc[mask_fut, "low"] = bars_b.loc[mask_fut, "low"] * 1.35
    panel_b = compute_feature_panel(bars_b, bundle.fundamentals_pit)

    out_a = eng.build_full_causal_signal(basis, w_list, cp, panel_a)
    out_b = eng.build_full_causal_signal(basis, w_list, cp, panel_b)
    sa = out_a.sealed_signal_wide.loc[:cut_date].fillna(0.0).to_numpy()
    sb = out_b.sealed_signal_wide.loc[:cut_date].fillna(0.0).to_numpy()
    assert float(np.max(np.abs(sa - sb))) <= 1e-9


