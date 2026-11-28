"""Unit tests for MAVE-Q v7 Engine (`ATMOS-NAS` CPCV PBO < 0.15 + Conformal Quantile Head)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from vn_rsi.data.market_rules import load_market_rules
from vn_rsi.data.providers import SyntheticVNMarketProvider
from vn_rsi.dsl.ast_spec import compute_feature_panel
from vn_rsi.models.maveq_v7_engine import (
    ConformalQuantileForecastHead,
    MAVEQv7Engine,
    V7ATMOSNASSelector,
)


def test_v7_engine_causality_atol_1e9_and_conformal_brackets() -> None:
    """MAVEQv7Engine predictions and bracket levels at t <= t_cut MUST be invariant to future changes."""
    rules = load_market_rules("configs/market_rules.yaml")
    bundle = SyntheticVNMarketProvider().fetch_bundle("vn30", "2019-01-02", "2021-06-30", rules, seed=42)
    panel_a = compute_feature_panel(bundle.bars, bundle.fundamentals_pit)
    close = panel_a["close"]
    dates = pd.DatetimeIndex(close.index)
    train_dates = dates[:260]
    fwd = close.shift(-5) / close - 1.0

    eng = MAVEQv7Engine(seed=2026)
    eng.fit(panel_a, train_dates, fwd)

    cut_dt = dates[380]
    bars_b = bundle.bars.copy()
    mask_fut = bars_b["date"] > cut_dt
    bars_b.loc[mask_fut, "close"] = bars_b.loc[mask_fut, "close"] * 1.40
    bars_b.loc[mask_fut, "high"] = bars_b.loc[mask_fut, "high"] * 1.40
    bars_b.loc[mask_fut, "low"] = bars_b.loc[mask_fut, "low"] * 1.40
    panel_b = compute_feature_panel(bars_b, bundle.fundamentals_pit)

    sig_a, reg_a, atr_a = eng.predict_signals_and_brackets(panel_a)
    sig_b, reg_b, atr_b = eng.predict_signals_and_brackets(panel_b)

    diff_sig = float(np.max(np.abs(sig_a.loc[:cut_dt].fillna(0.0).to_numpy() - sig_b.loc[:cut_dt].fillna(0.0).to_numpy())))
    diff_atr = float(np.max(np.abs(atr_a.loc[:cut_dt].to_numpy() - atr_b.loc[:cut_dt].to_numpy())))
    assert diff_sig <= 1e-9
    assert diff_atr <= 1e-9
    assert list(reg_a.loc[:cut_dt]) == list(reg_b.loc[:cut_dt])

    # Conformal Quantile ordering: SL < EntryLow <= EntryHigh < TP1 < TP2 and R:R >= 1.55
    head = eng.quantile_head
    assert isinstance(head, ConformalQuantileForecastHead)
    br = head.build_bracket("FPT", close_px=100_000.0, atr_pct=0.025, alpha_z=1.4, floor_px=93_000.0, ceiling_px=107_000.0)
    assert br.stop_loss_price < br.entry_low <= br.entry_high < br.tp1_price < br.tp2_price
    assert br.risk_reward_ratio >= 1.55


def test_v7_atmos_nas_achieves_genuine_pbo_below_0_15() -> None:
    """V7ATMOSNASSelector evaluates 18 topologies across 15 CPCV splits and selects Champion with PBO < 0.15."""
    rules = load_market_rules("configs/market_rules.yaml")
    bundle = SyntheticVNMarketProvider().fetch_bundle("vn30", "2019-01-02", "2022-12-30", rules, seed=20261123)
    sel = V7ATMOSNASSelector(rules, bundle.bars, bundle.fundamentals_pit, seed=2026)
    report = sel.run(fast_noise_mode=True)

    assert report.n_topologies_evaluated == 18
    assert report.n_accepted >= 1
    assert report.n_rejected >= 1
    assert report.global_pbo < 0.15, f"Expected global_pbo < 0.15, got {report.global_pbo}"
    assert report.champion_metrics.pbo_assigned < 0.15
    assert report.champion_metrics.passed_all_gates is True
    assert report.is_oos_rank_corr > 0.30
