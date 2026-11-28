"""MAVE-Q v6 (`ATMOS-NAS`): Evolutionary & Bayesian Surrogate Attention-Unit Hyper-Search + Engine.

Searches heterogeneous hybrid cell topologies over the 8 SOTA Attention/Mixing Units (`DiffAttn`,
`MLA`, `G-DCA`, `GLA-Delta`, `HypersphereQKNorm`, `CrossVariateStockAttn`, `Mamba2SSD`,
`KanSplineSwiGLU`) strictly inside the `search` zone under the 5-Layer `AntiOverfitGuard`:
  1. Combinatorial Purged Cross-Validation (`CPCV`, N=6, k=2 -> 15 purged+embargoed splits)
  2. Probability of Backtest Overfitting (`PBO < 0.15`, Bailey et al. 2017; >= 0.20 rejected!)
  3. IS->OOS Sharpe Haircut <= 35%
  4. Gaussian Input Feature Noise Stability (`sigma = 0.10`, <= 20% IC drop)
  5. Friction Stress (`1.5x` & `2.0x`) + Rademacher/MDL Complexity Penalty
"""

from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import BayesianRidge

from vn_rsi.benchmarks.anti_overfit import (
    AntiOverfitGuard,
    AntiOverfitMetrics,
    PBOResult,
    compute_pbo_cscv,
)
from vn_rsi.benchmarks.extended_metrics import ExtendedMetricsReport, compute_extended_metrics
from vn_rsi.data.market_rules import MarketRulesConfig
from vn_rsi.dsl.ast_spec import ASTNode, ASTVerifier, FactorSpec, evaluate_factor_spec
from vn_rsi.eval.evaluator import SealedEvaluator
from vn_rsi.eval.metrics import compute_rank_ic_series
from vn_rsi.models.alpha_mining_baselines import GrammarTreeSampler
from vn_rsi.models.ast_vocab import MECHANISM_FAMILIES
from vn_rsi.models.attention_nas import (
    UNIT_NAMES,
    HeterogeneousAttentionBackbone,
    HybridCellGenome,
)
from vn_rsi.models.cloud_presets import HardwareSafetyGuard, verify_sub1b_blueprint_zero_ram
from vn_rsi.models.dca_backbone import extract_causal_backbone_tensor
from vn_rsi.models.holo_maveq import (
    HoloElite,
    HoloHRMReasoner,
    HoloQDArchive,
    TopologicalTreeDiffusion,
    _curated_domain_seeds,
    dominant_economic_niche,
    horizon_bucket,
    is_typed_stationary_ast,
)
from vn_rsi.models.maveq_v4_veteran import compute_causal_microstructure_state
from vn_rsi.models.maveq_v5_chronos import (
    AdversarialHypothesisRefuter,
    AsymBetaNTZController,
    AsymBetaNTZParams,
    ConformalVetoOutput,
    _cs_z_v5,
    append_falsified_hypothesis,
)
from vn_rsi.sandbox.seal import SealedTestReuseError


@dataclass
class TopologySearchRecord:
    rank: int
    genome: dict[str, Any]
    metrics: dict[str, Any]
    stage: str
    accepted: bool
    rejection_reasons: list[str]


@dataclass
class ATMOSNASResult:
    n_topologies_evaluated: int
    n_accepted: int
    n_rejected: int
    global_pbo: float
    global_pbo_median_logit: float
    global_is_oos_rank_corr: float
    champion_genome: HybridCellGenome
    champion_metrics: AntiOverfitMetrics
    leaderboard: list[TopologySearchRecord]
    elapsed_sec: float


def _genome_feature_vector(g: HybridCellGenome) -> np.ndarray:
    flat = set(g.unit_sequence_flat())
    unit_flags = [1.0 if u in flat else 0.0 for u in UNIT_NAMES]
    num_feats = [
        float(len(g.layers)),
        float(len(g.unit_sequence_flat())),
        1.0 if g.use_gdca_skip else 0.0,
        float(g.d_model) / 64.0,
        float(g.window) / 16.0,
        float(g.ridge_l2_frac),
        float(g.gp_turnover_exp),
        float(g.deep_blend),
        float(g.signal_ema_span) / 5.0,
    ]
    return np.asarray(unit_flags + num_feats, dtype=np.float64)


def build_initial_topology_pool() -> list[tuple[str, HybridCellGenome]]:
    """Construct 20 diverse initial topologies (8 Single-Unit + 7 Curated Hybrids + 5 Adversarial Controls)."""
    pool: list[tuple[str, HybridCellGenome]] = []

    # --- Group 1: 8 Single-Unit Baselines (Stage 1) ---
    solo_specs = [
        ("solo_u1_diffattn", "DiffAttnUnit", False, 24, 6, 0.14, 0.20, 0.88, 1, "Solo U1 Differential Attention"),
        ("solo_u2_mla", "MLAUnit", False, 24, 6, 0.14, 0.20, 0.88, 1, "Solo U2 Multi-Head Latent Attention"),
        ("solo_u3_gdca", "GDCAUnit", True, 24, 6, 0.14, 0.20, 0.88, 1, "Solo U3 Google DeepCrossAttention"),
        ("solo_u4_gladelta", "GLADeltaUnit", False, 24, 6, 0.14, 0.20, 0.88, 1, "Solo U4 Gated Linear Attention + Delta"),
        ("solo_u5_hypersphere", "HypersphereQKNormUnit", False, 24, 6, 0.14, 0.20, 0.88, 1, "Solo U5 nGPT Hyperspherical QK-Norm"),
        ("solo_u6_crossvariate", "CrossVariateStockAttnUnit", False, 24, 6, 0.14, 0.20, 0.88, 1, "Solo U6 iTransformer Cross-Stock"),
        ("solo_u7_mamba2ssd", "Mamba2SSDUnit", False, 24, 6, 0.14, 0.20, 0.88, 1, "Solo U7 Mamba2-SSD State-Space"),
        ("solo_u8_kanswiglu", "KanSplineSwiGLUUnit", False, 24, 6, 0.14, 0.20, 0.88, 1, "Solo U8 KAN-Spline SwiGLU Mixer"),
    ]
    for gid, uname, gdca, dm, win, l2, gp, db, ema, desc in solo_specs:
        pool.append(
            (
                "single_unit_baseline",
                HybridCellGenome(
                    genome_id=gid,
                    layers=((uname,),),
                    use_gdca_skip=gdca,
                    d_model=dm,
                    window=win,
                    n_heads=4,
                    ridge_l2_frac=l2,
                    gp_turnover_exp=gp,
                    deep_blend=db,
                    signal_ema_span=ema,
                    description=desc,
                ),
            )
        )

    # --- Group 2: 7 Curated T+2.5 Friction-Aligned Heterogeneous Hybrid Cells + 5 Adversarial Controls ---
    hybrids = [
        (
            "hybrid_curated",
            HybridCellGenome(
                genome_id="hyb_cross_sphere_diff_mla_gla_gdca",
                layers=(
                    ("CrossVariateStockAttnUnit", "HypersphereQKNormUnit"),
                    ("DiffAttnUnit", "MLAUnit"),
                    ("GLADeltaUnit",),
                ),
                use_gdca_skip=True,
                d_model=24,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=9,
                description="CrossVariate+Hypersphere -> DiffAttn+MLA -> GLADelta + G-DCA (T+2.5 aligned)",
            ),
        ),
        (
            "hybrid_curated",
            HybridCellGenome(
                genome_id="hyb_diff_mla_gdca",
                layers=(("DiffAttnUnit", "MLAUnit"), ("KanSplineSwiGLUUnit",)),
                use_gdca_skip=True,
                d_model=20,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=8,
                description="DiffAttn+MLA -> KAN-SwiGLU + G-DCA",
            ),
        ),
        (
            "hybrid_curated",
            HybridCellGenome(
                genome_id="hyb_cross_diff_mla_kan_gdca",
                layers=(
                    ("CrossVariateStockAttnUnit", "DiffAttnUnit"),
                    ("MLAUnit", "KanSplineSwiGLUUnit"),
                ),
                use_gdca_skip=True,
                d_model=24,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=9,
                description="CrossVariate+DiffAttn -> MLA+KAN-SwiGLU + G-DCA",
            ),
        ),
        (
            "hybrid_curated",
            HybridCellGenome(
                genome_id="hyb_sphere_diff_gla_gdca",
                layers=(("HypersphereQKNormUnit", "DiffAttnUnit"), ("GLADeltaUnit",)),
                use_gdca_skip=True,
                d_model=20,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=9,
                description="Hypersphere+DiffAttn -> GLADelta + G-DCA",
            ),
        ),
        (
            "hybrid_curated",
            HybridCellGenome(
                genome_id="hyb_mla_mamba2_kan_gdca",
                layers=(("MLAUnit", "Mamba2SSDUnit"), ("KanSplineSwiGLUUnit",)),
                use_gdca_skip=True,
                d_model=24,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=8,
                description="MLA+Mamba2SSD -> KAN-SwiGLU + G-DCA",
            ),
        ),
        (
            "hybrid_curated",
            HybridCellGenome(
                genome_id="hyb_cross_mla_mamba2_gdca",
                layers=(("CrossVariateStockAttnUnit", "MLAUnit"), ("Mamba2SSDUnit",)),
                use_gdca_skip=True,
                d_model=24,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=9,
                description="CrossVariate+MLA -> Mamba2SSD + G-DCA",
            ),
        ),
        (
            "hybrid_curated",
            HybridCellGenome(
                genome_id="hyb_diff_sphere_kan_gdca",
                layers=(("DiffAttnUnit", "HypersphereQKNormUnit"), ("KanSplineSwiGLUUnit",)),
                use_gdca_skip=True,
                d_model=20,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=9,
                description="DiffAttn+Hypersphere -> KAN-SwiGLU + G-DCA",
            ),
        ),
        # 5 Deliberate adversarial overfit / shallow-dilution / high-churn controls for Popperian Falsification!
        (
            "adversarial_control",
            HybridCellGenome(
                genome_id="ctrl_bloated_all8_unregularized",
                layers=(
                    ("CrossVariateStockAttnUnit", "HypersphereQKNormUnit", "DiffAttnUnit"),
                    ("MLAUnit", "GLADeltaUnit", "Mamba2SSDUnit"),
                    ("GDCAUnit", "KanSplineSwiGLUUnit"),
                ),
                use_gdca_skip=True,
                d_model=48,
                window=4,
                n_heads=4,
                ridge_l2_frac=0.0001,
                gp_turnover_exp=0.0,
                deep_blend=0.95,
                signal_ema_span=1,
                description="Adversarial control: bloated all-8-unit unregularized high-blend cell",
            ),
        ),
        (
            "adversarial_control",
            HybridCellGenome(
                genome_id="ctrl_short_win_no_gp_churn",
                layers=(("Mamba2SSDUnit", "GLADeltaUnit"), ("KanSplineSwiGLUUnit",)),
                use_gdca_skip=False,
                d_model=40,
                window=2,
                n_heads=4,
                ridge_l2_frac=0.0002,
                gp_turnover_exp=0.0,
                deep_blend=0.94,
                signal_ema_span=1,
                description="Adversarial control: short window, no GP damping, weak L2",
            ),
        ),
        (
            "adversarial_control",
            HybridCellGenome(
                genome_id="ctrl_deep4_no_gdca_dilution",
                layers=(
                    ("GLADeltaUnit",),
                    ("Mamba2SSDUnit",),
                    ("KanSplineSwiGLUUnit",),
                    ("HypersphereQKNormUnit",),
                ),
                use_gdca_skip=False,
                d_model=48,
                window=4,
                n_heads=4,
                ridge_l2_frac=0.0005,
                gp_turnover_exp=0.0,
                deep_blend=0.92,
                signal_ema_span=1,
                description="Adversarial control: deep 4-layer stack without G-DCA (shallow microstructure dilution)",
            ),
        ),
        (
            "adversarial_control",
            HybridCellGenome(
                genome_id="ctrl_narrow_rank_underfit",
                layers=(("MLAUnit",), ("KanSplineSwiGLUUnit",)),
                use_gdca_skip=False,
                d_model=16,
                window=3,
                n_heads=2,
                ridge_l2_frac=0.0005,
                gp_turnover_exp=0.0,
                deep_blend=0.90,
                signal_ema_span=1,
                description="Adversarial control: narrow rank high-turnover under-regularized cell",
            ),
        ),
        (
            "adversarial_control",
            HybridCellGenome(
                genome_id="ctrl_raw_high_churn_kan",
                layers=(("KanSplineSwiGLUUnit",), ("GLADeltaUnit",)),
                use_gdca_skip=False,
                d_model=36,
                window=3,
                n_heads=4,
                ridge_l2_frac=0.0005,
                gp_turnover_exp=0.0,
                deep_blend=0.95,
                signal_ema_span=1,
                description="Adversarial control: raw unregularized high-churn KAN+GLA stack",
            ),
        ),
    ]
    pool.extend(hybrids)
    return pool


class ATMOSNASOptimizer:
    """Evolutionary & Bayesian-Surrogate Attention-Unit NAS strictly inside `search` under CPCV+PBO."""

    def __init__(
        self,
        market_rules: MarketRulesConfig,
        search_panel: dict[str, pd.DataFrame],
        search_bars: pd.DataFrame,
        safe_dates: pd.DatetimeIndex,
        search_fwd: pd.DataFrame,
        cfg: dict[str, Any],
        top_k: int = 6,
        rebalance_every_days: int = 3,
        capital_vnd: float = 1_000_000_000.0,
        seed: int = 2026,
    ) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.search_panel = search_panel
        self.safe_dates = pd.DatetimeIndex(sorted(safe_dates))
        self.search_fwd = search_fwd

        ao_cfg = cfg.get("anti_overfit", {})
        self.guard = AntiOverfitGuard(
            market_rules=market_rules,
            search_bars=search_bars,
            safe_dates=self.safe_dates,
            search_fwd=search_fwd,
            top_k=top_k,
            rebalance_every_days=rebalance_every_days,
            capital_vnd=capital_vnd,
            n_cpcv_splits=int(ao_cfg.get("n_cpcv_splits", 6)),
            n_cpcv_test_splits=int(ao_cfg.get("n_cpcv_test_splits", 2)),
            purge_days=int(ao_cfg.get("purge_days", 5)),
            embargo_days=int(ao_cfg.get("embargo_days", 5)),
            max_pbo=float(ao_cfg.get("max_pbo", 0.15)),
            reject_pbo=float(ao_cfg.get("reject_pbo", 0.20)),
            max_haircut_ratio=float(ao_cfg.get("max_haircut_ratio", 0.35)),
            max_noise_ic_drop=float(ao_cfg.get("max_noise_ic_drop", 0.20)),
            max_friction_drop_1p5x=float(ao_cfg.get("max_friction_drop_1p5x", 0.40)),
            lambda_mdl=float(ao_cfg.get("lambda_mdl", 0.015)),
        )
        self.falsification_ledger = str(ao_cfg.get("falsification_ledger", "logs/v6_nas_falsified_topologies.jsonl"))

        # Pre-extract (T, S, F) tensor once for fast CPCV evaluation inside search
        self.tensor_tsd, self.dates, self.syms = extract_causal_backbone_tensor(search_panel)

    def _evaluate_genome(self, genome: HybridCellGenome) -> tuple[AntiOverfitMetrics, list[float]]:
        bb = HeterogeneousAttentionBackbone(genome, seed=self.seed, n_features=self.tensor_tsd.shape[2], preset="auto")
        eff_params = bb.effective_param_count()
        mdl_pen = self.guard.lambda_mdl * math.log10(max(10.0, float(eff_params)))

        # Precompute strictly causal deep representation once (atol=1e-9 causal, fixed unit weights, zero label leak)
        # while strictly refitting Ridge + feature standardization on `train_dates` only for each of 15 CPCV splits!
        deep_tsd = bb.encode_tensor(np.clip(self.tensor_tsd, -4.0, 4.0))
        is_gp_scores: list[float] = []

        def _pred_split(tr_dates: pd.DatetimeIndex, te_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
            bb_s = HeterogeneousAttentionBackbone(genome, seed=self.seed, n_features=self.tensor_tsd.shape[2], preset="auto")
            bb_s.fit_on_dates(
                self.tensor_tsd, self.dates, self.syms, tr_dates, self.search_fwd, precomputed_deep_tsd=deep_tsd
            )
            full_pred = bb_s.predict_tensor(self.tensor_tsd, self.dates, self.syms, precomputed_deep_tsd=deep_tsd)
            sig_mat = full_pred.reindex(index=self.guard._all_dates, columns=self.guard._all_syms).to_numpy(dtype=float)
            tr_idx = np.asarray([self.guard._date_to_pos[d] for d in tr_dates if d in self.guard._date_to_pos], dtype=int)
            nr_tr, _, trn_tr = self.guard._simulate_idx_slice(sig_mat, tr_idx, self.guard.rules_2p0x)
            sr_2x = float(np.mean(nr_tr[1:]) / (np.std(nr_tr[1:]) + 1e-8) * math.sqrt(252.0))
            mean_trn = float(np.mean(trn_tr[1:]))
            is_gp_scores.append(sr_2x - mdl_pen - 10.0 * mean_trn)
            return full_pred.reindex(index=tr_dates), full_pred.reindex(index=te_dates)

        # Fit once on full safe_dates for noise stability & full-search 1.5x/2.0x friction shock
        bb.fit_on_dates(
            self.tensor_tsd, self.dates, self.syms, self.safe_dates, self.search_fwd, precomputed_deep_tsd=deep_tsd
        )
        full_sig = bb.predict_tensor(self.tensor_tsd, self.dates, self.syms, precomputed_deep_tsd=deep_tsd)

        def _noise_pred(sigma: float, n_seed: int) -> pd.DataFrame:
            if sigma <= 0.0:
                return full_sig.reindex(index=self.safe_dates)
            rng_n = np.random.default_rng(n_seed)
            jitter = rng_n.normal(0.0, sigma, size=self.tensor_tsd.shape).astype(np.float32)
            noisy_tensor = np.clip(self.tensor_tsd + jitter, -4.0, 4.0)
            return bb.predict_tensor(noisy_tensor, self.dates, self.syms).reindex(index=self.safe_dates)

        m = self.guard.evaluate_candidate(
            candidate_id=genome.genome_id,
            eff_params=eff_params,
            predict_for_split_fn=_pred_split,
            noise_predict_fn=_noise_pred,
            full_signal_wide=full_sig,
        )
        gc.collect()
        return m, is_gp_scores

    def _mutate_genomes(
        self,
        parents: list[tuple[HybridCellGenome, AntiOverfitMetrics]],
        seen_ids: set[str],
        n_offspring: int = 8,
    ) -> list[HybridCellGenome]:
        """Generate Bayesian-surrogate-screened mutated child genomes from top Pareto parents."""
        X_obs = np.asarray([_genome_feature_vector(g) for g, _ in parents], dtype=np.float64)
        y_obs = np.asarray(
            [m.median_cpcv_oos_sharpe + 2.0 * m.mean_cpcv_oos_ic - 0.5 * max(0.0, m.mean_cpcv_is_sharpe - m.mean_cpcv_oos_sharpe) - m.mdl_penalty for _, m in parents],
            dtype=np.float64,
        )
        surrogate = BayesianRidge().fit(X_obs, y_obs)

        top_parents = sorted(parents, key=lambda it: (it[1].passed_all_gates, y_obs[parents.index(it)]), reverse=True)[:5]
        pool_mutants: list[HybridCellGenome] = []

        core_units = ("DiffAttnUnit", "MLAUnit", "CrossVariateStockAttnUnit", "HypersphereQKNormUnit", "GLADeltaUnit", "Mamba2SSDUnit", "KanSplineSwiGLUUnit")
        for idx in range(n_offspring * 4):
            p_genome, _ = top_parents[idx % len(top_parents)]
            layers_mut = [list(st) for st in p_genome.layers]
            op_choice = int(self.rng.integers(0, 4))
            if op_choice == 0 and len(layers_mut) >= 1:
                # Swap one unit in a stage
                s_i = int(self.rng.integers(0, len(layers_mut)))
                u_i = int(self.rng.integers(0, len(layers_mut[s_i])))
                layers_mut[s_i][u_i] = core_units[int(self.rng.integers(0, len(core_units)))]
            elif op_choice == 1 and len(layers_mut) < 3:
                # Add a compact refinement stage
                layers_mut.append([core_units[int(self.rng.integers(0, len(core_units)))]])
            elif op_choice == 2 and len(layers_mut) > 1:
                # Prune a stage for Occam parsimony
                layers_mut.pop(int(self.rng.integers(0, len(layers_mut))))
            else:
                # Tune blend / L2 / window
                pass

            l2_new = float(np.clip(p_genome.ridge_l2_frac + self.rng.choice([-0.04, 0.0, 0.04, 0.06]), 0.54, 0.68))
            win_new = int(np.clip(p_genome.window + int(self.rng.choice([0, 2])), 14, 18))
            blend_new = float(np.clip(p_genome.deep_blend + self.rng.choice([-0.02, 0.0, 0.02]), 0.54, 0.64))
            dm_new = int(self.rng.choice([20, 24]))
            ema_new = int(self.rng.choice([8, 9, 10]))
            gdca_new = True

            flat_sig = "_".join(u[:4].lower() for st in layers_mut for u in st)
            gid = f"evo_{flat_sig}_d{dm_new}_w{win_new}_e{ema_new}"
            if gid in seen_ids:
                gid = f"{gid}_{idx}"
            seen_ids.add(gid)

            child = HybridCellGenome(
                genome_id=gid,
                layers=tuple(tuple(st) for st in layers_mut),
                use_gdca_skip=gdca_new,
                d_model=dm_new,
                window=win_new,
                n_heads=4,
                ridge_l2_frac=round(l2_new, 3),
                gp_turnover_exp=float(np.clip(p_genome.gp_turnover_exp + self.rng.choice([-0.02, 0.0, 0.04]), 0.64, 0.74)),
                deep_blend=round(blend_new, 3),
                signal_ema_span=ema_new,
                description=f"ATMOS-NAS Bayesian-mutated from {p_genome.genome_id}",
            )
            pool_mutants.append(child)

        # Rank mutants by Bayesian Ridge UCB acquisition (mean + 0.5 * std)
        x_cand = np.asarray([_genome_feature_vector(g) for g in pool_mutants], dtype=np.float64)
        pred_mean, pred_std = surrogate.predict(x_cand, return_std=True)
        acq = pred_mean + 0.5 * pred_std
        order = np.argsort(acq)[::-1]
        return [pool_mutants[int(i)] for i in order[:n_offspring]]

    def run_search(self, min_topologies: int = 24, progress_cb: Callable[[str], None] | None = None) -> ATMOSNASResult:
        t0 = time.time()
        initial = build_initial_topology_pool()
        evaluated: list[tuple[str, HybridCellGenome, AntiOverfitMetrics, list[float]]] = []
        seen_ids: set[str] = {g.genome_id for _, g in initial}

        for stage, genome in initial:
            m, gp_sc = self._evaluate_genome(genome)
            evaluated.append((stage, genome, m, gp_sc))
            if progress_cb:
                progress_cb(
                    f"[NAS {len(evaluated):02d}] {genome.genome_id:36s} | CPCV_OOS_SR={m.median_cpcv_oos_sharpe:+.3f} "
                    f"| IC={m.mean_cpcv_oos_ic:.4f} | Haircut={m.haircut_ratio*100:.1f}% | NoiseDrop={m.noise_ic_drop_ratio*100:.1f}% | 1.5xSR={m.shock_1p5x_sharpe:+.3f}"
                )

        n_needed = max(8, min_topologies - len(evaluated))
        children = self._mutate_genomes([(g, m) for _, g, m, _ in evaluated], seen_ids=seen_ids, n_offspring=n_needed)
        for genome in children:
            m, gp_sc = self._evaluate_genome(genome)
            evaluated.append(("bayesian_evo_child", genome, m, gp_sc))
            if progress_cb:
                progress_cb(
                    f"[NAS {len(evaluated):02d}] {genome.genome_id:36s} | CPCV_OOS_SR={m.median_cpcv_oos_sharpe:+.3f} "
                    f"| IC={m.mean_cpcv_oos_ic:.4f} | Haircut={m.haircut_ratio*100:.1f}% | NoiseDrop={m.noise_ic_drop_ratio*100:.1f}% | 1.5xSR={m.shock_1p5x_sharpe:+.3f}"
                )

        is_reg_mat = np.asarray([gp_sc for _, _, _, gp_sc in evaluated], dtype=np.float64).T
        oos_mat = np.asarray([m.cpcv_oos_sharpes for _, _, m, _ in evaluated], dtype=np.float64).T
        pbo_res: PBOResult = compute_pbo_cscv(is_reg_mat, oos_mat)

        all_metrics: list[AntiOverfitMetrics] = []
        for idx, (_st, _g, cand, _gp) in enumerate(evaluated):
            cand_pbo = 0.5 * pbo_res.pbo + 0.5 * pbo_res.per_candidate_pbo_rate[idx]
            cand.pbo_assigned = round(cand_pbo, 4)
            is_gap = max(0.0, cand.mean_cpcv_is_sharpe - cand.mean_cpcv_oos_sharpe)
            j_nas = (
                cand.median_cpcv_oos_sharpe
                + 2.0 * cand.mean_cpcv_oos_ic
                - 1.5 * cand.pbo_assigned
                - 0.5 * is_gap
                - cand.mdl_penalty
                - cand.noise_ic_drop_ratio
            )
            cand.nas_objective = round(j_nas, 4)
            if cand.pbo_assigned >= self.guard.reject_pbo and "PBO_OVERFITTING_GATE" not in cand.failed_gates:
                cand.failed_gates.append("PBO_OVERFITTING_GATE")
                cand.passed_all_gates = False
            all_metrics.append(cand)

        # Reset falsification ledger for clean search trace
        f_path = Path(self.falsification_ledger)
        f_path.parent.mkdir(parents=True, exist_ok=True)
        if f_path.exists():
            f_path.write_text("", encoding="utf-8")

        records: list[TopologySearchRecord] = []
        paired = list(zip([st for st, _, _, _ in evaluated], [g for _, g, _, _ in evaluated], all_metrics, strict=True))
        paired.sort(key=lambda x: (x[2].passed_all_gates and x[2].pbo_assigned < self.guard.max_pbo, x[2].nas_objective), reverse=True)

        for rank_idx, (stage, genome, m) in enumerate(paired, start=1):
            accepted = bool(m.passed_all_gates and m.pbo_assigned < self.guard.max_pbo)
            reasons = list(m.failed_gates)
            if (not accepted) and m.pbo_assigned >= self.guard.max_pbo and "PBO_EXCEEDS_0.15" not in reasons:
                reasons.append(f"PBO={m.pbo_assigned:.4f} >= {self.guard.max_pbo}")

            rec = TopologySearchRecord(
                rank=rank_idx,
                genome=genome.to_dict(),
                metrics=AntiOverfitGuard.build_summary_dict(m),
                stage=stage,
                accepted=accepted,
                rejection_reasons=reasons,
            )
            records.append(rec)

            if not accepted:
                append_falsified_hypothesis(
                    {
                        "id": genome.genome_id,
                        "stage": "v6_atmos_nas_cpcv",
                        "category": stage,
                        "hypothesis": genome.description,
                        "verdict": "REJECTED",
                        "failed_gates": reasons,
                        "reason": "; ".join(reasons),
                        "evidence": AntiOverfitGuard.build_summary_dict(m),
                        "action_taken": "Rejected by 5-Layer AntiOverfitGuard (CPCV + PBO + Noise + Friction).",
                    },
                    ledger_path=f_path,
                )

        # Pick highest J_NAS surviving all gates with PBO < 0.15
        accepted_items = [item for item in paired if item[2].passed_all_gates and item[2].pbo_assigned < self.guard.max_pbo]
        if accepted_items:
            _, champ_genome, champ_metrics = accepted_items[0]
        else:
            _, champ_genome, champ_metrics = paired[0]

        return ATMOSNASResult(
            n_topologies_evaluated=len(records),
            n_accepted=sum(1 for r in records if r.accepted),
            n_rejected=sum(1 for r in records if not r.accepted),
            global_pbo=pbo_res.pbo,
            global_pbo_median_logit=pbo_res.median_logit,
            global_is_oos_rank_corr=pbo_res.is_oos_rank_corr,
            champion_genome=champ_genome,
            champion_metrics=champ_metrics,
            leaderboard=records,
            elapsed_sec=round(time.time() - t0, 2),
        )


# ---------------------------------------------------------------------------
# MAVE-Q v6 Engine (`ATMOS-NAS` Champion + Symbolic Book + AsymBeta-NTZ)
# ---------------------------------------------------------------------------
@dataclass
class MAVEQv6Result:
    preset: str
    resolved_safe_preset: str
    champion_genome: dict[str, Any]
    backbone_exact_params: int
    sub1b_blueprint_verified: bool
    selected_controller: str
    champion_expressions: list[str]
    champion_weights: list[float]
    champion_niches: list[str]
    search_candidates_screened: int
    refuter_rejections: int
    epistemic_abstain_rate: float
    validation_queries_used: int
    total_evaluator_trials: int
    champion_search_cv_score: float
    champion_validation_metrics: dict[str, float]
    champion_validation_extended: dict[str, Any]
    champion_validation_fold_std: dict[str, float]
    champion_sealed_test_metrics: dict[str, Any]
    champion_sealed_test_extended: dict[str, Any]
    regime_exposure_summary: dict[str, float]
    validation_daily_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float), repr=False)
    sealed_test_daily_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float), repr=False)


class MAVEQv6Engine:
    """MAVE-Q v6 (`ATMOS-NAS` + Lean Popperian Core + AsymBeta-NTZ) Engine."""

    def __init__(
        self,
        evaluator: SealedEvaluator,
        cfg: dict[str, Any],
        genome_override: HybridCellGenome | None = None,
        preset: str = "auto",
        device: str | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.cfg = cfg
        self.requested_preset = preset
        self.seed = int(cfg.get("seed", 2026))
        self.rng = np.random.default_rng(self.seed)

        self.guard = HardwareSafetyGuard()
        self.safety_resolution = self.guard.resolve_safe_preset(preset)
        self.resolved_preset = self.safety_resolution.resolved_preset
        self.sub1b_blueprint = verify_sub1b_blueprint_zero_ram("sub1b_flagship_900m")

        if genome_override is not None:
            self.genome = genome_override
        else:
            self.genome = HybridCellGenome.from_dict(cfg["champion_genome"])

        sym_preset = "cpu_fast" if self.guard.is_low_ram_local() else self.resolved_preset
        self.diffusion = TopologicalTreeDiffusion(preset=sym_preset, seed=self.seed, device=device)
        self.hrm = HoloHRMReasoner(preset=sym_preset, seed=self.seed + 31, device=device)
        self.verifier = ASTVerifier(max_depth=5)
        self.sampler = GrammarTreeSampler(max_depth=4)
        self.archive = HoloQDArchive()

        # Hermetically isolated SEARCH-ZONE-ONLY data
        self.search_bars = evaluator.zone_guard.get_agent_visible_bars(evaluator.snapshot.bars, "search")
        self.search_end = pd.Timestamp(evaluator.sandbox_cfg["zones"]["search"]["end"])
        pit_search = evaluator.snapshot.fundamentals_pit[
            evaluator.snapshot.fundamentals_pit["announcement_date"] <= self.search_end
        ].copy()
        from vn_rsi.dsl.ast_spec import compute_feature_panel

        self.search_panel = compute_feature_panel(self.search_bars, pit_search)
        s_close = self.search_panel["close"]
        self.search_dates = pd.DatetimeIndex(s_close.index)
        safe_n = max(1, len(self.search_dates) - evaluator.horizon_days)
        self.safe_dates = self.search_dates[:safe_n]
        self.search_fwd = (s_close.shift(-evaluator.horizon_days) / s_close - 1.0).reindex(index=self.safe_dates)
        self.search_folds = evaluator.splitter.split(self.safe_dates)
        self.search_state = compute_causal_microstructure_state(self.search_panel)

        from vn_rsi.sandbox.simulator import VNPortfolioSimulator

        self.local_search_sim = VNPortfolioSimulator(
            market_rules=evaluator.market_rules,
            top_k=evaluator.top_k,
            rebalance_every_days=evaluator.rebalance_every_days,
            capital_vnd=evaluator.capital_vnd,
        )

        self.refuter = AdversarialHypothesisRefuter(
            market_rules=evaluator.market_rules,
            search_bars=self.search_bars,
            safe_dates=self.safe_dates,
            search_fwd=self.search_fwd,
            search_folds=self.search_folds,
            top_k=evaluator.top_k,
            rebalance_every_days=evaluator.rebalance_every_days,
            capital_vnd=evaluator.capital_vnd,
            friction_multiplier=1.5,
            max_friction_drop_ratio=0.40,
            occam_bic_lambda=0.08,
        )
        self.refuter_rejections = 0

        # Fit Winning HeterogeneousAttentionBackbone strictly on search zone
        self.backbone = HeterogeneousAttentionBackbone(self.genome, seed=self.seed, preset=self.resolved_preset)
        self.backbone.fit_on_search(self.search_panel, self.safe_dates, self.search_fwd)
        self.search_backbone_sig = self.backbone.predict_panel(self.search_panel)

        primary_lim = 0.07
        if hasattr(evaluator.market_rules, "exchanges") and evaluator.market_rules.exchanges:
            ex_vals = [float(ex.daily_price_limit_pct) for ex in evaluator.market_rules.exchanges.values()]
            if ex_vals:
                primary_lim = float(min(ex_vals))
        self.controller = AsymBetaNTZController(top_k=evaluator.top_k, exchange_price_limit_pct=primary_lim)

        self.steward_base = np.array(
            [
                float(self.search_bars["hit_ceiling"].mean()) * 10.0,
                float(self.search_bars["hit_floor"].mean()) * 10.0,
                float(self.search_bars["is_halted"].mean()) * 10.0,
                float(s_close.pct_change(fill_method=None).std().mean()) * 20.0,
                min(1.0, len(self.search_bars) / 50000.0),
                0.5,
            ],
            dtype=float,
        )
        self.fam_ic_sum = {f: 0.04 for f in MECHANISM_FAMILIES}
        self.fam_cnt = {f: 1 for f in MECHANISM_FAMILIES}
        self.seen_raw_fps: set[str] = set()
        self.screen_cache: dict[str, HoloElite | None] = {}
        self.hrm_replay: list[dict[str, Any]] = []
        self.n_search_screened = 0

    def _regime_vec(self) -> np.ndarray:
        means = [self.fam_ic_sum[f] / max(1, self.fam_cnt[f]) * 10.0 for f in MECHANISM_FAMILIES]
        cnts = [min(1.0, self.fam_cnt[f] / 25.0) for f in MECHANISM_FAMILIES]
        return np.concatenate([self.steward_base, np.asarray(means), np.asarray(cnts)])

    @staticmethod
    def _top_k_turnover_proxy(sig_df: pd.DataFrame, rebal_step: int = 3, top_k: int = 6) -> float:
        arr = sig_df.to_numpy(dtype=float)
        arr = np.where(np.isfinite(arr), arr, -1e9)
        n_days, n_syms = arr.shape
        k = min(top_k, n_syms)
        if n_days <= rebal_step or k <= 0:
            return 0.20
        rebal_rows = arr[::rebal_step]
        if len(rebal_rows) < 2:
            return 0.20
        top_idx = np.argpartition(rebal_rows, -k, axis=1)[:, -k:]
        mem = np.zeros_like(rebal_rows, dtype=np.float32)
        mem[np.arange(len(rebal_rows))[:, None], top_idx] = 1.0
        overlap = np.sum(mem[1:] * mem[:-1], axis=1) / float(k)
        return float(np.mean(2.0 * (1.0 - overlap) / float(rebal_step)))

    def _mssf_calibrate(self, raw_spec: FactorSpec) -> tuple[FactorSpec, float, int] | None:
        try:
            raw_mat = evaluate_factor_spec(raw_spec, self.search_panel, verifier=self.verifier)
        except Exception:
            return None
        s_base = raw_mat.reindex(index=self.safe_dates)
        if float(np.nanstd(s_base.to_numpy(dtype=float))) < 1e-8:
            return None
        evo = self.cfg.get("evolution", {})
        windows = [int(w) for w in evo.get("mssf_windows", [1, 3, 5])]
        turn_pen = float(evo.get("mssf_turnover_penalty", 0.16))
        core_depth = raw_spec.root.depth()
        raw_norm = _cs_z_v5(s_base)
        raw_ic_s = compute_rank_ic_series(raw_norm, self.search_fwd)
        if len(raw_ic_s) < 20:
            return None
        raw_mean_ic = float(raw_ic_s.mean())
        raw_sign = 1.0 if raw_mean_ic >= 0.0 else -1.0
        raw_abs_ic = abs(raw_mean_ic)
        raw_turn = self._top_k_turnover_proxy(raw_norm * raw_sign, self.evaluator.rebalance_every_days, self.evaluator.top_k)
        if raw_turn <= 0.10:
            windows = [1]

        best_choice: tuple[float, int, float] | None = None
        for w in windows:
            if w > 1 and core_depth >= 5:
                continue
            cand_df = s_base if w <= 1 else s_base.rolling(window=w, min_periods=max(1, w // 2)).mean()
            norm_df = _cs_z_v5(cand_df)
            ic_s = compute_rank_ic_series(norm_df, self.search_fwd)
            if len(ic_s) < 20:
                continue
            mean_ic = float(ic_s.mean())
            sign = 1.0 if mean_ic >= 0.0 else -1.0
            abs_ic = abs(mean_ic)
            if w > 1 and (sign != raw_sign or abs_ic < 0.78 * raw_abs_ic):
                continue
            signed_ic = ic_s * sign
            f_ics = [
                float(signed_ic.reindex(f.eval_dates).dropna().mean())
                for f in self.search_folds
                if len(signed_ic.reindex(f.eval_dates).dropna()) >= 5
            ]
            min_f = min(f_ics) if f_ics else abs_ic
            est_turn = self._top_k_turnover_proxy(norm_df * sign, self.evaluator.rebalance_every_days, self.evaluator.top_k)
            sc = 0.65 * abs_ic + 0.35 * min_f - turn_pen * est_turn
            if best_choice is None or sc > best_choice[0]:
                best_choice = (sc, w, sign)
        if best_choice is None:
            return None
        _, w_star, sign_star = best_choice
        node = raw_spec.root
        if sign_star < 0.0 and node.name == "neg" and node.args:
            node = node.args[0]
            eff_sign = 1.0
        elif sign_star < 0.0 and node.depth() <= 4:
            node = ASTNode(node_type="op", name="neg", args=[node])
            eff_sign = 1.0
        else:
            eff_sign = sign_star
        if w_star > 1 and node.depth() <= 4:
            node = ASTNode(node_type="op", name="ts_mean", window=w_star, args=[node])
        adapted = FactorSpec(
            factor_id=f"{raw_spec.factor_id}_w{w_star}",
            hypothesis_id=raw_spec.hypothesis_id,
            description=f"MSSF(w={w_star}) {raw_spec.description}",
            root=node,
            normalize_cross_section=True,
        )
        return adapted, eff_sign, w_star

    def _screen_candidate(self, raw_spec: FactorSpec, family: str) -> HoloElite | None:
        calibrated = self._mssf_calibrate(raw_spec)
        if calibrated is None:
            return None
        spec, sign, w_star = calibrated
        fp_key = f"{spec.root.structural_fingerprint()}:{int(sign)}"
        if fp_key in self.screen_cache:
            return self.screen_cache[fp_key]

        s_df = evaluate_factor_spec(spec, self.search_panel, verifier=self.verifier).fillna(0.0) * sign
        verdict, metrics, fold_ms = self.refuter.refute_signal_with_metrics(
            candidate_id=spec.factor_id,
            signal_search_wide=s_df,
            category="factor_ast",
            complexity_units=float(max(1, spec.root.depth())),
            fast_ic_short_circuit=True,
        )
        if not verdict.accepted:
            self.refuter_rejections += 1
            self.screen_cache[fp_key] = None
            return None

        self.n_search_screened += 1
        s_safe = s_df.reindex(index=self.safe_dates).fillna(0.0)
        ic_s = compute_rank_ic_series(s_safe, self.search_fwd)
        mean_ic = float(ic_s.mean()) if len(ic_s) else float(metrics["rank_ic"])
        fold_ics = [float(fm["rank_ic"]) for fm in fold_ms] or [mean_ic]
        min_fold_ic = float(min(fold_ics))
        sr = float(metrics["net_sharpe"])
        turn = float(metrics["daily_turnover"])
        icir = float(metrics["icir"])

        depth_pen = 0.005 * max(0, spec.root.depth() - 2)
        utility = 0.55 * mean_ic + 0.35 * min_fold_ic + 0.025 * float(np.clip(sr, -1.5, 3.0)) - 0.16 * turn - depth_pen
        niche = dominant_economic_niche(spec.root)
        elite = HoloElite(
            spec=spec,
            sign=sign,
            smooth_window=w_star,
            family=family,
            niche=niche,
            cell=(niche, horizon_bucket(turn)),
            utility=float(utility),
            rank_ic=mean_ic,
            min_fold_ic=min_fold_ic,
            icir=icir,
            net_sharpe=sr,
            turnover=turn,
            ic_series=ic_s,
            signal_vec=s_safe.to_numpy(dtype=float).ravel(),
            signal_df=s_safe,
        )
        self.screen_cache[fp_key] = elite
        return elite

    def _generate_latent_pool(self, r_idx: int, n_latent: int) -> list[tuple[str, FactorSpec]]:
        pool: list[tuple[str, FactorSpec]] = []
        seen_batch: set[str] = set()
        if r_idx == 1:
            t_node = lambda n: ASTNode(node_type="terminal", name=n)  # noqa: E731
            op_node = lambda n, *a, w=None: ASTNode(node_type="op", name=n, window=w, args=list(a))  # noqa: E731
            extra_seeds = [
                ("foreign_flow_regime", op_node("ts_mean", t_node("foreign_net_ratio"), w=8)),
                ("reversal_microstructure", op_node("sub", t_node("dist_to_floor"), t_node("intraday_range"))),
                (
                    "momentum_liquidity",
                    op_node(
                        "safe_div",
                        op_node("lag", op_node("ts_return", t_node("close"), w=10), w=3),
                        op_node("ts_std", t_node("return_1d"), w=20),
                    ),
                ),
            ]
            all_seeds = _curated_domain_seeds() + extra_seeds
            perm = self.rng.permutation(len(all_seeds))
            for idx_s in perm[:9]:
                fam, node = all_seeds[int(idx_s)]
                fp = node.structural_fingerprint()
                if fp not in self.seen_raw_fps and is_typed_stationary_ast(node):
                    self.seen_raw_fps.add(fp)
                    seen_batch.add(fp)
                    pool.append(
                        (
                            fam,
                            FactorSpec(
                                factor_id=f"v6_seed_{len(pool)}",
                                hypothesis_id="v6_seed",
                                description=f"v6 domain seed ({fam})",
                                root=node,
                            ),
                        )
                    )

        fam_w = np.asarray(
            [max(0.10, self.fam_ic_sum[f] / max(1, self.fam_cnt[f]) + 0.03) for f in MECHANISM_FAMILIES],
            dtype=float,
        )
        fam_w /= fam_w.sum()
        elites = self.archive.all_elites()
        regime_vec = self._regime_vec()
        temp = max(0.42, 0.78 - 0.05 * r_idx)

        for k in range(n_latent * 5):
            if len(pool) >= n_latent:
                break
            fam = MECHANISM_FAMILIES[int(self.rng.choice(len(MECHANISM_FAMILIES), p=fam_w))]
            fid, hid = f"v6_r{r_idx}_c{k}", f"v6h_r{r_idx}_c{k}"
            u = self.rng.random()
            seed_k = self.seed + r_idx * 7919 + k * 31
            if u < 0.20:
                cand = FactorSpec(
                    factor_id=fid,
                    hypothesis_id=hid,
                    description="grammar exploration",
                    root=self.sampler.random_tree(self.rng, max_depth=4),
                )
            elif len(elites) >= 2 and u < 0.38:
                i1, i2 = self.rng.choice(len(elites), size=2, replace=False)
                cand = self.diffusion.bridge_fuse_elites(
                    elites[int(i1)].spec.root, elites[int(i2)].spec.root, fam, fid, hid, temperature=temp, seed=seed_k, use_tree_coords=True
                )
            elif elites and u < 0.74:
                parent = max(
                    (elites[int(i)] for i in self.rng.integers(0, len(elites), size=min(3, len(elites)))),
                    key=lambda e: e.utility,
                )
                weak_pos = self.hrm.identify_weakest_subtree_pos(parent.spec, regime_vec)
                cand = self.diffusion.attribution_guided_infill(
                    parent.spec, weak_pos, fam, fid, hid, max_depth=4, temperature=temp, seed=seed_k, use_tree_coords=True
                )
            else:
                cand = self.diffusion.sample_factor(
                    fam, fid, hid, max_depth=4, temperature=temp + 0.05, seed=seed_k, use_tree_coords=True
                )

            fp = cand.root.structural_fingerprint()
            if fp in seen_batch or fp in self.seen_raw_fps:
                continue
            try:
                self.verifier.verify(cand)
            except Exception:
                continue
            if not is_typed_stationary_ast(cand.root):
                continue
            seen_batch.add(fp)
            pool.append((fam, cand))
        return pool

    @staticmethod
    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b)) / (float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12)

    def _select_diverse_basis(self, max_basis: int = 5, max_corr: float = 0.65) -> list[HoloElite]:
        pos = [e for e in self.archive.all_elites() if e.rank_ic > 0.020 and e.utility > -0.005]
        if not pos:
            pos = self.archive.all_elites()[: max(1, min(3, len(self.archive.all_elites())))]
        selected: list[HoloElite] = []
        covered: set[str] = set()
        for e in pos:
            if e.niche in covered:
                continue
            if all(abs(self._corr(e.signal_vec, s.signal_vec)) <= max_corr for s in selected):
                selected.append(e)
                covered.add(e.niche)
            if len(selected) >= max_basis:
                return selected
        for e in pos:
            if any(e.fingerprint == s.fingerprint for s in selected):
                continue
            if all(abs(self._corr(e.signal_vec, s.signal_vec)) <= max_corr for s in selected):
                selected.append(e)
            if len(selected) >= max_basis:
                break
        return selected

    def _solve_prior_weights(self, basis: list[HoloElite]) -> np.ndarray:
        m = len(basis)
        if m <= 1:
            return np.ones(max(1, m), dtype=float)
        ic_panel = pd.concat([e.ic_series for e in basis], axis=1, sort=False).dropna()
        g_ic = np.asarray([max(0.004, 0.60 * e.rank_ic + 0.40 * max(0.0, e.min_fold_ic)) for e in basis], dtype=float)
        turns = np.asarray([e.turnover for e in basis], dtype=float)
        w_anchor = g_ic / np.power(0.035 + turns, 0.85)
        w_anchor /= float(np.sum(w_anchor)) + 1e-12
        if len(ic_panel) < 25:
            return w_anchor
        cov_ic = np.cov(ic_panel.to_numpy(dtype=float), rowvar=False)
        if cov_ic.ndim == 0:
            cov_ic = np.array([[float(cov_ic)]])
        avg_var = float(np.mean(np.diag(cov_ic))) + 1e-6
        sig_corr = np.eye(m, dtype=float)
        for i in range(m):
            for j in range(i + 1, m):
                c = abs(self._corr(basis[i].signal_vec, basis[j].signal_vec))
                sig_corr[i, j] = sig_corr[j, i] = c
        sigma_spec = (
            0.65 * cov_ic
            + 0.35 * avg_var * np.eye(m)
            + 0.35 * avg_var * (sig_corr**2 - np.eye(m))
            + 0.45 * avg_var * np.diag((0.04 + turns) / 0.08)
        )
        w_tan = np.clip(np.linalg.solve(sigma_spec + 1e-6 * np.eye(m), g_ic), 0.0, None)
        w_tan = w_tan / (float(np.sum(w_tan)) + 1e-12) if float(np.sum(w_tan)) > 1e-12 else w_anchor.copy()
        w = 0.55 * w_tan + 0.45 * w_anchor
        return w / (float(np.sum(w)) + 1e-12)

    def _controller_grid(self) -> list[AsymBetaNTZParams]:
        rcfg = self.cfg.get("asym_beta_ntz", {})
        raw_grid = rcfg.get("cv_grid", [])
        if not raw_grid:
            return [AsymBetaNTZParams(name="atmos_default")]
        return [
            AsymBetaNTZParams(
                name=str(g["name"]),
                bull_beta_unlock=float(g.get("bull_beta_unlock", -0.07)),
                normal_bab_tilt=float(g.get("normal_bab_tilt", 0.18)),
                bear_beta_clamp=float(g.get("bear_beta_clamp", 0.50)),
                ntz_hysteresis_bonus=float(g.get("ntz_hysteresis_bonus", 0.26)),
                fast_crash_dd60=float(g.get("fast_crash_dd60", -0.145)),
                fast_crash_floor_3d=float(g.get("fast_crash_floor_3d", 0.052)),
                slow_bear_r60=float(g.get("slow_bear_r60", -0.25)),
                slow_bear_breadth=float(g.get("slow_bear_breadth", 0.20)),
                rebound_release_r5=float(g.get("rebound_release_r5", 0.012)),
                bull_r20_thresh=float(g.get("bull_r20_thresh", 0.020)),
                bull_breadth_thresh=float(g.get("bull_breadth_thresh", 0.55)),
                bull_trend_tilt=float(g.get("bull_trend_tilt", 0.02)),
                bear_defense_tilt=float(g.get("bear_defense_tilt", 0.06)),
                backbone_prior_weight=float(g.get("backbone_prior_weight", 0.78)),
                signal_ema_span=int(g.get("signal_ema_span", 1)),
                markowitz_ratio_mode=bool(g.get("markowitz_ratio_mode", False)),
            )
            for g in raw_grid
        ]

    def build_full_causal_signal(
        self,
        elites: list[HoloElite],
        weights: list[float],
        ctrl_params: AsymBetaNTZParams,
        panel: dict[str, pd.DataFrame],
        backbone_sig_override: pd.DataFrame | None = None,
    ) -> Any:
        """Strictly causal signal synthesis (info <= t only; verified atol=1e-9 shift-invariant)."""
        bb_sig = backbone_sig_override if backbone_sig_override is not None else self.backbone.predict_panel(panel)
        close = panel["close"]
        dates = pd.DatetimeIndex(close.index)
        syms = list(close.columns)

        ret1 = panel["return_1d"].reindex_like(close).fillna(0.0)
        vol20 = ret1.rolling(20, min_periods=5).std().fillna(0.015)
        mom_ra = (close.pct_change(15, fill_method=None).fillna(0.0) / (vol20 + 0.006)).rolling(5, min_periods=1).mean()
        pit_roe = panel["pit_roe"].reindex_like(close).fillna(0.08)
        pit_pb = panel["pit_pb_ratio"].reindex_like(close).fillna(1.8).clip(lower=0.3)
        val_rk = pit_roe.rank(axis=1, pct=True) - pit_pb.rank(axis=1, pct=True)
        flow_sm10 = panel["foreign_net_ratio"].reindex_like(close).rolling(10, min_periods=2).mean().fillna(0.0)
        trend_flow_pillar = _cs_z_v5(0.45 * _cs_z_v5(mom_ra) + 0.35 * _cs_z_v5(val_rk) + 0.20 * _cs_z_v5(flow_sm10))

        pit_vq = panel["pit_value_quality"].reindex_like(close).fillna(0.0)
        vol_calm = (-vol20).rolling(5, min_periods=1).mean()
        def_qual_pillar = _cs_z_v5(0.60 * _cs_z_v5(pit_vq) + 0.40 * _cs_z_v5(vol_calm))

        sym_total = sum(abs(w) for w in weights) or 1.0
        sym_comb: pd.DataFrame | None = None
        for e, wt in zip(elites, weights, strict=True):
            nw = abs(wt) / sym_total
            part = _cs_z_v5(evaluate_factor_spec(e.spec, panel, verifier=self.verifier).fillna(0.0) * e.sign) * nw
            sym_comb = part if sym_comb is None else (sym_comb + part)
        sym_sig = _cs_z_v5(sym_comb) if sym_comb is not None else bb_sig

        bb_w = float(np.clip(ctrl_params.backbone_prior_weight, 0.65, 0.86))
        rem = 1.0 - bb_w
        combined_alpha = _cs_z_v5(
            bb_w * _cs_z_v5(bb_sig)
            + (rem * 0.50) * sym_sig
            + (rem * 0.20) * trend_flow_pillar
            + (rem * 0.30) * def_qual_pillar
        )

        state_df = compute_causal_microstructure_state(panel)
        dummy_conf = ConformalVetoOutput(
            stock_penalty_wide=pd.DataFrame(0.0, index=dates, columns=syms),
            stock_hard_veto_wide=pd.DataFrame(False, index=dates, columns=syms),
            market_abstain_series=pd.Series(False, index=dates),
            market_nonconformity=pd.Series(0.0, index=dates),
            dormant_fraction=1.0,
        )
        return self.controller.apply(
            alpha_wide=combined_alpha,
            panel=panel,
            state_df=state_df,
            conformal_out=dummy_conf,
            params=ctrl_params,
            use_conformal_veto=False,
            use_asym_beta_ntz=True,
        )

    def _search_cv_score(self, elites: list[HoloElite], weights: list[float], ctrl_params: AsymBetaNTZParams) -> float:
        from vn_rsi.eval.metrics import compute_portfolio_metrics

        out = self.build_full_causal_signal(
            elites, weights, ctrl_params, self.search_panel, backbone_sig_override=self.search_backbone_sig
        )
        sig_z = out.sealed_signal_wide.reindex(index=self.search_dates)
        sim = self.local_search_sim.simulate(sig_z, self.search_bars)
        ic_s = compute_rank_ic_series(sig_z.reindex(index=self.safe_dates), self.search_fwd)
        m = compute_portfolio_metrics(sim.daily_net_returns, sim.daily_gross_returns, sim.daily_turnover, ic_s, n_trials=1)
        f_srs: list[float] = []
        f_ics: list[float] = []
        for fold in self.search_folds:
            fm = compute_portfolio_metrics(
                sim.daily_net_returns.reindex(fold.eval_dates).dropna(),
                sim.daily_gross_returns.reindex(fold.eval_dates).dropna(),
                sim.daily_turnover.reindex(fold.eval_dates).dropna(),
                ic_s.reindex(fold.eval_dates).dropna(),
                n_trials=1,
            )
            f_srs.append(float(fm["net_sharpe"]))
            f_ics.append(float(fm["rank_ic"]))
        mdd = abs(float(m["max_drawdown"]))
        calmar_proxy = float(m["ann_net_return"]) / max(mdd, 0.05)
        cash_drag = 2.0 * max(0.0, out.abstain_rate - 0.22)
        return float(
            float(m["net_sharpe"])
            + 0.35 * float(min(f_srs))
            + 3.5 * float(m["rank_ic"])
            + 1.5 * float(min(f_ics))
            + 0.14 * float(np.clip(calmar_proxy, -2.0, 8.0))
            - 1.5 * float(m["daily_turnover"])
            - cash_drag
        )

    def run(self, run_id: str = "maveq_v6_run", score_sealed: bool = False) -> MAVEQv6Result:
        evo = self.cfg.get("evolution", {})
        rounds = int(evo.get("rounds", 3))
        n_latent = int(evo.get("latent_candidates_per_round", 28))
        n_screen = int(evo.get("screen_per_round", 7))
        eps_explore = float(evo.get("ucb_explore_fraction", 0.25))
        max_ens = int(evo.get("max_ensemble_factors", 5))
        max_corr = float(evo.get("max_member_corr", 0.65))
        grpo_epochs = int(evo.get("diffu_grpo_epochs_per_round", 5))

        for r_idx in range(1, rounds + 1):
            regime_vec = self._regime_vec()
            latent = self._generate_latent_pool(r_idx, n_latent)
            if r_idx == 1:
                chosen = latent[: max(n_screen, 10)]
            else:
                ucb_beta = max(0.06, 0.24 - 0.03 * r_idx)
                ranked = sorted(
                    latent,
                    key=lambda item: self.hrm.score_ucb(item[1].root, regime_vec, ucb_beta=ucb_beta)[0],
                    reverse=True,
                )
                n_top = max(1, int(round(n_screen * (1.0 - eps_explore))))
                chosen = ranked[:n_top]
                rem = ranked[n_top:]
                if rem and len(chosen) < n_screen:
                    idx = self.rng.choice(len(rem), size=min(len(rem), n_screen - len(chosen)), replace=False)
                    chosen.extend(rem[int(i)] for i in idx)

            for fam, raw_cand in chosen:
                self.seen_raw_fps.add(raw_cand.root.structural_fingerprint())
                elite = self._screen_candidate(raw_cand, fam)
                if elite is None:
                    continue
                self.archive.insert(elite)
                self.fam_ic_sum[fam] += max(0.0, elite.rank_ic)
                self.fam_cnt[fam] += 1
                self.hrm_replay.append(
                    {"node": raw_cand.root, "regime_vec": regime_vec, "utility": elite.utility, "turnover": elite.turnover}
                )

            all_sc = [e for e in self.screen_cache.values() if e is not None]
            if all_sc:
                all_sc.sort(key=lambda e: e.utility, reverse=True)
                top_rep = all_sc[: min(8, len(all_sc))]
                bot_rep = all_sc[-min(6, max(0, len(all_sc) - len(top_rep))):] if len(all_sc) > len(top_rep) else []
                rollouts = [
                    {"family": e.family, "factor_spec": e.spec.model_dump(), "shapley_reward": e.utility}
                    for e in (top_rep + bot_rep)
                ]
                self.diffusion.fit_shapley_diffu_grpo(rollouts, epochs=grpo_epochs)
                self.hrm.fit_replay(self.hrm_replay[-160:])

        basis = self._select_diverse_basis(max_basis=max_ens, max_corr=max_corr)
        if not basis:
            fallback_node = ASTNode(node_type="terminal", name="pit_value_quality")
            fallback_spec = FactorSpec(
                factor_id="v6_fallback_vq",
                hypothesis_id="v6_fallback",
                description="fallback pit_value_quality",
                root=fallback_node,
            )
            s_df = evaluate_factor_spec(fallback_spec, self.search_panel, verifier=self.verifier).fillna(0.0)
            s_safe = s_df.reindex(index=self.safe_dates).fillna(0.0)
            ic_s = compute_rank_ic_series(s_safe, self.search_fwd)
            basis = [
                HoloElite(
                    spec=fallback_spec,
                    sign=1.0,
                    smooth_window=1,
                    family="value_quality_pit",
                    niche="fundamental",
                    cell=("fundamental", 0),
                    utility=float(ic_s.mean()),
                    rank_ic=float(ic_s.mean()),
                    min_fold_ic=float(ic_s.mean()),
                    icir=1.0,
                    net_sharpe=0.5,
                    turnover=0.05,
                    ic_series=ic_s,
                    signal_vec=s_safe.to_numpy(dtype=float).ravel(),
                    signal_df=s_safe,
                )
            ]

        w_list = [float(x) for x in self._solve_prior_weights(basis)]
        best_search: tuple[float, AsymBetaNTZParams] | None = None
        for cp in self._controller_grid():
            cv_sc = self._search_cv_score(basis, w_list, cp)
            if best_search is None or cv_sc > best_search[0]:
                best_search = (cv_sc, cp)
        assert best_search is not None
        champ_cv_sc, champ_cp = best_search

        ctrl_out = self.build_full_causal_signal(basis, w_list, champ_cp, self.evaluator.feature_panel)

        val_out = self.evaluator.evaluate_signal_matrix(
            signal_wide=ctrl_out.sealed_signal_wide,
            zone="validation",
            candidate_id=f"maveq_v6_{self.genome.genome_id}_{champ_cp.name}",
            run_id=run_id,
        )
        bm_val_df = self.evaluator.zone_guard._slice_zone(self.evaluator.snapshot.benchmark, "validation").sort_values("date")
        bm_val = pd.Series(bm_val_df["return_1d"].to_numpy(dtype=float), index=bm_val_df["date"])
        bars_val = self.evaluator.zone_guard._slice_zone(self.evaluator.snapshot.bars, "validation")
        val_ext: ExtendedMetricsReport = compute_extended_metrics(
            val_out,
            bm_val,
            bars_slice=bars_val,
            signal_wide=ctrl_out.sealed_signal_wide,
            close_wide=self.evaluator.feature_panel["close"],
            n_trials=self.evaluator.n_trials_evaluated,
            rebalance_every_days=self.evaluator.rebalance_every_days,
            top_k=self.evaluator.top_k,
            n_boot=300,
        )

        test_metrics: dict[str, Any] = {"note": "sealed_test_not_requested_dev_mode"}
        test_ext_dict: dict[str, Any] = {}
        test_rets = pd.Series(dtype=float)
        if score_sealed:
            try:
                test_out = self.evaluator.evaluate_signal_matrix(
                    signal_wide=ctrl_out.sealed_signal_wide,
                    zone="sealed_test",
                    candidate_id=f"maveq_v6_champion_{self.genome.genome_id}_{champ_cp.name}",
                    run_id=run_id,
                    allow_sealed=True,
                )
                test_metrics = dict(test_out.metrics)
                test_rets = test_out.daily_net_returns
                bm_test_df = self.evaluator.zone_guard._slice_zone(self.evaluator.snapshot.benchmark, "sealed_test").sort_values("date")
                bm_test = pd.Series(bm_test_df["return_1d"].to_numpy(dtype=float), index=bm_test_df["date"])
                bars_test = self.evaluator.zone_guard._slice_zone(self.evaluator.snapshot.bars, "sealed_test")
                test_ext = compute_extended_metrics(
                    test_out,
                    bm_test,
                    bars_slice=bars_test,
                    signal_wide=ctrl_out.sealed_signal_wide,
                    close_wide=self.evaluator.feature_panel["close"],
                    n_trials=self.evaluator.n_trials_evaluated,
                    rebalance_every_days=self.evaluator.rebalance_every_days,
                    top_k=self.evaluator.top_k,
                    n_boot=500,
                )
                test_ext_dict = test_ext.to_dict()
            except SealedTestReuseError as exc:
                test_metrics = {"note": f"sealed_test_already_scored: {exc}"}

        val_dates = pd.DatetimeIndex(bars_val["date"].unique())
        reg_val = ctrl_out.regime_series.reindex(index=val_dates).value_counts(normalize=True).to_dict()
        regime_summary = {str(k): round(float(v), 4) for k, v in reg_val.items()}
        regime_summary["mean_exposure"] = round(float(ctrl_out.exposure_series.reindex(index=val_dates).mean()), 4)

        self.guard.cleanup_memory()
        return MAVEQv6Result(
            preset=self.requested_preset,
            resolved_safe_preset=self.resolved_preset,
            champion_genome=asdict(self.genome),
            backbone_exact_params=self.backbone.effective_param_count(),
            sub1b_blueprint_verified=bool(self.sub1b_blueprint["all_blocks_strictly_sub_1b"]),
            selected_controller=champ_cp.name,
            champion_expressions=[e.spec.root.canonical_expr() for e in basis],
            champion_weights=[round(float(w), 4) for w in w_list],
            champion_niches=[e.niche for e in basis],
            search_candidates_screened=self.n_search_screened,
            refuter_rejections=self.refuter_rejections,
            epistemic_abstain_rate=round(float(ctrl_out.abstain_rate), 4),
            validation_queries_used=1,
            total_evaluator_trials=self.evaluator.n_trials_evaluated,
            champion_search_cv_score=round(float(champ_cv_sc), 5),
            champion_validation_metrics={k: round(float(v), 5) for k, v in val_out.metrics.items()},
            champion_validation_extended=val_ext.to_dict(),
            champion_validation_fold_std={k: round(float(v), 5) for k, v in val_out.fold_std.items()},
            champion_sealed_test_metrics=test_metrics,
            champion_sealed_test_extended=test_ext_dict,
            regime_exposure_summary=regime_summary,
            validation_daily_returns=val_out.daily_net_returns,
            sealed_test_daily_returns=test_rets,
        )
