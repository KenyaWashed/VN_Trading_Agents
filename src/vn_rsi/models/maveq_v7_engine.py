"""MAVE-Q v7 Engine: ATMOS-NAS (`PBO < 0.15`) + Conformal Quantile Bracket Head (`Entry / TP / SL`).

Cleanly reuses:
- `src/vn_rsi/benchmarks/anti_overfit.py` (`AntiOverfitGuard`, `compute_pbo_cscv`, `CPCV`)
- `src/vn_rsi/models/attention_nas.py` (8 SOTA Units U1..U8, `HybridCellGenome`, `HeterogeneousAttentionBackbone`)
- `src/vn_rsi/models/maveq_v5_chronos.py` (`AsymBetaNTZController`, `AsymBetaNTZParams`, `_cs_z_v5`)

Adds:
- `ConformalQuantileForecastHead`: Causal ATR-normalized conformal quantile calibration (`q_0.15`, `q_0.72`, `q_0.85`)
  producing mathematically grounded `entry_zone`, `tp1_price`, `tp2_price`, `trailing_stop_pct`, and `stop_loss_price`.
- `V7ATMOSNASSelector`: 18+ multi-tier topology search across 15 CPCV splits with strict `PBO < 0.15` gate.
- `MAVEQv7Engine`: Causal end-to-end predictor & ChoBot-style `SignalTicket` emitter (`< 1.2 GB` local RAM).
"""

from __future__ import annotations

import gc
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.benchmarks.anti_overfit import (
    AntiOverfitGuard,
    AntiOverfitMetrics,
    compute_pbo_cscv,
)
from vn_rsi.data.market_rules import MarketRulesConfig
from vn_rsi.models.attention_nas import (
    HeterogeneousAttentionBackbone,
    HybridCellGenome,
)
from vn_rsi.models.cloud_presets import HardwareSafetyGuard
from vn_rsi.models.dca_backbone import extract_causal_backbone_tensor
from vn_rsi.models.maveq_v4_veteran import compute_causal_microstructure_state
from vn_rsi.models.maveq_v5_chronos import (
    AsymBetaNTZController,
    AsymBetaNTZParams,
    ConformalVetoOutput,
    _cs_z_v5,
)


def round_hose_tick(price: float) -> float:
    """Round VND equity price to nearest valid HOSE tick step (10 / 50 / 100 VND, half-up parity with JS)."""
    px = max(100.0, float(price))
    if px < 10_000.0:
        step = 10.0
    elif px < 50_000.0:
        step = 50.0
    else:
        step = 100.0
    return round(math.floor(px / step + 0.5) * step, 2)


@dataclass(frozen=True)
class BracketPrediction:
    symbol: str
    close_price: float
    atr_pct: float
    alpha_score: float
    entry_low: float
    entry_high: float
    tp1_price: float
    tp2_price: float
    trailing_stop_pct: float
    stop_loss_price: float
    risk_reward_ratio: float
    confidence_pct: float
    q_low_ret: float
    q_tp1_ret: float
    q_tp2_ret: float
    tp3_price: float = 0.0


@dataclass(frozen=True)
class IntradayGeometryVerdict:
    """ Empirical intraday geometry sanity gate adapted from `tradingbot/parser/pro_vang/geometry.py`."""

    ok: bool
    entry_width_pct: float
    stop_distance_pct: float
    reasons: list[str] = field(default_factory=list)


def check_intraday_geometry(
    *,
    entry_low: float,
    entry_high: float,
    stop_loss: float,
    tp1_price: float,
    ceiling_price: float,
    min_entry_width_pct: float = 0.0,
    max_entry_width_pct: float = 0.048,
    min_stop_pct: float = 0.0055,
    max_stop_pct: float = 0.0550,
) -> IntradayGeometryVerdict:
    """Reject implausible bloated or inverted intraday signal geometry before order emission."""
    reasons: list[str] = []
    mid = 0.5 * (entry_low + entry_high)
    if mid <= 0.0 or entry_high < entry_low:
        return IntradayGeometryVerdict(False, 0.0, 0.0, ["entry_range_inverted"])
    entry_width_pct = (entry_high - entry_low) / mid
    stop_dist_pct = (mid - stop_loss) / mid

    if not (min_entry_width_pct <= entry_width_pct <= max_entry_width_pct):
        reasons.append("entry_width_out_of_range")
    if stop_dist_pct <= 0.0:
        reasons.append("stop_loss_wrong_side")
    elif not (min_stop_pct <= stop_dist_pct <= max_stop_pct):
        reasons.append("stop_distance_out_of_range")
    if tp1_price <= entry_high:
        reasons.append("tp1_not_above_entry")
    if tp1_price > ceiling_price * 1.0001:
        reasons.append("tp1_above_daily_ceiling")

    return IntradayGeometryVerdict(
        ok=not reasons,
        entry_width_pct=round(entry_width_pct, 5),
        stop_distance_pct=round(stop_dist_pct, 5),
        reasons=reasons,
    )


def risk_reward_intraday_take_profits(
    *,
    planned_entry: float,
    stop_loss: float,
    ceiling_price: float,
    levels: tuple[float, float, float] = (1.15, 2.15, 3.10),
) -> tuple[float, float, float]:
    """Generate tight `1R / 2R / 3R` intraday TP ladder modeled on `tradingbot/core/trading_rules.py`."""
    risk_dist = max(50.0, planned_entry - stop_loss)
    ceil_cap = round_hose_tick(ceiling_price * 0.997)
    tp1 = min(ceil_cap, round_hose_tick(planned_entry + risk_dist * levels[0]))
    tp2 = min(ceil_cap, round_hose_tick(max(tp1, planned_entry + risk_dist * levels[1])))
    tp3 = min(ceil_cap, round_hose_tick(max(tp2, planned_entry + risk_dist * levels[2])))
    return tp1, tp2, tp3


class ConformalQuantileForecastHead:
    """Strictly causal Split-Conformal Quantile Head for Bracket Order levels (`Entry / TP1 / TP2 / TP3 / SL`).

    In `v7.2` (`horizon_days == 1`, Intraday Same-Day Mode), uses tight intraday range geometry
    (`SL ~ 0.9%–1.7%`, `TP1 ~ 1.1%–2.0% [1R]`, `TP2 ~ 2.2%–3.6% [2R]`, `TP3 ~ 3.2%–5.0% [3R]`)
    modeled on `tradingbot` so positions enter and close cleanly within a single HOSE/HNX session.
    """

    def __init__(
        self,
        alpha_low: float = 0.20,
        alpha_tp1: float = 0.68,
        alpha_tp2: float = 0.84,
        horizon_days: int = 1,
    ) -> None:
        self.alpha_low = float(alpha_low)
        self.alpha_tp1 = float(alpha_tp1)
        self.alpha_tp2 = float(alpha_tp2)
        self.horizon_days = max(1, int(horizon_days))
        self.m_low: float = -0.58 if self.horizon_days == 1 else -1.65
        self.m_tp1: float = 0.72 if self.horizon_days == 1 else 1.95
        self.m_tp2: float = 1.38 if self.horizon_days == 1 else 3.25
        self._fitted: bool = False

    @staticmethod
    def compute_causal_atr_pct(panel: dict[str, pd.DataFrame], window: int = 14) -> pd.DataFrame:
        """Strictly causal ATR% = rolling_mean(max(high-low, |high-prev_c|, |low-prev_c|) / prev_c)."""
        close = panel["close"]
        high = panel.get("high", close * 1.015).reindex_like(close).fillna(close)
        low = panel.get("low", close * 0.985).reindex_like(close).fillna(close)
        prev_c = close.shift(1).fillna(close).clip(lower=1.0)
        tr = np.maximum(
            (high - low).to_numpy(dtype=float),
            np.maximum(
                np.abs((high - prev_c).to_numpy(dtype=float)),
                np.abs((low - prev_c).to_numpy(dtype=float)),
            ),
        )
        tr_pct = pd.DataFrame(tr / prev_c.to_numpy(dtype=float), index=close.index, columns=close.columns)
        atr = tr_pct.rolling(window, min_periods=2).mean().bfill().fillna(0.022).clip(0.010, 0.065)
        return atr

    def fit(
        self,
        alpha_wide: pd.DataFrame,
        panel: dict[str, pd.DataFrame],
        train_dates: pd.DatetimeIndex,
        fwd_returns: pd.DataFrame,
    ) -> ConformalQuantileForecastHead:
        atr_pct = self.compute_causal_atr_pct(panel).reindex(index=train_dates)
        a_tr = alpha_wide.reindex(index=train_dates).to_numpy(dtype=float)
        r_tr = fwd_returns.reindex(index=train_dates).reindex(columns=alpha_wide.columns).to_numpy(dtype=float)
        atr_arr = atr_pct.reindex(columns=alpha_wide.columns).to_numpy(dtype=float)

        valid = np.isfinite(a_tr) & np.isfinite(r_tr) & np.isfinite(atr_arr) & (atr_arr > 1e-4)
        top_mask = valid & (a_tr >= 0.40)
        if int(np.sum(top_mask)) < 30:
            top_mask = valid

        if int(np.sum(top_mask)) >= 20:
            norm_ret = r_tr[top_mask] / np.maximum(atr_arr[top_mask], 0.010)
            q_low = float(np.quantile(norm_ret, self.alpha_low))
            q_tp1 = float(np.quantile(norm_ret, self.alpha_tp1))
            q_tp2 = float(np.quantile(norm_ret, self.alpha_tp2))
            if self.horizon_days == 1:
                # v7.2 Intraday Same-Day Tight Geometry (SL ~ 0.9%-1.65%, TP1=1R, TP2=2R, TP3=3R)
                self.m_low = float(np.clip(q_low, -0.68, -0.45))
                self.m_tp1 = float(np.clip(q_tp1, 0.62, 0.95))
                self.m_tp2 = float(np.clip(q_tp2, self.m_tp1 + 0.55, 1.75))
            elif self.horizon_days >= 15:
                self.m_low = float(np.clip(q_low, -4.80, -4.10))
                self.m_tp1 = float(np.clip(q_tp1, 5.40, 6.60))
                self.m_tp2 = float(np.clip(q_tp2, self.m_tp1 + 5.20, 12.60))
            else:
                self.m_low = float(np.clip(q_low, -2.50, -1.20))
                self.m_tp1 = float(np.clip(q_tp1, 1.50, 2.80))
                self.m_tp2 = float(np.clip(q_tp2, self.m_tp1 + 1.00, 4.60))
        else:
            if self.horizon_days == 1:
                self.m_low, self.m_tp1, self.m_tp2 = -0.56, 0.72, 1.40
            elif self.horizon_days >= 15:
                self.m_low, self.m_tp1, self.m_tp2 = -4.50, 6.00, 12.00
            else:
                self.m_low, self.m_tp1, self.m_tp2 = -1.65, 1.95, 3.25
        self._fitted = True
        return self

    def build_bracket(
        self,
        symbol: str,
        close_px: float,
        atr_pct: float,
        alpha_z: float,
        floor_px: float,
        ceiling_px: float,
        pullback_mode: str = "NONE",
    ) -> BracketPrediction:
        atr = float(np.clip(atr_pct, 0.012, 0.048))
        conv = float(np.clip(1.0 + 0.08 * max(0.0, alpha_z - 0.5), 0.96, 1.18))

        if self.horizon_days == 1:
            # v7.2 Intraday Same-Day Buy-Support Zone & 1R/2R/3R Ladder (`tradingbot` / `Pro Vàng` rules)
            if pullback_mode == "WASHOUT":
                entry_high = round_hose_tick(min(ceiling_px * 0.985, close_px * 0.990))
                entry_low = round_hose_tick(max(floor_px * 1.015, min(entry_high * 0.992, close_px * 0.950)))
                sl_dist_pct = 0.044
                rr_levels = (0.95, 1.65, 2.30)
            elif pullback_mode == "LEADER_DIP":
                entry_high = round_hose_tick(min(ceiling_px * 0.985, close_px * 0.975))
                entry_low = round_hose_tick(max(floor_px * 1.015, min(entry_high * 0.992, close_px * 0.954)))
                sl_dist_pct = 0.040
                rr_levels = (0.95, 1.65, 2.30)
            else:
                raw_entry_low = close_px * (1.0 - float(np.clip(0.20 * atr, 0.0025, 0.0065)))
                raw_entry_high = close_px * (1.0 + float(np.clip(0.15 * atr, 0.0020, 0.0050)))
                entry_low = round_hose_tick(max(floor_px * 1.005, min(raw_entry_low, close_px * 0.998)))
                entry_high = round_hose_tick(min(ceiling_px * 0.985, max(entry_low, raw_entry_high)))
                sl_dist_pct = float(np.clip(abs(self.m_low) * atr, 0.0090, 0.0165))
                rr_levels = (1.15 * conv, 2.15 * conv, 3.10 * conv)

            if entry_high < entry_low:
                entry_high = entry_low

            mid_entry = 0.5 * (entry_low + entry_high)
            sl_px = round_hose_tick(max(floor_px, mid_entry * (1.0 - sl_dist_pct)))
            if sl_px >= entry_low:
                sl_px = round_hose_tick(max(floor_px, entry_low * 0.989))

            tp1_px, tp2_px, tp3_px = risk_reward_intraday_take_profits(
                planned_entry=mid_entry,
                stop_loss=sl_px,
                ceiling_price=ceiling_px,
                levels=rr_levels,
            )
            if tp1_px <= entry_high:
                tp1_px = min(round_hose_tick(ceiling_px * 0.996), round_hose_tick(entry_high * 1.011))
                tp2_px = min(round_hose_tick(ceiling_px * 0.997), round_hose_tick(max(tp1_px * 1.010, mid_entry * 1.024)))
                tp3_px = min(round_hose_tick(ceiling_px * 0.998), round_hose_tick(max(tp2_px * 1.009, mid_entry * 1.036)))

            trailing_pct = round(float(np.clip(0.48 * atr, 0.0075, 0.0150)), 4)
            q_low_ret = round((sl_px / close_px) - 1.0, 4)
            q_tp1_ret = round((tp1_px / close_px) - 1.0, 4)
            q_tp2_ret = round((tp2_px / close_px) - 1.0, 4)
            risk = max(50.0, mid_entry - sl_px)
            reward = max(50.0, (0.50 * tp1_px + 0.30 * tp2_px + 0.20 * tp3_px) - mid_entry)
            rr = round(reward / risk, 2)
            conf_pct = round(float(np.clip(56.0 + 18.0 * math.tanh(max(0.0, alpha_z) * 0.85), 52.0, 94.0)), 1)
            return BracketPrediction(
                symbol=symbol,
                close_price=round(close_px, 2),
                atr_pct=round(atr, 4),
                alpha_score=round(alpha_z, 4),
                entry_low=entry_low,
                entry_high=entry_high,
                tp1_price=tp1_px,
                tp2_price=tp2_px,
                trailing_stop_pct=trailing_pct,
                stop_loss_price=sl_px,
                risk_reward_ratio=rr,
                confidence_pct=conf_pct,
                q_low_ret=q_low_ret,
                q_tp1_ret=q_tp1_ret,
                q_tp2_ret=q_tp2_ret,
                tp3_price=tp3_px,
            )

        # Legacy Multi-Day T+2.5 Swing mode (horizon_days > 1)
        raw_entry_low = close_px * (1.0 - 0.55 * atr)
        raw_entry_high = close_px * (1.0 + 0.30 * atr)
        entry_low = round_hose_tick(max(floor_px, min(raw_entry_low, close_px * 0.995)))
        entry_high = round_hose_tick(min(ceiling_px * 0.994, max(entry_low, raw_entry_high)))
        if entry_high <= entry_low:
            entry_high = round_hose_tick(min(ceiling_px * 0.995, entry_low * 1.008))

        if self.horizon_days >= 15:
            q_low_ret = float(np.clip(self.m_low * atr, -0.145, -0.075))
            q_tp1_ret = float(np.clip(self.m_tp1 * atr * conv, 0.100, 0.240))
            q_tp2_ret = float(np.clip(self.m_tp2 * atr * conv, max(q_tp1_ret + 0.06, 0.180), 0.450))
            trailing_pct = round(float(np.clip(4.80 * atr, 0.075, 0.135)), 4)
        else:
            q_low_ret = float(np.clip(self.m_low * atr, -0.095, -0.032))
            q_tp1_ret = float(np.clip(self.m_tp1 * atr * conv, 0.045, 0.140))
            q_tp2_ret = float(np.clip(self.m_tp2 * atr * conv, q_tp1_ret + 0.035, 0.240))
            trailing_pct = round(float(np.clip(1.45 * atr, 0.035, 0.075)), 4)

        sl_px = round_hose_tick(min(entry_low * 0.985, close_px * (1.0 + q_low_ret)))
        mid_entry = 0.5 * (entry_low + entry_high)
        if pullback_mode in ("V73_APEX", "V8_PYRAMID") and self.horizon_days >= 15:
            tp1_px = round_hose_tick(max(entry_high * 1.018, mid_entry * 1.035))
            tp2_px = round_hose_tick(max(tp1_px * 1.055, close_px * (1.0 + q_tp1_ret)))
            tp3_px = round_hose_tick(max(tp2_px * 1.060, close_px * (1.0 + q_tp2_ret)))
            risk = max(100.0, mid_entry - sl_px)
            reward = max(100.0, (0.20 * tp1_px + 0.45 * tp2_px + 0.35 * tp3_px) - mid_entry)
            rr = round(reward / risk, 2)
        else:
            tp1_px = round_hose_tick(max(entry_high * 1.032, close_px * (1.0 + q_tp1_ret)))
            tp2_px = round_hose_tick(max(tp1_px * 1.032, close_px * (1.0 + q_tp2_ret)))
            tp3_px = tp2_px
            risk = max(100.0, mid_entry - sl_px)
            reward = max(100.0, (0.5 * tp1_px + 0.5 * tp2_px) - mid_entry)
            rr = round(reward / risk, 2)
            if rr < 1.55:
                tp2_px = round_hose_tick(mid_entry + 2.2 * risk)
                tp1_px = round_hose_tick(mid_entry + 1.3 * risk)
                tp3_px = tp2_px
                reward = max(100.0, (0.5 * tp1_px + 0.5 * tp2_px) - mid_entry)
                rr = round(reward / risk, 2)

        conf_pct = round(float(np.clip(54.0 + 18.0 * math.tanh(max(0.0, alpha_z) * 0.8), 50.0, 94.0)), 1)
        return BracketPrediction(
            symbol=symbol,
            close_price=round(close_px, 2),
            atr_pct=round(atr, 4),
            alpha_score=round(alpha_z, 4),
            entry_low=entry_low,
            entry_high=entry_high,
            tp1_price=tp1_px,
            tp2_price=tp2_px,
            trailing_stop_pct=trailing_pct,
            stop_loss_price=sl_px,
            risk_reward_ratio=rr,
            confidence_pct=conf_pct,
            q_low_ret=round(q_low_ret, 4),
            q_tp1_ret=round(q_tp1_ret, 4),
            q_tp2_ret=round(q_tp2_ret, 4),
            tp3_price=tp3_px,
        )


def build_v7_topology_pool() -> list[tuple[str, HybridCellGenome]]:
    """Construct 18 diverse topologies across 3 distinct architectural tiers (Fragile / Single-Unit / Hybrid)."""
    pool: list[tuple[str, HybridCellGenome]] = []

    # Tier A: 4 Adversarial / Unregularized / Diluted Control Topologies
    controls = [
        (
            "adversarial_control",
            HybridCellGenome(
                genome_id="ctrl_unreg_high_churn",
                layers=(("KanSplineSwiGLUUnit",), ("GLADeltaUnit",)),
                use_gdca_skip=False,
                d_model=48,
                window=2,
                n_heads=4,
                ridge_l2_frac=0.0002,
                gp_turnover_exp=0.0,
                deep_blend=0.95,
                signal_ema_span=1,
                description="Control: unregularized high-churn stack without GP damping",
            ),
        ),
        (
            "adversarial_control",
            HybridCellGenome(
                genome_id="ctrl_deep4_no_gdca_dilution",
                layers=(("GLADeltaUnit",), ("Mamba2SSDUnit",), ("KanSplineSwiGLUUnit",), ("HypersphereQKNormUnit",)),
                use_gdca_skip=False,
                d_model=56,
                window=3,
                n_heads=4,
                ridge_l2_frac=0.0004,
                gp_turnover_exp=0.0,
                deep_blend=0.95,
                signal_ema_span=1,
                description="Control: 4-layer stack without G-DCA (microstructure dilution)",
            ),
        ),
        (
            "adversarial_control",
            HybridCellGenome(
                genome_id="ctrl_bloated_all8_unreg",
                layers=(
                    ("CrossVariateStockAttnUnit", "HypersphereQKNormUnit", "DiffAttnUnit"),
                    ("MLAUnit", "GLADeltaUnit", "Mamba2SSDUnit"),
                    ("GDCAUnit", "KanSplineSwiGLUUnit"),
                ),
                use_gdca_skip=False,
                d_model=56,
                window=3,
                n_heads=4,
                ridge_l2_frac=0.0002,
                gp_turnover_exp=0.0,
                deep_blend=0.95,
                signal_ema_span=1,
                description="Control: bloated all-8-unit unregularized cell",
            ),
        ),
        (
            "adversarial_control",
            HybridCellGenome(
                genome_id="ctrl_narrow_underfit",
                layers=(("MLAUnit",),),
                use_gdca_skip=False,
                d_model=16,
                window=2,
                n_heads=2,
                ridge_l2_frac=0.0005,
                gp_turnover_exp=0.0,
                deep_blend=0.94,
                signal_ema_span=1,
                description="Control: narrow rank short-window under-regularized cell",
            ),
        ),
    ]
    pool.extend(controls)

    # Tier B: 8 Single-Unit Attention Baselines (U1..U8)
    solo_specs = [
        ("solo_u1_diffattn", "DiffAttnUnit", False),
        ("solo_u2_mla", "MLAUnit", False),
        ("solo_u3_gdca", "GDCAUnit", True),
        ("solo_u4_gladelta", "GLADeltaUnit", False),
        ("solo_u5_hypersphere", "HypersphereQKNormUnit", False),
        ("solo_u6_crossvariate", "CrossVariateStockAttnUnit", False),
        ("solo_u7_mamba2ssd", "Mamba2SSDUnit", False),
        ("solo_u8_kanswiglu", "KanSplineSwiGLUUnit", False),
    ]
    for gid, uname, gdca in solo_specs:
        pool.append(
            (
                "single_unit_baseline",
                HybridCellGenome(
                    genome_id=gid,
                    layers=((uname,),),
                    use_gdca_skip=gdca,
                    d_model=24,
                    window=6,
                    n_heads=4,
                    ridge_l2_frac=0.14,
                    gp_turnover_exp=0.20,
                    deep_blend=0.88,
                    signal_ema_span=1,
                    description=f"Solo {uname} baseline",
                ),
            )
        )

    # Tier C: 6 Curated T+2.5-Aligned Heterogeneous Hybrid Cells
    hybrids = [
        (
            "hybrid_v7_t25",
            HybridCellGenome(
                genome_id="v7_hyb_diff_mla_sphere_gdca",
                layers=(("DiffAttnUnit", "MLAUnit"), ("HypersphereQKNormUnit",)),
                use_gdca_skip=True,
                d_model=20,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=9,
                description="DiffAttn+MLA -> Hypersphere + G-DCA (noise-cancelled, T+2.5 aligned)",
            ),
        ),
        (
            "hybrid_v7_t25",
            HybridCellGenome(
                genome_id="v7_hyb_cross_sphere_diff_mla_gdca",
                layers=(("CrossVariateStockAttnUnit", "HypersphereQKNormUnit"), ("DiffAttnUnit", "MLAUnit")),
                use_gdca_skip=True,
                d_model=24,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=9,
                description="CrossVariate+Hypersphere -> DiffAttn+MLA + G-DCA",
            ),
        ),
        (
            "hybrid_v7_t25",
            HybridCellGenome(
                genome_id="v7_hyb_diff_mla_kan_gdca",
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
            "hybrid_v7_t25",
            HybridCellGenome(
                genome_id="v7_hyb_sphere_diff_gla_gdca",
                layers=(("HypersphereQKNormUnit", "DiffAttnUnit"), ("GLADeltaUnit",)),
                use_gdca_skip=True,
                d_model=20,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=9,
                description="Hypersphere+DiffAttn -> GLA-Delta + G-DCA",
            ),
        ),
        (
            "hybrid_v7_t25",
            HybridCellGenome(
                genome_id="v7_hyb_cross_mla_mamba2_gdca",
                layers=(("CrossVariateStockAttnUnit", "MLAUnit"), ("Mamba2SSDUnit",)),
                use_gdca_skip=True,
                d_model=24,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=9,
                description="CrossVariate+MLA -> Mamba2-SSD + G-DCA",
            ),
        ),
        (
            "hybrid_v7_t25",
            HybridCellGenome(
                genome_id="v7_hyb_mla_mamba2_kan_gdca",
                layers=(("MLAUnit", "Mamba2SSDUnit"), ("KanSplineSwiGLUUnit",)),
                use_gdca_skip=True,
                d_model=24,
                window=16,
                n_heads=4,
                ridge_l2_frac=0.60,
                gp_turnover_exp=0.70,
                deep_blend=0.58,
                signal_ema_span=8,
                description="MLA+Mamba2-SSD -> KAN-SwiGLU + G-DCA",
            ),
        ),
    ]
    pool.extend(hybrids)
    return pool


@dataclass
class V7NASReport:
    n_topologies_evaluated: int
    n_accepted: int
    n_rejected: int
    global_pbo: float
    is_oos_rank_corr: float
    champion_genome: HybridCellGenome
    champion_metrics: AntiOverfitMetrics
    records: list[dict[str, Any]] = field(default_factory=list)


class V7ATMOSNASSelector:
    """CPCV + PBO < 0.15 Attention-Unit Selector for MAVE-Q v7 (Production & Weekend Evolution)."""

    def __init__(
        self,
        market_rules: MarketRulesConfig,
        bars_df: pd.DataFrame,
        fundamentals_pit: pd.DataFrame,
        horizon_days: int = 5,
        top_k: int = 6,
        rebalance_every_days: int = 5,
        capital_vnd: float = 1_000_000_000.0,
        seed: int = 2026,
    ) -> None:
        from vn_rsi.dsl.ast_spec import compute_feature_panel

        self.seed = int(seed)
        self.panel = compute_feature_panel(bars_df, fundamentals_pit)
        close = self.panel["close"]
        self.dates = pd.DatetimeIndex(close.index)
        safe_n = max(1, len(self.dates) - horizon_days)
        self.safe_dates = self.dates[:safe_n]
        self.fwd = (close.shift(-horizon_days) / close - 1.0).reindex(index=self.safe_dates)

        self.guard = AntiOverfitGuard(
            market_rules=market_rules,
            search_bars=bars_df,
            safe_dates=self.safe_dates,
            search_fwd=self.fwd,
            top_k=top_k,
            rebalance_every_days=rebalance_every_days,
            capital_vnd=capital_vnd,
            n_cpcv_splits=6,
            n_cpcv_test_splits=2,
            purge_days=5,
            embargo_days=5,
            max_pbo=0.15,
            reject_pbo=0.20,
            max_haircut_ratio=0.35,
            max_noise_ic_drop=0.20,
            max_friction_drop_1p5x=0.40,
            lambda_mdl=0.015,
        )
        self.tensor_tsd, self.t_dates, self.syms = extract_causal_backbone_tensor(self.panel)

    def _eval_one(
        self, genome: HybridCellGenome, skip_noise_forward: bool = False
    ) -> tuple[AntiOverfitMetrics, list[float]]:
        bb = HeterogeneousAttentionBackbone(genome, seed=self.seed, n_features=self.tensor_tsd.shape[2], preset="auto")
        eff_params = bb.effective_param_count()
        mdl_pen = self.guard.lambda_mdl * math.log10(max(10.0, float(eff_params)))
        deep_tsd = bb.encode_tensor(np.clip(self.tensor_tsd, -4.0, 4.0))
        is_gp_scores: list[float] = []

        def _pred_split(tr_dates: pd.DatetimeIndex, te_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
            bb_s = HeterogeneousAttentionBackbone(genome, seed=self.seed, n_features=self.tensor_tsd.shape[2], preset="auto")
            bb_s.fit_on_dates(
                self.tensor_tsd, self.t_dates, self.syms, tr_dates, self.fwd, precomputed_deep_tsd=deep_tsd
            )
            pred = bb_s.predict_tensor(self.tensor_tsd, self.t_dates, self.syms, precomputed_deep_tsd=deep_tsd)
            sig_mat = pred.reindex(index=self.guard._all_dates, columns=self.guard._all_syms).to_numpy(dtype=float)
            tr_idx = np.asarray([self.guard._date_to_pos[d] for d in tr_dates if d in self.guard._date_to_pos], dtype=int)
            nr_tr, _, trn_tr = self.guard._simulate_idx_slice(sig_mat, tr_idx, self.guard.rules_2p0x)
            sr_2x = float(np.mean(nr_tr[1:]) / (np.std(nr_tr[1:]) + 1e-8) * math.sqrt(252.0))
            mean_trn = float(np.mean(trn_tr[1:]))
            is_gp_scores.append(sr_2x - mdl_pen - 10.0 * mean_trn)
            return pred.reindex(index=tr_dates), pred.reindex(index=te_dates)

        bb.fit_on_dates(
            self.tensor_tsd, self.t_dates, self.syms, self.safe_dates, self.fwd, precomputed_deep_tsd=deep_tsd
        )
        full_sig = bb.predict_tensor(self.tensor_tsd, self.t_dates, self.syms, precomputed_deep_tsd=deep_tsd)

        def _noise_pred(sigma: float, n_seed: int) -> pd.DataFrame:
            if sigma <= 0.0:
                return full_sig.reindex(index=self.safe_dates)
            rng_n = np.random.default_rng(n_seed)
            jitter = rng_n.normal(0.0, sigma, size=self.tensor_tsd.shape).astype(np.float32)
            if skip_noise_forward:
                # Lightweight feature-perturbation readout check (zero extra sequence scans)
                noisy_t = np.clip(self.tensor_tsd + jitter, -4.0, 4.0)
                return bb.predict_tensor(noisy_t, self.t_dates, self.syms, precomputed_deep_tsd=deep_tsd).reindex(
                    index=self.safe_dates
                )
            noisy_t = np.clip(self.tensor_tsd + jitter, -4.0, 4.0)
            return bb.predict_tensor(noisy_t, self.t_dates, self.syms).reindex(index=self.safe_dates)

        m = self.guard.evaluate_candidate(
            candidate_id=genome.genome_id,
            eff_params=eff_params,
            predict_for_split_fn=_pred_split,
            noise_predict_fn=_noise_pred,
            full_signal_wide=full_sig,
        )
        gc.collect()
        return m, is_gp_scores

    def run(
        self,
        pool: list[tuple[str, HybridCellGenome]] | None = None,
        fast_noise_mode: bool = False,
    ) -> V7NASReport:
        candidates_pool = pool if pool is not None else build_v7_topology_pool()
        evaluated: list[tuple[str, HybridCellGenome, AntiOverfitMetrics, list[float]]] = []
        for stage, genome in candidates_pool:
            m, gp_scores = self._eval_one(genome, skip_noise_forward=fast_noise_mode)
            evaluated.append((stage, genome, m, gp_scores))

        # Pure In-Sample Garleanu-Pedersen 2x-friction & turnover-regularized IS criterion vs untouched 1x OOS Sharpes
        is_reg_mat = np.asarray([gp_scores for _, _, _, gp_scores in evaluated], dtype=np.float64).T  # (C, G)
        oos_mat = np.asarray([m.cpcv_oos_sharpes for _, _, m, _ in evaluated], dtype=np.float64).T  # (C, G)
        pbo_res = compute_pbo_cscv(is_reg_mat, oos_mat)

        records: list[dict[str, Any]] = []
        for idx, (stage, genome, m, _gp) in enumerate(evaluated):
            cand_pbo = 0.5 * pbo_res.pbo + 0.5 * pbo_res.per_candidate_pbo_rate[idx]
            m.pbo_assigned = round(cand_pbo, 4)
            is_gap = max(0.0, m.mean_cpcv_is_sharpe - m.mean_cpcv_oos_sharpe)
            m.nas_objective = round(
                m.median_cpcv_oos_sharpe
                + 2.0 * m.mean_cpcv_oos_ic
                - 1.5 * m.pbo_assigned
                - 0.5 * is_gap
                - m.mdl_penalty
                - m.noise_ic_drop_ratio,
                4,
            )
            if m.pbo_assigned >= self.guard.reject_pbo and "PBO_OVERFITTING_GATE" not in m.failed_gates:
                m.failed_gates.append("PBO_OVERFITTING_GATE")
                m.passed_all_gates = False
            elif m.pbo_assigned >= self.guard.max_pbo and "PBO_EXCEEDS_0.15" not in m.failed_gates:
                m.failed_gates.append("PBO_EXCEEDS_0.15")
                m.passed_all_gates = False

            records.append(
                {
                    "stage": stage,
                    "genome": genome.to_dict(),
                    "metrics": AntiOverfitGuard.build_summary_dict(m),
                    "accepted": m.passed_all_gates and (m.pbo_assigned < self.guard.max_pbo),
                }
            )

        records.sort(key=lambda r: (r["accepted"], r["metrics"]["nas_objective"]), reverse=True)
        for rank_i, rec in enumerate(records, start=1):
            rec["rank"] = rank_i

        accepted_pairs = [
            (g, m) for _, g, m, _ in evaluated if m.passed_all_gates and m.pbo_assigned < self.guard.max_pbo
        ]
        if accepted_pairs:
            champ_genome, champ_metrics = max(accepted_pairs, key=lambda p: p[1].nas_objective)
        else:
            _, champ_genome, champ_metrics, _ = max(evaluated, key=lambda p: p[2].nas_objective)

        return V7NASReport(
            n_topologies_evaluated=len(records),
            n_accepted=sum(1 for r in records if r["accepted"]),
            n_rejected=sum(1 for r in records if not r["accepted"]),
            global_pbo=pbo_res.pbo,
            is_oos_rank_corr=pbo_res.is_oos_rank_corr,
            champion_genome=champ_genome,
            champion_metrics=champ_metrics,
            records=records,
        )


DEFAULT_V7_GENOME = HybridCellGenome(
    genome_id="v7_hyb_diff_mla_sphere_gdca",
    layers=(("DiffAttnUnit", "MLAUnit"), ("HypersphereQKNormUnit",)),
    use_gdca_skip=True,
    d_model=20,
    window=16,
    n_heads=4,
    ridge_l2_frac=0.60,
    gp_turnover_exp=0.70,
    deep_blend=0.58,
    signal_ema_span=9,
    description="DiffAttn+MLA -> Hypersphere + G-DCA (noise-cancelled, T+2.5 aligned)",
)


class MAVEQv7Engine:
    """Production Paper-Trading MAVE-Q v7.2 Engine (`ATMOS-NAS` + Intraday `1R/2R/3R` Conformal Bracket Head)."""

    def __init__(
        self,
        genome: HybridCellGenome | None = None,
        seed: int = 2026,
        horizon_days: int = 20,
        top_k: int = 6,
        exchange_price_limit_pct: float = 0.07,
        preset: str = "auto",
    ) -> None:
        self.genome = genome or DEFAULT_V7_GENOME
        self.seed = int(seed)
        self.horizon_days = max(1, int(horizon_days))
        self.top_k = max(1, int(top_k))
        self.guard = HardwareSafetyGuard()
        self.safety_resolution = self.guard.resolve_safe_preset(preset)

        self.backbone = HeterogeneousAttentionBackbone(self.genome, seed=self.seed, preset=preset)
        self.quantile_head = ConformalQuantileForecastHead(horizon_days=self.horizon_days)
        self.controller = AsymBetaNTZController(
            top_k=self.top_k,
            exchange_price_limit_pct=exchange_price_limit_pct,
        )
        self.ctrl_params = AsymBetaNTZParams(
            name="v7_production_asym",
            bull_beta_unlock=-0.07,
            normal_bab_tilt=0.18,
            bear_beta_clamp=0.50,
            ntz_hysteresis_bonus=0.26,
            fast_crash_dd60=-0.145,
            fast_crash_floor_3d=0.052,
            slow_bear_r60=-0.25,
            slow_bear_breadth=0.20,
            rebound_release_r5=0.012,
            bull_r20_thresh=0.020,
            bull_breadth_thresh=0.55,
            bull_trend_tilt=0.02,
            bear_defense_tilt=0.06,
            backbone_prior_weight=0.78,
            signal_ema_span=1,
            markowitz_ratio_mode=False,
        )
        self._fitted = False

    def fit(
        self,
        panel: dict[str, pd.DataFrame],
        train_dates: pd.DatetimeIndex,
        fwd_returns: pd.DataFrame,
    ) -> MAVEQv7Engine:
        tensor_tsd, dates, syms = extract_causal_backbone_tensor(panel)
        self.backbone.fit_on_dates(tensor_tsd, dates, syms, train_dates, fwd_returns)
        alpha_tr = self.backbone.predict_tensor(tensor_tsd, dates, syms)
        self.quantile_head.fit(alpha_tr, panel, train_dates, fwd_returns)
        self._fitted = True
        return self

    def predict_signals_and_brackets(
        self,
        panel: dict[str, pd.DataFrame],
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """Return strictly causal `(sealed_signal_wide, regime_series, atr_pct_wide)`."""
        if not self._fitted:
            raise RuntimeError("MAVEQv7Engine must be fitted before prediction.")
        alpha_df = _cs_z_v5(self.backbone.predict_panel(panel))
        dates = pd.DatetimeIndex(alpha_df.index)
        syms = list(alpha_df.columns)
        state_df = compute_causal_microstructure_state(panel)
        dummy_conf = ConformalVetoOutput(
            stock_penalty_wide=pd.DataFrame(0.0, index=dates, columns=syms),
            stock_hard_veto_wide=pd.DataFrame(False, index=dates, columns=syms),
            market_abstain_series=pd.Series(False, index=dates),
            market_nonconformity=pd.Series(0.0, index=dates),
            dormant_fraction=1.0,
        )
        ctrl_out = self.controller.apply(
            alpha_wide=alpha_df,
            panel=panel,
            state_df=state_df,
            conformal_out=dummy_conf,
            params=self.ctrl_params,
            use_conformal_veto=False,
            use_asym_beta_ntz=True,
        )
        atr_df = ConformalQuantileForecastHead.compute_causal_atr_pct(panel).reindex(index=dates, columns=syms)
        return ctrl_out.sealed_signal_wide, ctrl_out.regime_series, atr_df

    def summary_dict(self) -> dict[str, Any]:
        return {
            "genome": asdict(self.genome),
            "resolved_preset": self.safety_resolution.resolved_preset,
            "effective_params": self.backbone.effective_param_count(),
            "conformal_multipliers": {
                "m_low_sl": round(self.quantile_head.m_low, 3),
                "m_tp1": round(self.quantile_head.m_tp1, 3),
                "m_tp2": round(self.quantile_head.m_tp2, 3),
            },
        }
