"""5-Layer Anti-Overfitting Guard: Combinatorial Purged CV (CPCV), PBO (Bailey et al. 2017),
IS->OOS Sharpe Haircut, Input Noise Jitter (sigma=0.10), Friction Stress (1.5x/2.0x), & Rademacher/MDL Penalty.

Strictly operates inside the `search` zone — never reads `validation` or `sealed_test`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from vn_rsi.data.market_rules import MarketRulesConfig
from vn_rsi.eval.metrics import compute_portfolio_metrics, compute_rank_ic_series
from vn_rsi.models.maveq_v5_chronos import scale_market_rules_friction
from vn_rsi.sandbox.simulator import VNPortfolioSimulator


@dataclass(frozen=True)
class CPCVSplit:
    """One Combinatorial Purged Cross-Validation split with purge & embargo gaps."""

    split_id: int
    test_blocks: tuple[int, ...]
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    test_segments: list[pd.DatetimeIndex]
    purged_count: int
    embargoed_count: int


class CombinatorialPurgedCV:
    """Combinatorial Purged Cross-Validation (Lopez de Prado, 2018).

    Partitions `dates` into `n_splits` contiguous chronological blocks and generates all
    C(n_splits, n_test_splits) combinations (default C(6,2) = 15 splits), applying strict
    `purge_days` before each test block and `embargo_days` after each test block.
    """

    def __init__(
        self,
        n_splits: int = 6,
        n_test_splits: int = 2,
        purge_days: int = 5,
        embargo_days: int = 5,
    ) -> None:
        if n_splits < 3:
            raise ValueError("n_splits must be >= 3")
        if not (1 <= n_test_splits < n_splits):
            raise ValueError("n_test_splits must satisfy 1 <= n_test_splits < n_splits")
        self.n_splits = int(n_splits)
        self.n_test_splits = int(n_test_splits)
        self.purge_days = max(0, int(purge_days))
        self.embargo_days = max(0, int(embargo_days))

    def split(self, dates: pd.DatetimeIndex) -> list[CPCVSplit]:
        ordered = pd.DatetimeIndex(sorted(pd.DatetimeIndex(dates).unique()))
        n = len(ordered)
        if n < self.n_splits * 10:
            raise ValueError(f"Insufficient dates ({n}) for {self.n_splits} CPCV blocks.")

        # Partition indices into n_splits contiguous blocks
        raw_bounds = np.linspace(0, n, self.n_splits + 1, dtype=int)
        block_ranges: list[tuple[int, int]] = [(int(raw_bounds[i]), int(raw_bounds[i + 1])) for i in range(self.n_splits)]

        splits: list[CPCVSplit] = []
        for split_id, test_combo in enumerate(itertools.combinations(range(self.n_splits), self.n_test_splits)):
            test_mask = np.zeros(n, dtype=bool)
            purge_mask = np.zeros(n, dtype=bool)
            embargo_mask = np.zeros(n, dtype=bool)

            for b_idx in test_combo:
                b_start, b_end = block_ranges[b_idx]
                test_mask[b_start:b_end] = True
                p_start = max(0, b_start - self.purge_days)
                if p_start < b_start:
                    purge_mask[p_start:b_start] = True
                e_end = min(n, b_end + self.embargo_days)
                if b_end < e_end:
                    embargo_mask[b_end:e_end] = True

            # Only count purged/embargoed bars that are NOT themselves part of another test block
            eff_purged = purge_mask & (~test_mask)
            eff_embargoed = embargo_mask & (~test_mask) & (~eff_purged)
            train_mask = (~test_mask) & (~eff_purged) & (~eff_embargoed)

            # Group contiguous test blocks into separate segments so simulator resets cleanly across gaps
            segments: list[pd.DatetimeIndex] = []
            merged_ranges: list[tuple[int, int]] = []
            for b_idx in sorted(test_combo):
                s_i, e_i = block_ranges[b_idx]
                if merged_ranges and s_i == merged_ranges[-1][1]:
                    merged_ranges[-1] = (merged_ranges[-1][0], e_i)
                else:
                    merged_ranges.append((s_i, e_i))
            for s_i, e_i in merged_ranges:
                segments.append(ordered[s_i:e_i])

            splits.append(
                CPCVSplit(
                    split_id=split_id,
                    test_blocks=tuple(test_combo),
                    train_dates=ordered[train_mask],
                    test_dates=ordered[test_mask],
                    test_segments=segments,
                    purged_count=int(np.sum(eff_purged)),
                    embargoed_count=int(np.sum(eff_embargoed)),
                )
            )
        return splits


@dataclass
class PBOResult:
    """Probability of Backtest Overfitting (Bailey et al., 2017) across CSCV/CPCV paths."""

    pbo: float
    logits: list[float]
    median_logit: float
    mean_oos_relative_rank: float
    is_oos_rank_corr: float
    n_splits: int
    n_candidates: int
    per_candidate_pbo_rate: list[float] = field(default_factory=list)


def compute_pbo_cscv(is_scores: np.ndarray, oos_scores: np.ndarray) -> PBOResult:
    """Compute Probability of Backtest Overfitting (PBO) from (C_splits, G_candidates) score matrices.

    For each CPCV path c:
    1. Pick IS winner g* = argmax_g IS[c, g].
    2. Compute relative OOS rank omega_c = rank(OOS[c, g*]) / (G + 1) in (0, 1).
    3. Compute logit lambda_c = ln(omega_c / (1 - omega_c)).
    PBO = fraction of paths with lambda_c < 0 (i.e. IS winner drops below OOS median!).
    """
    is_mat = np.asarray(is_scores, dtype=np.float64)
    oos_mat = np.asarray(oos_scores, dtype=np.float64)
    if is_mat.shape != oos_mat.shape or is_mat.ndim != 2:
        raise ValueError(f"Expected identical 2D shapes for is_scores and oos_scores, got {is_mat.shape} vs {oos_mat.shape}")

    c_cnt, g_cnt = is_mat.shape
    if c_cnt == 0 or g_cnt < 2:
        return PBOResult(
            pbo=0.0,
            logits=[0.0] * c_cnt,
            median_logit=0.0,
            mean_oos_relative_rank=0.5,
            is_oos_rank_corr=0.0,
            n_splits=c_cnt,
            n_candidates=g_cnt,
            per_candidate_pbo_rate=[0.0] * g_cnt,
        )

    logits: list[float] = []
    rel_ranks: list[float] = []
    corrs: list[float] = []

    for c in range(c_cnt):
        is_row = np.nan_to_num(is_mat[c], nan=-1e9)
        oos_row = np.nan_to_num(oos_mat[c], nan=-1e9)
        best_g = int(np.argmax(is_row))
        ranks = stats.rankdata(oos_row, method="average")
        omega = float(np.clip(ranks[best_g] / float(g_cnt + 1), 1e-4, 1.0 - 1e-4))
        lam = float(math.log(omega / (1.0 - omega)))
        logits.append(lam)
        rel_ranks.append(omega)
        if np.std(is_row) > 1e-12 and np.std(oos_row) > 1e-12:
            rc = float(stats.spearmanr(is_row, oos_row).statistic)
            if math.isfinite(rc):
                corrs.append(rc)

    # Per-candidate empirical below-median rate on OOS across splits
    per_cand_below: list[float] = []
    for g in range(g_cnt):
        below_cnt = 0
        for c in range(c_cnt):
            oos_row = np.nan_to_num(oos_mat[c], nan=-1e9)
            med = float(np.median(oos_row))
            if oos_row[g] < med:
                below_cnt += 1
        per_cand_below.append(round(float(below_cnt) / float(c_cnt), 4))

    pbo_val = float(np.mean(np.asarray(logits) < 0.0))
    return PBOResult(
        pbo=round(pbo_val, 4),
        logits=[round(x, 4) for x in logits],
        median_logit=round(float(np.median(logits)), 4),
        mean_oos_relative_rank=round(float(np.mean(rel_ranks)), 4),
        is_oos_rank_corr=round(float(np.mean(corrs)) if corrs else 0.0, 4),
        n_splits=c_cnt,
        n_candidates=g_cnt,
        per_candidate_pbo_rate=per_cand_below,
    )


@dataclass
class AntiOverfitMetrics:
    candidate_id: str
    eff_params: int
    cpcv_is_sharpes: list[float]
    cpcv_oos_sharpes: list[float]
    cpcv_oos_ics: list[float]
    mean_cpcv_is_sharpe: float
    median_cpcv_oos_sharpe: float
    mean_cpcv_oos_sharpe: float
    mean_cpcv_oos_ic: float
    haircut_ratio: float
    noise_base_ic: float
    noise_perturbed_ic: float
    noise_ic_drop_ratio: float
    base_search_sharpe: float
    shock_1p5x_sharpe: float
    shock_2p0x_sharpe: float
    friction_drop_1p5x: float
    friction_drop_2p0x: float
    mdl_penalty: float
    pbo_assigned: float = 0.0
    nas_objective: float = 0.0
    passed_all_gates: bool = True
    failed_gates: list[str] = field(default_factory=list)


class AntiOverfitGuard:
    """5-Layer Anti-Overfitting Evaluator strictly inside the `search` zone."""

    def __init__(
        self,
        market_rules: MarketRulesConfig,
        search_bars: pd.DataFrame,
        safe_dates: pd.DatetimeIndex,
        search_fwd: pd.DataFrame,
        top_k: int = 6,
        rebalance_every_days: int = 3,
        capital_vnd: float = 1_000_000_000.0,
        n_cpcv_splits: int = 6,
        n_cpcv_test_splits: int = 2,
        purge_days: int = 5,
        embargo_days: int = 5,
        max_pbo: float = 0.15,
        reject_pbo: float = 0.20,
        max_haircut_ratio: float = 0.35,
        max_noise_ic_drop: float = 0.20,
        max_friction_drop_1p5x: float = 0.40,
        lambda_mdl: float = 0.035,
    ) -> None:
        self.market_rules = market_rules
        self.search_bars = search_bars.copy()
        self.safe_dates = pd.DatetimeIndex(sorted(safe_dates))
        self.search_fwd = search_fwd
        self.top_k = top_k
        self.rebalance_every_days = rebalance_every_days
        self.capital_vnd = capital_vnd

        self.cpcv = CombinatorialPurgedCV(
            n_splits=n_cpcv_splits,
            n_test_splits=n_cpcv_test_splits,
            purge_days=purge_days,
            embargo_days=embargo_days,
        )
        self.splits = self.cpcv.split(self.safe_dates)

        self.max_pbo = float(max_pbo)
        self.reject_pbo = float(reject_pbo)
        self.max_haircut_ratio = float(max_haircut_ratio)
        self.max_noise_ic_drop = float(max_noise_ic_drop)
        self.max_friction_drop_1p5x = float(max_friction_drop_1p5x)
        self.lambda_mdl = float(lambda_mdl)

        self.base_rules = market_rules
        self.rules_1p5x = scale_market_rules_friction(market_rules, 1.5)
        self.rules_2p0x = scale_market_rules_friction(market_rules, 2.0)

        self.base_sim = VNPortfolioSimulator(
            market_rules=market_rules,
            top_k=top_k,
            rebalance_every_days=rebalance_every_days,
            capital_vnd=capital_vnd,
        )
        self.shock_1p5_sim = VNPortfolioSimulator(
            market_rules=self.rules_1p5x,
            top_k=top_k,
            rebalance_every_days=rebalance_every_days,
            capital_vnd=capital_vnd,
        )
        self.shock_2p0_sim = VNPortfolioSimulator(
            market_rules=self.rules_2p0x,
            top_k=top_k,
            rebalance_every_days=rebalance_every_days,
            capital_vnd=capital_vnd,
        )

        # Pre-pivot market matrices ONCE on search_bars for 20x faster exact T+2.5 simulation across 15 CPCV splits
        df_s = self.search_bars.sort_values(["date", "symbol"])
        self._all_dates = pd.DatetimeIndex(np.sort(df_s["date"].unique()))
        self._all_syms = sorted(df_s["symbol"].unique().tolist())
        self._date_to_pos = {d: i for i, d in enumerate(self._all_dates)}
        self._close_w = df_s.pivot(index="date", columns="symbol", values="close").reindex(index=self._all_dates, columns=self._all_syms).ffill()
        self._adv_w = (
            df_s.pivot(index="date", columns="symbol", values="turnover_vnd")
            .reindex(index=self._all_dates, columns=self._all_syms)
            .rolling(20, min_periods=1)
            .mean()
            .fillna(1e9)
        )
        self._halt_mat = df_s.pivot(index="date", columns="symbol", values="is_halted").reindex(index=self._all_dates, columns=self._all_syms).fillna(True).to_numpy(dtype=bool)
        self._delist_mat = df_s.pivot(index="date", columns="symbol", values="is_delisted").reindex(index=self._all_dates, columns=self._all_syms).fillna(False).to_numpy(dtype=bool)
        self._ceil_mat = df_s.pivot(index="date", columns="symbol", values="hit_ceiling").reindex(index=self._all_dates, columns=self._all_syms).fillna(False).to_numpy(dtype=bool)
        self._floor_mat = df_s.pivot(index="date", columns="symbol", values="hit_floor").reindex(index=self._all_dates, columns=self._all_syms).fillna(False).to_numpy(dtype=bool)
        self._close_mat = self._close_w.to_numpy(dtype=float)
        ex_map = df_s.drop_duplicates("symbol").set_index("symbol")["exchange"].to_dict()
        self._ex_list = [str(ex_map.get(s, "HOSE")) for s in self._all_syms]

    def _simulate_idx_slice(
        self,
        sig_full_mat: np.ndarray,
        row_indices: np.ndarray,
        rules: MarketRulesConfig,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact vectorized-matrix mirror of `VNPortfolioSimulator.simulate` on `row_indices` (0-pivot overhead!)."""
        n_days = len(row_indices)
        n_syms = len(self._all_syms)
        if n_days < 3 or n_syms == 0:
            empty = np.zeros(0, dtype=float)
            return empty, empty, empty

        close_sub = self._close_mat[row_indices]
        ret_mat = np.zeros_like(close_sub, dtype=float)
        ret_mat[1:] = np.where(close_sub[:-1] > 0.0, close_sub[1:] / close_sub[:-1] - 1.0, 0.0)
        ret_mat = np.nan_to_num(ret_mat, nan=0.0, posinf=0.0, neginf=0.0)

        adv_mat = self._adv_w.to_numpy(dtype=float)[row_indices]
        halt_mat = self._halt_mat[row_indices]
        delist_mat = self._delist_mat[row_indices]
        ceil_mat = self._ceil_mat[row_indices]
        floor_mat = self._floor_mat[row_indices]
        sig_mat = sig_full_mat[row_indices]

        weights = np.zeros(n_syms, dtype=float)
        last_buy_day = np.full(n_syms, -999, dtype=int)
        gross_rets = np.zeros(n_days, dtype=float)
        net_rets = np.zeros(n_days, dtype=float)
        turnovers = np.zeros(n_days, dtype=float)

        min_hold = rules.settlement.min_holding_bars_eod
        max_adv_part = rules.illiquidity_impact.max_adv_participation
        floor_blk = rules.illiquidity_impact.floor_sell_blocked
        ceil_blk = rules.illiquidity_impact.ceiling_buy_blocked
        comm_bps = rules.transaction_costs.broker_commission_bps
        sell_tax_bps = rules.transaction_costs.sell_tax_bps
        buy_tax_bps = rules.transaction_costs.buy_tax_bps
        impact_coeff = rules.illiquidity_impact.impact_coeff_bps
        half_spread_arr = np.asarray(
            [rules.illiquidity_impact.base_half_spread_bps.get(ex.upper(), 30.0) for ex in self._ex_list],
            dtype=float,
        )
        lot_arr = np.asarray([rules.exchanges[ex.upper()].lot_size for ex in self._ex_list], dtype=float)
        nav = self.capital_vnd

        for t in range(1, n_days):
            r_vec = ret_mat[t]
            newly_delisted = delist_mat[t] & (~delist_mat[t - 1]) & (weights > 0)
            r_effective = np.where(newly_delisted, -0.15, r_vec)
            day_gross = float(np.dot(weights, r_effective))
            gross_rets[t] = day_gross

            denom = 1.0 + day_gross
            if denom > 1e-6:
                weights = weights * (1.0 + r_effective) / denom
            nav = max(1e6, nav * (1.0 + day_gross))
            weights[delist_mat[t]] = 0.0

            if (t - 1) % self.rebalance_every_days != 0:
                net_rets[t] = day_gross
                continue

            scores = sig_mat[t - 1]
            valid_candidates = np.where(np.isfinite(scores) & (~halt_mat[t]) & (~delist_mat[t]))[0]
            target_w = np.zeros(n_syms, dtype=float)
            if len(valid_candidates) > 0:
                order = valid_candidates[np.argsort(scores[valid_candidates])[::-1]]
                chosen = order[: min(self.top_k, len(order))]
                raw_target = 1.0 / max(1, len(chosen))
                for idx in chosen:
                    px = max(close_sub[t, idx], 100.0)
                    max_notional = max_adv_part * adv_mat[t, idx]
                    desired_notional = min(raw_target * nav, max_notional)
                    lot = lot_arr[idx]
                    lot_shares = int(math.floor(max(0.0, desired_notional / px) / lot) * lot)
                    target_w[idx] = min(raw_target, (lot_shares * px) / nav)

            exec_w = weights.copy()
            day_cost_drag = 0.0
            day_turnover = 0.0

            for i in range(n_syms):
                if target_w[i] < exec_w[i] - 1e-5:
                    if (t - last_buy_day[i]) < min_hold:
                        continue
                    if halt_mat[t, i] or (floor_blk and floor_mat[t, i]):
                        continue
                    sell_delta = exec_w[i] - target_w[i]
                    notional = sell_delta * nav
                    safe_adv = max(adv_mat[t, i], 1e6)
                    part = min(max(notional, 0.0) / safe_adv, 1.0)
                    cost_bps = comm_bps + sell_tax_bps + half_spread_arr[i] + impact_coeff * math.sqrt(part)
                    day_cost_drag += sell_delta * (cost_bps / 10_000.0)
                    day_turnover += sell_delta
                    exec_w[i] = target_w[i]

            cash_available = max(0.0, 1.0 - float(np.sum(exec_w)))
            buy_indices = [i for i in range(n_syms) if target_w[i] > exec_w[i] + 1e-5]
            total_desired_buy = sum(target_w[i] - exec_w[i] for i in buy_indices)
            scale = min(1.0, cash_available / total_desired_buy) if total_desired_buy > 1e-8 else 0.0

            for i in buy_indices:
                if scale <= 0.0:
                    break
                if halt_mat[t, i] or (ceil_blk and ceil_mat[t, i]):
                    continue
                buy_delta = (target_w[i] - exec_w[i]) * scale
                if buy_delta <= 1e-5:
                    continue
                notional = buy_delta * nav
                safe_adv = max(adv_mat[t, i], 1e6)
                part = min(max(notional, 0.0) / safe_adv, 1.0)
                cost_bps = comm_bps + buy_tax_bps + half_spread_arr[i] + impact_coeff * math.sqrt(part)
                day_cost_drag += buy_delta * (cost_bps / 10_000.0)
                day_turnover += buy_delta
                exec_w[i] += buy_delta
                last_buy_day[i] = t

            weights = exec_w
            turnovers[t] = day_turnover
            net_rets[t] = day_gross - day_cost_drag
            nav = max(1e6, nav * (1.0 - day_cost_drag))

        return net_rets, gross_rets, turnovers

    def _eval_segments_sharpe_ic(
        self,
        sim: VNPortfolioSimulator,
        sig_wide: pd.DataFrame,
        segments: list[pd.DatetimeIndex],
    ) -> tuple[float, float]:
        sig_full_mat = sig_wide.reindex(index=self._all_dates, columns=self._all_syms).to_numpy(dtype=float)
        rules = sim.market_rules
        net_parts: list[np.ndarray] = []
        gross_parts: list[np.ndarray] = []
        turn_parts: list[np.ndarray] = []
        ic_parts: list[pd.Series] = []
        for seg in segments:
            if len(seg) < 5:
                continue
            row_idx = np.asarray([self._date_to_pos[d] for d in seg if d in self._date_to_pos], dtype=int)
            if len(row_idx) < 5:
                continue
            n_r, g_r, t_r = self._simulate_idx_slice(sig_full_mat, row_idx, rules)
            if len(n_r) > 1:
                net_parts.append(n_r[1:])
                gross_parts.append(g_r[1:])
                turn_parts.append(t_r[1:])
            ic_seg = compute_rank_ic_series(sig_wide.reindex(index=seg), self.search_fwd.reindex(index=seg))
            if len(ic_seg) > 0:
                ic_parts.append(ic_seg)
        if not net_parts:
            return 0.0, 0.0
        all_net = pd.Series(np.concatenate(net_parts))
        all_gross = pd.Series(np.concatenate(gross_parts))
        all_turn = pd.Series(np.concatenate(turn_parts))
        all_ic = pd.concat(ic_parts) if ic_parts else pd.Series(dtype=float)
        m = compute_portfolio_metrics(all_net, all_gross, all_turn, all_ic, n_trials=1)
        return float(m["net_sharpe"]), float(m["rank_ic"])

    def evaluate_candidate(
        self,
        candidate_id: str,
        eff_params: int,
        predict_for_split_fn: Callable[[pd.DatetimeIndex, pd.DatetimeIndex], tuple[pd.DataFrame, pd.DataFrame]],
        noise_predict_fn: Callable[[float, int], pd.DataFrame] | None = None,
        full_signal_wide: pd.DataFrame | None = None,
    ) -> AntiOverfitMetrics:
        """Evaluate one candidate strictly inside `search` across all 15 CPCV splits, noise, & friction gates.

        `predict_for_split_fn(train_dates, test_dates)` returns `(is_signal_wide, oos_signal_wide)`
        where the model is fit strictly on `train_dates` (zero test leakage!).
        `noise_predict_fn(sigma, seed)` returns predicted signal on `safe_dates` under Gaussian jitter.
        """
        is_sharpes: list[float] = []
        oos_sharpes: list[float] = []
        oos_ics: list[float] = []

        for sp in self.splits:
            is_sig, oos_sig = predict_for_split_fn(sp.train_dates, sp.test_dates)
            is_sr, _ = self._eval_segments_sharpe_ic(self.base_sim, is_sig, [sp.train_dates])
            oos_sr, oos_ic = self._eval_segments_sharpe_ic(self.base_sim, oos_sig, sp.test_segments)
            is_sharpes.append(round(is_sr, 4))
            oos_sharpes.append(round(oos_sr, 4))
            oos_ics.append(round(oos_ic, 5))

        mean_is_sr = float(np.mean(is_sharpes))
        med_oos_sr = float(np.median(oos_sharpes))
        mean_oos_sr = float(np.mean(oos_sharpes))
        mean_oos_ic = float(np.mean(oos_ics))
        haircut = max(0.0, mean_is_sr - mean_oos_sr) / max(abs(mean_is_sr), 0.25)

        # Input noise jitter test (sigma = 0.10 across 3 deterministic seeds)
        if noise_predict_fn is not None:
            clean_sig = noise_predict_fn(0.0, 0)
            base_ic_s = compute_rank_ic_series(clean_sig.reindex(index=self.safe_dates), self.search_fwd)
            base_ic = float(base_ic_s.mean()) if len(base_ic_s) else mean_oos_ic
            noisy_ics: list[float] = []
            for ns in (101, 202, 303):
                n_sig = noise_predict_fn(0.10, ns)
                nic_s = compute_rank_ic_series(n_sig.reindex(index=self.safe_dates), self.search_fwd)
                noisy_ics.append(float(nic_s.mean()) if len(nic_s) else 0.0)
            pert_ic = float(np.mean(noisy_ics))
            noise_drop = max(0.0, base_ic - pert_ic) / max(abs(base_ic), 1e-4)
        else:
            base_ic = mean_oos_ic
            pert_ic = mean_oos_ic
            noise_drop = 0.0

        # Friction stress test (1.5x and 2.0x) on full search signal (or stitched OOS signal)
        eval_sig = full_signal_wide
        if eval_sig is None:
            _, eval_sig = predict_for_split_fn(self.safe_dates, self.safe_dates)

        base_sr_full, _ = self._eval_segments_sharpe_ic(self.base_sim, eval_sig, [self.safe_dates])
        sr_1p5x, _ = self._eval_segments_sharpe_ic(self.shock_1p5_sim, eval_sig, [self.safe_dates])
        sr_2p0x, _ = self._eval_segments_sharpe_ic(self.shock_2p0_sim, eval_sig, [self.safe_dates])

        drop_1p5x = max(0.0, base_sr_full - sr_1p5x) / max(abs(base_sr_full), 0.20)
        drop_2p0x = max(0.0, base_sr_full - sr_2p0x) / max(abs(base_sr_full), 0.20)

        mdl_pen = self.lambda_mdl * math.log10(max(10.0, float(eff_params)))

        failed: list[str] = []
        if haircut > self.max_haircut_ratio:
            failed.append("IS_OOS_HAIRCUT_EXCEEDED")
        if noise_drop > self.max_noise_ic_drop:
            failed.append("INPUT_NOISE_FRAGILITY")
        if (base_sr_full > 0.05 and drop_1p5x > self.max_friction_drop_1p5x) or sr_1p5x <= 0.0:
            failed.append("FRICTION_SHOCK_1P5X_COLLAPSE")
        if med_oos_sr <= 0.0 or mean_oos_ic <= 0.0:
            failed.append("NON_POSITIVE_CPCV_OOS")

        return AntiOverfitMetrics(
            candidate_id=candidate_id,
            eff_params=int(eff_params),
            cpcv_is_sharpes=is_sharpes,
            cpcv_oos_sharpes=oos_sharpes,
            cpcv_oos_ics=oos_ics,
            mean_cpcv_is_sharpe=round(mean_is_sr, 4),
            median_cpcv_oos_sharpe=round(med_oos_sr, 4),
            mean_cpcv_oos_sharpe=round(mean_oos_sr, 4),
            mean_cpcv_oos_ic=round(mean_oos_ic, 5),
            haircut_ratio=round(haircut, 4),
            noise_base_ic=round(base_ic, 5),
            noise_perturbed_ic=round(pert_ic, 5),
            noise_ic_drop_ratio=round(noise_drop, 4),
            base_search_sharpe=round(base_sr_full, 4),
            shock_1p5x_sharpe=round(sr_1p5x, 4),
            shock_2p0x_sharpe=round(sr_2p0x, 4),
            friction_drop_1p5x=round(drop_1p5x, 4),
            friction_drop_2p0x=round(drop_2p0x, 4),
            mdl_penalty=round(mdl_pen, 4),
            passed_all_gates=(len(failed) == 0),
            failed_gates=failed,
        )

    def finalize_pbo_and_objective(self, candidates: list[AntiOverfitMetrics]) -> tuple[PBOResult, list[AntiOverfitMetrics]]:
        """Compute CSCV/CPCV PBO across all evaluated candidates and assign J_NAS objective."""
        if not candidates:
            return compute_pbo_cscv(np.zeros((1, 1)), np.zeros((1, 1))), []

        is_mat = np.asarray([c.cpcv_is_sharpes for c in candidates], dtype=np.float64).T  # (C, G)
        oos_mat = np.asarray([c.cpcv_oos_sharpes for c in candidates], dtype=np.float64).T  # (C, G)
        pbo_res = compute_pbo_cscv(is_mat, oos_mat)

        for idx, cand in enumerate(candidates):
            # Per-candidate effective PBO combines global CSCV PBO & candidate's own below-median OOS rate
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
            if cand.pbo_assigned >= self.reject_pbo and "PBO_OVERFITTING_GATE" not in cand.failed_gates:
                cand.failed_gates.append("PBO_OVERFITTING_GATE")
                cand.passed_all_gates = False

        return pbo_res, candidates

    @staticmethod
    def build_summary_dict(m: AntiOverfitMetrics) -> dict[str, Any]:
        return {
            "candidate_id": m.candidate_id,
            "eff_params": m.eff_params,
            "mean_cpcv_is_sharpe": m.mean_cpcv_is_sharpe,
            "median_cpcv_oos_sharpe": m.median_cpcv_oos_sharpe,
            "mean_cpcv_oos_sharpe": m.mean_cpcv_oos_sharpe,
            "mean_cpcv_oos_ic": m.mean_cpcv_oos_ic,
            "haircut_ratio": m.haircut_ratio,
            "noise_ic_drop_ratio": m.noise_ic_drop_ratio,
            "base_search_sharpe": m.base_search_sharpe,
            "shock_1p5x_sharpe": m.shock_1p5x_sharpe,
            "shock_2p0x_sharpe": m.shock_2p0x_sharpe,
            "friction_drop_1p5x": m.friction_drop_1p5x,
            "mdl_penalty": m.mdl_penalty,
            "pbo_assigned": m.pbo_assigned,
            "nas_objective": m.nas_objective,
            "passed_all_gates": m.passed_all_gates,
            "failed_gates": list(m.failed_gates),
        }
