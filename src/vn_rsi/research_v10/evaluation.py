"""Honest evaluation toolkit for MAVE-Q v10: performance stats, Deflated Sharpe, CSCV-PBO, walk-forward."""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

_N = NormalDist()
EULER_GAMMA = 0.5772156649


def _period_returns(nav_with_base: pd.Series, rule: str) -> pd.Series:
    """Period returns of a NAV whose first point is the 1.0 base placed before trading starts."""
    ends = nav_with_base.iloc[1:].resample(rule).last().dropna()
    prev = ends.shift(1)
    prev.iloc[0] = float(nav_with_base.iloc[0])
    return ends / prev - 1.0


def perf_stats(nav: pd.Series, initial_capital_vnd: float = 100_000.0) -> dict[str, Any]:
    nav = nav.dropna()
    if len(nav) < 5:
        return {"error": "too_short"}
    # NAV series is assumed to start from 1.0 *before* its first observation
    base = pd.Series([1.0], index=[nav.index[0] - pd.Timedelta(days=1)])
    nav = pd.concat([base, nav])
    daily = nav.pct_change().dropna()
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-9)
    final = float(nav.iloc[-1])
    cagr = final ** (1.0 / years) - 1.0 if final > 0 else -1.0
    dd = nav / nav.cummax() - 1.0
    sd = float(daily.std(ddof=1))
    sharpe = float(daily.mean()) / sd * math.sqrt(252.0) if sd > 1e-12 else 0.0
    downside = daily[daily < 0]
    dsd = float(np.sqrt((downside**2).mean())) if len(downside) else 0.0
    sortino = float(daily.mean()) / dsd * math.sqrt(252.0) if dsd > 1e-12 else 0.0
    monthly = _period_returns(nav, "ME")
    yearly = _period_returns(nav, "YE")
    mdd = float(dd.min())
    return {
        "final_multiple": round(final, 4),
        "final_nav_vnd_from_100k": round(final * initial_capital_vnd, 0),
        "cagr": round(cagr, 4),
        "max_drawdown": round(mdd, 4),
        "net_sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(cagr / abs(mdd), 3) if mdd < -1e-9 else 0.0,
        "monthly_mean": round(float(monthly.mean()), 4),
        "monthly_median": round(float(monthly.median()), 4),
        "best_month": round(float(monthly.max()), 4),
        "worst_month": round(float(monthly.min()), 4),
        "pct_months_ge_20pct": round(float((monthly >= 0.20).mean()), 4),
        "pct_months_negative": round(float((monthly < 0).mean()), 4),
        "n_months": int(len(monthly)),
        "yearly_returns": {str(k.year): round(float(v), 4) for k, v in yearly.items()},
        "years_ge_10x": int((yearly >= 9.0).sum()),
        "skew": round(float(daily.skew()), 3),
        "kurtosis": round(float(daily.kurt() + 3.0), 3),
        "n_days": int(len(daily)),
    }


def deflated_sharpe_ratio(daily_ret: pd.Series, trial_sharpes_daily: list[float]) -> dict[str, float]:
    """Bailey & López de Prado (2014) DSR: P(true SR > expected max SR of N unskilled trials)."""
    r = daily_ret.dropna().to_numpy(dtype=float)
    t_len = len(r)
    sd = float(np.std(r, ddof=1))
    if t_len < 30 or sd <= 1e-12:
        return {"dsr": 0.0, "sr0_daily": 0.0, "sr_daily": 0.0}
    sr = float(np.mean(r)) / sd
    n_trials = max(2, len(trial_sharpes_daily))
    v = float(np.var(trial_sharpes_daily, ddof=1)) if len(trial_sharpes_daily) > 1 else 0.0
    sr0 = math.sqrt(max(v, 1e-12)) * (
        (1.0 - EULER_GAMMA) * _N.inv_cdf(1.0 - 1.0 / n_trials)
        + EULER_GAMMA * _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    )
    skew = float(pd.Series(r).skew())
    kurt = float(pd.Series(r).kurt() + 3.0)
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr))
    z = (sr - sr0) * math.sqrt(t_len - 1) / denom
    return {"dsr": round(_N.cdf(z), 4), "sr0_daily": round(sr0, 5), "sr_daily": round(sr, 5), "n_trials": n_trials}


def cscv_pbo(returns: dict[str, pd.Series], n_blocks: int = 8) -> dict[str, Any]:
    """Combinatorially-Symmetric CV Probability of Backtest Overfitting (Bailey et al. 2017)."""
    ids = list(returns)
    mat = pd.concat([returns[k] for k in ids], axis=1).fillna(0.0).to_numpy()
    blocks = np.array_split(np.arange(mat.shape[0]), n_blocks)
    logits: list[float] = []
    for is_blocks in itertools.combinations(range(n_blocks), n_blocks // 2):
        is_idx = np.concatenate([blocks[b] for b in is_blocks])
        oos_idx = np.concatenate([blocks[b] for b in range(n_blocks) if b not in is_blocks])

        def sr(m: np.ndarray) -> np.ndarray:
            sd = m.std(axis=0, ddof=1)
            return np.where(sd > 1e-12, m.mean(axis=0) / np.maximum(sd, 1e-12), 0.0)

        is_sr = sr(mat[is_idx])
        oos_sr = sr(mat[oos_idx])
        best = int(np.argmax(is_sr))
        rank = float((oos_sr <= oos_sr[best]).sum()) / (len(ids) + 1.0)
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(math.log(rank / (1.0 - rank)))
    pbo = float(np.mean([lg <= 0.0 for lg in logits]))
    return {"pbo": round(pbo, 4), "n_splits": len(logits), "n_configs": len(ids), "median_logit": round(float(np.median(logits)), 3)}


def growth_objective(nav: pd.Series, dd_limit: float = 0.35, penalty: float = 3.0) -> float:
    """Log-growth per year minus a hinge penalty when max drawdown breaches ``dd_limit``."""
    nav = nav.dropna()
    if len(nav) < 60:
        return -1e9
    years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-9)
    lg = math.log(max(float(nav.iloc[-1] / nav.iloc[0]), 1e-12)) / years
    mdd = float((nav / nav.cummax() - 1.0).min())
    return lg - penalty * max(0.0, -mdd - dd_limit)


def _sharpe_objective(nav: pd.Series, dd_limit: float = 0.35, penalty: float = 3.0) -> float:
    r = nav.pct_change().dropna()
    if len(r) < 60 or float(r.std()) <= 1e-12:
        return -1e9
    mdd = float((nav / nav.cummax() - 1.0).min())
    return float(r.mean() / r.std() * math.sqrt(252.0)) - penalty * max(0.0, -mdd - dd_limit)


def walk_forward_selection(
    daily_returns: dict[str, pd.Series],
    *,
    first_test_year: int = 2022,
    train_start: str = "2020-01-01",
    dd_limit: float = 0.35,
    selector: str = "growth",
    top_n: int = 5,
) -> dict[str, Any]:
    """Anchored yearly walk-forward meta-selection using only past data.

    ``selector``: ``growth`` (best log-growth with DD hinge), ``sharpe`` (best Sharpe with DD hinge) or
    ``ensemble`` (equal-weight daily mix of the ``top_n`` configs ranked by the Sharpe objective).
    """
    ids = list(daily_returns)
    mat = pd.concat([daily_returns[k] for k in ids], axis=1, keys=ids).fillna(0.0)
    years = sorted({d.year for d in mat.index if d.year >= first_test_year})
    oos_parts: list[pd.Series] = []
    picks: list[dict[str, Any]] = []
    for y in years:
        train = mat[(mat.index >= pd.Timestamp(train_start)) & (mat.index < pd.Timestamp(f"{y}-01-01"))]
        test = mat[(mat.index >= pd.Timestamp(f"{y}-01-01")) & (mat.index <= pd.Timestamp(f"{y}-12-31"))]
        if train.empty or test.empty:
            continue
        obj = _sharpe_objective if selector in ("sharpe", "ensemble") else growth_objective
        scores = {k: obj((1.0 + train[k]).cumprod(), dd_limit=dd_limit) for k in ids}
        ranked = sorted(scores, key=lambda k: scores[k], reverse=True)
        chosen = ranked[:top_n] if selector == "ensemble" else ranked[:1]
        seg = test[chosen].mean(axis=1)
        oos_parts.append(seg)
        picks.append(
            {
                "year": y,
                "selected": " + ".join(chosen) if len(chosen) <= 2 else f"top{len(chosen)} ensemble ({chosen[0]}, ...)",
                "members": chosen,
                "train_score": round(scores[chosen[0]], 4),
                "oos_return": round(float((1.0 + seg).prod() - 1.0), 4),
            }
        )
    oos = pd.concat(oos_parts) if oos_parts else pd.Series(dtype=float)
    nav = (1.0 + oos).cumprod()
    return {"selector": selector, "picks": picks, "oos_nav": nav, "oos_stats": perf_stats(nav) if len(nav) > 5 else {}}
