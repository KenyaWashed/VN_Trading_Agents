"""Growth–Drawdown Feasibility Certificate (MAVE-Q v10 research contribution #1).

Classical result (Grossman & Zhou 1993; Cvitanić & Karatzas 1995): for a log-optimal investor in a
continuous-time market with an instantaneous Sharpe ratio ``S`` who must never lose more than a
fraction ``D`` of the running wealth maximum (``W_t >= (1-D) * max_{s<=t} W_s``), the maximal
long-run growth rate of wealth is

    g*(S, D) = D * S^2 / 2        (continuously compounded, excess of the risk-free rate)

and without the constraint it is the Kelly rate ``S^2 / 2``. Inverting gives the *minimum* Sharpe
needed to reach a gross growth multiple ``G`` per year under drawdown budget ``D``:

    S_req(G, D) = sqrt( 2 ln G / D ).

This turns an investor's wish ("+20%/month, 10x/year, shallow losses") into a falsifiable,
strategy-independent statement that can be checked against the best *achievable* Sharpe of any
causal strategy on the data, and against unattainable hindsight oracles.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.research_v10.panel import PricePanel


def required_sharpe(growth_multiple_per_year: float, max_drawdown: float) -> float:
    """Minimum annualised Sharpe to sustain ``growth_multiple_per_year`` with DD budget ``max_drawdown``."""
    if growth_multiple_per_year <= 1.0:
        return 0.0
    d = min(max(max_drawdown, 1e-6), 1.0)
    return math.sqrt(2.0 * math.log(growth_multiple_per_year) / d)


def max_growth_multiple(sharpe: float, max_drawdown: float) -> float:
    """Best achievable yearly growth multiple ``exp(D * S^2 / 2)`` (Grossman–Zhou bound)."""
    d = min(max(max_drawdown, 0.0), 1.0)
    return math.exp(d * sharpe * sharpe / 2.0)


def probability_drawdown_exceeds(kelly_fraction: float, depth: float) -> float:
    """P(wealth ever falls to ``(1-depth)`` x current level) for a fractional-Kelly bettor.

    For a GBM bettor at fraction ``c`` of full Kelly, ``P = (1-depth)^(2/c - 1)`` (classical result).
    At full Kelly (``c=1``) the chance of ever halving is 50%.
    """
    c = max(kelly_fraction, 1e-9)
    return float((1.0 - depth) ** (2.0 / c - 1.0))


def hindsight_oracles(panel: PricePanel, start: str = "2020-01-01") -> dict[str, Any]:
    """Unattainable upper bounds: best single asset per calendar year, and perfect daily switching."""
    t0 = panel.index_of(start)
    dates = panel.dates[t0:]
    close = pd.DataFrame(panel.close[t0:], index=dates, columns=panel.symbols)
    yearly = close.resample("YE").last()
    first = close.iloc[[0]]
    yearly = pd.concat([first, yearly])
    yr_ret = yearly.pct_change().iloc[1:]
    best_asset_per_year = {
        str(idx.year): {"symbol": str(row.idxmax()), "multiple": round(float(1.0 + row.max()), 3)}
        for idx, row in yr_ret.iterrows()
    }
    bh_full = (close.iloc[-1] / close.apply(lambda s: s[s > 0].iloc[0])).sort_values(ascending=False)
    # Perfect-foresight daily best asset (long-only, 0 costs): a physically impossible ceiling.
    r = panel.r_cc[t0:]
    daily_best = np.maximum(r.max(axis=1), 0.0)
    oracle_log = np.log1p(daily_best)
    years = (dates[-1] - dates[0]).days / 365.25
    oracle_yearly_mult = float(math.exp(oracle_log.sum() / max(years, 1e-9)))
    return {
        "best_single_asset_each_year": best_asset_per_year,
        "buy_and_hold_full_period_top5": {str(k): round(float(v), 2) for k, v in bh_full.head(5).items()},
        "perfect_daily_foresight_yearly_multiple": oracle_yearly_mult,
        "note": "Oracles use future information and are NOT achievable; they bound what data could ever give.",
    }


def feasibility_certificate(
    *,
    achieved_sharpe: float,
    achieved_cagr: float,
    achieved_mdd: float,
    target_monthly_return: float = 0.20,
    target_yearly_multiple: float = 10.0,
    dd_budgets: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50),
) -> dict[str, Any]:
    g_month = (1.0 + target_monthly_return) ** 12
    rows = []
    for d in dd_budgets:
        rows.append(
            {
                "dd_budget": d,
                "required_sharpe_20pct_month": round(required_sharpe(g_month, d), 3),
                "required_sharpe_10x_year": round(required_sharpe(target_yearly_multiple, d), 3),
                "max_yearly_multiple_at_achieved_sharpe": round(max_growth_multiple(achieved_sharpe, d), 3),
            }
        )
    feasible = achieved_sharpe >= required_sharpe(target_yearly_multiple, 0.5)
    return {
        "target_monthly_return": target_monthly_return,
        "target_monthly_as_yearly_multiple": round(g_month, 3),
        "target_yearly_multiple": target_yearly_multiple,
        "achieved_net_sharpe": round(achieved_sharpe, 3),
        "achieved_cagr": round(achieved_cagr, 4),
        "achieved_max_drawdown": round(achieved_mdd, 4),
        "frontier": rows,
        "target_feasible_with_dd_50pct": bool(feasible),
        "p_halving_at_full_kelly": probability_drawdown_exceeds(1.0, 0.5),
        "p_halving_at_half_kelly": round(probability_drawdown_exceeds(0.5, 0.5), 4),
    }
