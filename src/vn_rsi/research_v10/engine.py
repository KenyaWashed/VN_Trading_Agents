"""Drawdown-constrained growth controller + causal execution engine for MAVE-Q v10.

Contribution #2 – *Re-arming soft Grossman–Zhou controller (RS-GZ)*:

    exposure_t = min(L, sigma* / sigma_book_t) * clip( (W_t - F_t) / (D * W_t), m_min, 1 )
    F_t        = (1 - D) * max_{t-H < s <= t} W_s

The exact Grossman–Zhou floor uses the all-time maximum and, in discrete time with fat tails, it
"locks" the portfolio in cash forever after a gap through the floor (we observe this empirically).
Using a rolling-``H`` maximum re-arms the floor after a regime change, and the participation floor
``m_min`` keeps a small exposure so the book can recover. ``L`` caps gross leverage (leverage
financing is charged at ``fund_rate``). All quantities at time ``t`` are computed from data up to
the close of ``t-1``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.research_v10.panel import PricePanel


@dataclass(frozen=True)
class RiskDial:
    target_vol: float = 0.50
    lev_cap: float = 1.0
    dd_budget: float = 1.0  # 1.0 disables the floor
    min_participation: float = 0.25
    floor_window: int = 252
    rebalance_band: float = 0.10  # L1 no-trade band on drifted vs target weights
    fund_rate: float = 0.10  # yearly financing cost on gross exposure above 1.0

    @property
    def dial_id(self) -> str:
        d = "noDD" if self.dd_budget >= 1.0 else f"D{int(self.dd_budget * 100)}"
        return f"tv{self.target_vol:g}_L{self.lev_cap:g}_{d}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BacktestResult:
    nav: pd.Series
    exposure: pd.Series
    daily_ret: pd.Series
    turnover: float
    cost_paid: float
    trades: int
    meta: dict[str, Any] = field(default_factory=dict)


def run_backtest(
    panel: PricePanel,
    weights: np.ndarray,
    dial: RiskDial,
    covs: np.ndarray,
    *,
    start: str = "2020-01-01",
    end: str | None = None,
) -> BacktestResult:
    """Causal daily simulation (decide at close ``t-1``, fill at open ``t``)."""
    t0 = max(1, panel.index_of(start))
    t1 = len(panel.dates) if end is None else panel.index_of(end, side="right")
    n = panel.n_assets
    cost = panel.one_way_cost
    nav = 1.0
    hist: deque[float] = deque(maxlen=max(1, dial.floor_window))
    hist.append(nav)
    w_hold = np.zeros(n)
    navs: list[float] = []
    expos: list[float] = []
    rets: list[float] = []
    turnover_total = 0.0
    cost_total = 0.0
    trades = 0
    for t in range(t0, t1):
        wr = weights[t - 1]
        if wr.sum() > 1e-12:
            pv = float(np.sqrt(max(float(wr @ covs[t - 1] @ wr), 1e-10)))
            scale = min(dial.lev_cap, dial.target_vol / pv) if pv > 1e-6 else 0.0
        else:
            scale = 0.0
        if dial.dd_budget < 1.0:
            peak = max(hist)
            floor = (1.0 - dial.dd_budget) * peak
            gz = (nav - floor) / (dial.dd_budget * nav)
            gz = float(np.clip(gz, dial.min_participation, 1.0))
        else:
            gz = 1.0
        target = wr * scale * gz
        # Overnight leg accrues to holdings carried from yesterday
        ret_on = float(w_hold @ panel.r_on[t])
        w_drift = w_hold * (1.0 + panel.r_on[t]) / max(1e-9, 1.0 + ret_on)
        if np.abs(target - w_drift).sum() > dial.rebalance_band or (target.sum() < 1e-9 < w_drift.sum()):
            trade = np.abs(target - w_drift)
            tc = float(trade @ cost)
            turnover_total += float(trade.sum())
            trades += int((trade > 1e-6).sum())
            w_new = target
        else:
            tc = 0.0
            w_new = w_drift
        ret_id = float(w_new @ panel.r_id[t])
        fin = max(0.0, float(w_new.sum()) - 1.0) * dial.fund_rate / 252.0
        day = (1.0 + ret_on) * (1.0 + ret_id) - 1.0 - tc - fin
        nav = max(nav * (1.0 + day), 1e-12)
        cost_total += tc
        hist.append(nav)
        w_hold = w_new * (1.0 + panel.r_id[t]) / max(1e-9, 1.0 + ret_id)
        navs.append(nav)
        expos.append(float(w_new.sum()))
        rets.append(day)
    idx = panel.dates[t0:t1]
    return BacktestResult(
        nav=pd.Series(navs, index=idx),
        exposure=pd.Series(expos, index=idx),
        daily_ret=pd.Series(rets, index=idx),
        turnover=turnover_total,
        cost_paid=cost_total,
        trades=trades,
    )
