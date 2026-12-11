"""Causal price panel for MAVE-Q v10 research (`Feasibility-Aware Growth-Optimal Engine`).

All matrices are aligned on synchronized weekday sessions. Execution convention used everywhere in
v10: a decision formed from information up to the close of session ``t-1`` is executed at the open
of session ``t``; the overnight leg ``close_{t-1} -> open_t`` therefore accrues to the *previous*
holdings and the intraday leg ``open_t -> close_t`` to the *new* holdings (no look-ahead).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from vn_rsi.v8_multimarket.multimarket_feed import SPEC_BY_SYMBOL, MultiMarketBundle

EXTRA_SLIPPAGE_BPS = 2.0


@dataclass
class PricePanel:
    dates: pd.DatetimeIndex
    symbols: list[str]
    pools: list[str]
    close: np.ndarray  # (T, N) forward-filled close in VND
    open_: np.ndarray  # (T, N) open in VND (filled with close when missing)
    valid: np.ndarray  # (T, N) bool, True when the asset printed a real bar that session
    r_cc: np.ndarray  # close-to-close simple return (0 when not valid)
    r_on: np.ndarray  # overnight leg close_{t-1} -> open_t
    r_id: np.ndarray  # intraday leg open_t -> close_t
    one_way_cost: np.ndarray  # (N,) one-way cost rate incl. average sell tax + slippage
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def n_assets(self) -> int:
        return len(self.symbols)

    def subset(self, symbols: list[str]) -> PricePanel:
        idx = [self.symbols.index(s) for s in symbols]
        return PricePanel(
            dates=self.dates,
            symbols=[self.symbols[i] for i in idx],
            pools=[self.pools[i] for i in idx],
            close=self.close[:, idx],
            open_=self.open_[:, idx],
            valid=self.valid[:, idx],
            r_cc=self.r_cc[:, idx],
            r_on=self.r_on[:, idx],
            r_id=self.r_id[:, idx],
            one_way_cost=self.one_way_cost[idx],
            meta=dict(self.meta),
        )

    def index_of(self, date: str | pd.Timestamp, side: Literal["left", "right"] = "left") -> int:
        return int(self.dates.searchsorted(pd.Timestamp(date), side=side))


def build_price_panel(
    bundle: MultiMarketBundle,
    *,
    include_pools: tuple[str, ...] | None = None,
    min_history_days: int = 260,
) -> PricePanel:
    """Build the causal (T, N) panel from a :class:`MultiMarketBundle` (weekday sessions only)."""
    frames = []
    for sym, df in bundle.bars_by_symbol.items():
        spec = SPEC_BY_SYMBOL.get(sym)
        if spec is None:
            continue
        if include_pools is not None and spec.market_pool not in include_pools:
            continue
        if len(df) < min_history_days:
            continue
        sub = df[["date", "open_vnd", "close_vnd"]].copy()
        sub["date"] = pd.to_datetime(sub["date"]).dt.normalize()
        sub["symbol"] = sym
        frames.append(sub)
    if not frames:
        raise ValueError("No eligible symbols for v10 panel")
    long = pd.concat(frames, ignore_index=True)
    long = long[long["date"].dt.dayofweek < 5]
    close = long.pivot_table(index="date", columns="symbol", values="close_vnd").sort_index()
    open_ = long.pivot_table(index="date", columns="symbol", values="open_vnd").reindex_like(close)
    symbols = [str(c) for c in close.columns]
    valid = close.notna().to_numpy()
    c_ff = close.ffill()
    o_ff = open_.fillna(c_ff)
    prev = c_ff.shift(1)
    r_cc = (c_ff / prev - 1.0).where(close.notna()).fillna(0.0)
    r_on = (o_ff / prev - 1.0).where(close.notna()).fillna(0.0)
    r_id = (c_ff / o_ff - 1.0).where(close.notna()).fillna(0.0)
    # Clip pathological data glitches (e.g. unadjusted corporate actions) to +-60% per leg
    r_cc = r_cc.clip(-0.6, 0.6)
    r_on = r_on.clip(-0.6, 0.6)
    r_id = r_id.clip(-0.6, 0.6)
    pools = [SPEC_BY_SYMBOL[s].market_pool for s in symbols]
    cost = np.array(
        [
            (SPEC_BY_SYMBOL[s].one_way_cost_bps + 0.5 * SPEC_BY_SYMBOL[s].sell_tax_bps + EXTRA_SLIPPAGE_BPS)
            / 10_000.0
            for s in symbols
        ],
        dtype=float,
    )
    return PricePanel(
        dates=pd.DatetimeIndex(close.index),
        symbols=symbols,
        pools=pools,
        close=c_ff.to_numpy(dtype=float),
        open_=o_ff.to_numpy(dtype=float),
        valid=valid,
        r_cc=r_cc.to_numpy(dtype=float),
        r_on=r_on.to_numpy(dtype=float),
        r_id=r_id.to_numpy(dtype=float),
        one_way_cost=cost,
        meta={"is_synthetic": bundle.is_synthetic, "date_min": bundle.date_min, "date_max": bundle.date_max},
    )


def rolling_covariances(panel: PricePanel, window: int = 60) -> np.ndarray:
    """Annualised rolling covariance ``cov[t]`` estimated from returns strictly before ``t+1``.

    ``cov[t]`` uses returns ``t-window+1 .. t`` (all observable at the close of ``t``).
    """
    r = panel.r_cc
    t_len, n = r.shape
    covs = np.zeros((t_len, n, n), dtype=float)
    for t in range(window, t_len):
        covs[t] = np.cov(r[t - window + 1 : t + 1].T) * 252.0
    return covs
