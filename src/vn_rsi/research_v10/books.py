"""Causal portfolio "books" (target weights formed at the close of each session) for MAVE-Q v10.

Three a-priori (not tuned) signal families, all built from the same fixed multi-horizon lookback
ensemble ``(10, 20, 40, 80, 160)`` sessions to minimise researcher degrees of freedom:

* ``xs``     – cross-sectional risk-adjusted momentum, top-``k`` assets whose multi-horizon trend vote
               is positive, inverse-volatility weighted (concentrated, high-growth book).
* ``tsmom``  – diversified time-series momentum risk parity across every asset with positive vote.
* ``blend``  – 50/50 capital blend of ``xs`` and ``tsmom`` (growth + diversification).

Weights always sum to 1 when any asset qualifies (otherwise 0 = cash). Leverage and drawdown control
are applied later by :mod:`vn_rsi.research_v10.controller`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from vn_rsi.research_v10.panel import PricePanel

DEFAULT_LOOKBACKS: tuple[int, ...] = (10, 20, 40, 80, 160)


@dataclass(frozen=True)
class BookSpec:
    kind: str  # "xs" | "tsmom" | "blend"
    topk: int = 2
    rebalance: str = "weekly"  # "weekly" (Friday close) | "daily"
    vote_threshold: float = 0.2
    lookbacks: tuple[int, ...] = DEFAULT_LOOKBACKS

    @property
    def book_id(self) -> str:
        k = f"k{self.topk}" if self.kind != "tsmom" else "all"
        return f"{self.kind}_{k}_{self.rebalance[0]}"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _normalise_rows(w: pd.DataFrame) -> pd.DataFrame:
    s = w.sum(axis=1).replace(0.0, np.nan)
    return w.div(s, axis=0).fillna(0.0)


def trend_features(panel: PricePanel, lookbacks: tuple[int, ...] = DEFAULT_LOOKBACKS) -> dict[str, pd.DataFrame]:
    """Return causal ``vote`` in [-1, 1], risk-adjusted momentum ``ram`` and EWMA ``vol`` (annualised)."""
    close = pd.DataFrame(panel.close, index=panel.dates, columns=panel.symbols)
    rcc = pd.DataFrame(panel.r_cc, index=panel.dates, columns=panel.symbols)
    vol = rcc.ewm(span=20, min_periods=20).std() * np.sqrt(252.0)
    vote = sum(np.sign(close / close.shift(lb) - 1.0).fillna(0.0) for lb in lookbacks) / len(lookbacks)
    ram = sum(
        (close / close.shift(lb) - 1.0) / (vol * np.sqrt(lb / 252.0) + 1e-9) for lb in lookbacks
    ) / len(lookbacks)
    return {"vote": vote, "ram": ram, "vol": vol}


def build_book_weights(panel: PricePanel, spec: BookSpec) -> np.ndarray:
    """Target weights ``W[t]`` decided at the close of ``t`` (shape ``(T, N)``)."""
    f = trend_features(panel, spec.lookbacks)
    vote, ram, vol = f["vote"], f["ram"], f["vol"]
    valid = pd.DataFrame(panel.valid, index=panel.dates, columns=panel.symbols)
    inv_vol = 1.0 / vol.where(vol > 1e-6)

    def xs_book() -> pd.DataFrame:
        cand = ram.where((vote > spec.vote_threshold) & valid)
        sel = cand.rank(axis=1, ascending=False, method="first") <= spec.topk
        return _normalise_rows((inv_vol * vote.clip(lower=0.0)).where(sel).fillna(0.0))

    def ts_book() -> pd.DataFrame:
        return _normalise_rows((inv_vol * vote.clip(lower=0.0)).where(valid).fillna(0.0))

    if spec.kind == "xs":
        w = xs_book()
    elif spec.kind == "tsmom":
        w = ts_book()
    elif spec.kind == "blend":
        w = 0.5 * xs_book() + 0.5 * ts_book()
        w = _normalise_rows(w)
    else:
        raise ValueError(f"unknown book kind {spec.kind}")

    if spec.rebalance == "weekly":
        # Rebalance on the last session of each ISO week (Friday close, or Thursday on holidays).
        # The exchange calendar is public in advance, so this uses no price information.
        iso = w.index.isocalendar()
        week_id = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()
        last_of_week = np.ones(len(week_id), dtype=bool)
        last_of_week[:-1] = week_id[:-1] != week_id[1:]
        mask = np.repeat(last_of_week[:, None], w.shape[1], axis=1)
        w = w.where(mask, np.nan).ffill().fillna(0.0)
    return w.to_numpy(dtype=float)
