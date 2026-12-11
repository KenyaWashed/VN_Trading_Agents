"""Production v8.2 live signal: self-contained (independent of the research package on purpose).

Momentum score per asset at the latest close ``t`` (all causal):
* trend vote  = mean(sign(C_t / C_{t-L} - 1)) for L in (10, 20, 40, 80, 160)
* risk-adj mom = mean((C_t / C_{t-L} - 1) / (vol_t * sqrt(L/252)))
* vol_t        = EWMA(20) std of daily returns, annualised
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from vn_rsi.v82_production.presets import ProductionPreset

LOOKBACKS: tuple[int, ...] = (10, 20, 40, 80, 160)


@dataclass
class AssetSignal:
    symbol: str
    vote: float
    risk_adj_mom: float
    vol_ann: float
    close_vnd: float
    in_concentrated_sleeve: bool
    target_weight: float


def compute_signal_frame(close_vnd: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """``close_vnd``: (dates x symbols) forward-filled closes. Returns vote / ram / vol frames."""
    rets = close_vnd.pct_change(fill_method=None).fillna(0.0).clip(-0.6, 0.6)
    vol = rets.ewm(span=20, min_periods=20).std() * np.sqrt(252.0)
    vote = sum(np.sign(close_vnd / close_vnd.shift(lb) - 1.0).fillna(0.0) for lb in LOOKBACKS) / len(LOOKBACKS)
    ram = sum(
        (close_vnd / close_vnd.shift(lb) - 1.0) / (vol * np.sqrt(lb / 252.0) + 1e-9) for lb in LOOKBACKS
    ) / len(LOOKBACKS)
    return {"vote": vote, "ram": ram, "vol": vol, "rets": rets}


def target_weights_row(
    vote: pd.Series,
    ram: pd.Series,
    vol: pd.Series,
    tradable: pd.Series,
    preset: ProductionPreset,
) -> pd.Series:
    """Unlevered target weights (sum 1 or 0) for one decision date."""
    ok = tradable & (vol > 1e-6) & vote.notna() & ram.notna()
    inv_vol = (1.0 / vol).where(ok, 0.0)
    pos_vote = vote.clip(lower=0.0).where(ok, 0.0)
    # Diversified trend sleeve
    ts = inv_vol * pos_vote
    ts = ts / ts.sum() if ts.sum() > 0 else ts * 0.0
    # Concentrated momentum sleeve
    cand = ram.where(ok & (vote > 0.2))
    top = cand.dropna().sort_values(ascending=False).index[: preset.topk]
    xs = (inv_vol * pos_vote).where(vote.index.isin(top), 0.0)
    xs = xs / xs.sum() if xs.sum() > 0 else xs * 0.0
    if xs.sum() <= 0 and ts.sum() <= 0:
        return vote * 0.0
    if xs.sum() <= 0:
        w = ts
    elif ts.sum() <= 0:
        w = xs
    else:
        w = preset.blend_xs_weight * xs + (1.0 - preset.blend_xs_weight) * ts
    # Concentration cap with iterative redistribution
    for _ in range(10):
        over = w > preset.max_weight_per_asset + 1e-12
        if not over.any():
            break
        excess = float((w[over] - preset.max_weight_per_asset).sum())
        w[over] = preset.max_weight_per_asset
        room = (~over) & (w > 0)
        if not room.any():
            break  # remaining excess stays in cash
        w[room] += excess * w[room] / w[room].sum()
    return w.fillna(0.0)
