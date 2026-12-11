"""MAVE-Q v10 Research: Feasibility-Aware Growth-Optimal Multi-Market Engine (`FAGO-v10`).

Research track (academic novelty), architecturally separate from Production ``v8.2``:

1. :mod:`feasibility` – Growth–Drawdown Feasibility Certificate (Grossman–Zhou bound inversion).
2. :mod:`books`       – a-priori multi-horizon momentum books (``xs`` / ``tsmom`` / ``blend``).
3. :mod:`engine`      – re-arming soft Grossman–Zhou controller + causal open-execution simulator.
4. :mod:`evaluation`  – Deflated Sharpe, CSCV-PBO, anchored walk-forward meta-selection.
"""

from vn_rsi.research_v10.books import (
    DEFAULT_LOOKBACKS,
    BookSpec,
    build_book_weights,
    trend_features,
)
from vn_rsi.research_v10.engine import BacktestResult, RiskDial, run_backtest
from vn_rsi.research_v10.evaluation import (
    cscv_pbo,
    deflated_sharpe_ratio,
    growth_objective,
    perf_stats,
    walk_forward_selection,
)
from vn_rsi.research_v10.feasibility import (
    feasibility_certificate,
    hindsight_oracles,
    max_growth_multiple,
    probability_drawdown_exceeds,
    required_sharpe,
)
from vn_rsi.research_v10.panel import PricePanel, build_price_panel, rolling_covariances

__all__ = [
    "DEFAULT_LOOKBACKS",
    "BacktestResult",
    "BookSpec",
    "PricePanel",
    "RiskDial",
    "build_book_weights",
    "build_price_panel",
    "cscv_pbo",
    "deflated_sharpe_ratio",
    "feasibility_certificate",
    "growth_objective",
    "hindsight_oracles",
    "max_growth_multiple",
    "perf_stats",
    "probability_drawdown_exceeds",
    "required_sharpe",
    "rolling_covariances",
    "run_backtest",
    "trend_features",
    "walk_forward_selection",
]
