"""MAVE-Q Production v8.2 – `Momentum-Rotation Autopilot` (benefit-optimised, spot-only, 100k VND+).

Separate from Research v10 by design: own signal code, event-driven account state machine, preset-based
risk governor (vol target x soft drawdown floor x monthly stop x news throttle) and venue-aware order router.
"""

from vn_rsi.v82_production.autopilot import (
    NEWS_THROTTLE,
    PRODUCTION_POOLS,
    AccountState,
    MomentumRotationAutopilot,
    OrderTicket,
)
from vn_rsi.v82_production.presets import DEFAULT_PRESET, PRESETS, ProductionPreset
from vn_rsi.v82_production.signals import LOOKBACKS, compute_signal_frame, target_weights_row

__all__ = [
    "DEFAULT_PRESET",
    "LOOKBACKS",
    "NEWS_THROTTLE",
    "PRESETS",
    "PRODUCTION_POOLS",
    "AccountState",
    "MomentumRotationAutopilot",
    "OrderTicket",
    "ProductionPreset",
    "compute_signal_frame",
    "target_weights_row",
]
