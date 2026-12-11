"""Production v8.2 presets (`Momentum-Rotation Autopilot`) – tuned for *benefit*, not novelty.

Each preset fixes every knob in advance (no live re-optimisation). Defaults come from the robust
region of the v10 research frontier (blend books, no leverage), NOT from the in-sample best point.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ProductionPreset:
    key: str
    name_vi: str
    topk: int  # concentrated sleeve size
    blend_xs_weight: float  # weight of concentrated sleeve vs diversified trend sleeve
    target_vol: float
    max_gross: float  # 1.0 = spot only (no margin)
    dd_budget: float  # soft floor depth on rolling-252d peak
    min_participation: float
    monthly_stop: float  # month-to-date loss that flattens the book until next month
    max_weight_per_asset: float
    rebalance_band: float
    description_vi: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESETS: dict[str, ProductionPreset] = {
    "an_toan": ProductionPreset(
        key="an_toan",
        name_vi="An toàn",
        topk=3,
        blend_xs_weight=0.5,
        target_vol=0.60,
        max_gross=1.0,
        dd_budget=0.20,
        min_participation=0.20,
        monthly_stop=0.10,
        max_weight_per_asset=0.45,
        rebalance_band=0.10,
        description_vi="Đa dạng hoá 3 mã mạnh nhất + rổ xu hướng, vol mục tiêu 60%, sàn sụt giảm 20%.",
    ),
    "can_bang": ProductionPreset(
        key="can_bang",
        name_vi="Cân bằng (mặc định)",
        topk=2,
        blend_xs_weight=0.5,
        target_vol=1.00,
        max_gross=1.0,
        dd_budget=0.25,
        min_participation=0.25,
        monthly_stop=0.15,
        max_weight_per_asset=0.60,
        rebalance_band=0.10,
        description_vi="2 mã động lượng mạnh nhất + rổ xu hướng, không margin, sàn sụt giảm 25%.",
    ),
    "manh_tay": ProductionPreset(
        key="manh_tay",
        name_vi="Mạnh tay",
        topk=1,
        blend_xs_weight=0.6,
        target_vol=1.20,
        max_gross=1.0,
        dd_budget=0.35,
        min_participation=0.25,
        monthly_stop=0.20,
        max_weight_per_asset=0.80,
        rebalance_band=0.10,
        description_vi="Dồn 60% vào 1 mã mạnh nhất + 40% rổ xu hướng, không margin, chấp nhận sụt giảm tới ~35%.",
    ),
}

DEFAULT_PRESET = "can_bang"
