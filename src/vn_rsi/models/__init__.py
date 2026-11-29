"""Lazy-loaded public exports for `vn_rsi.models` (PEP 562).

Prevents cold-start `torch`/`sklearn`/`scipy` DLL stalls when lightweight scripts
(e.g., `maveq_v9_research` or `run_v81_multimarket_autopilot.py`) import submodule utilities,
while preserving 100% static typing (`TYPE_CHECKING`) and runtime `from vn_rsi.models import ...` compatibility.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vn_rsi.models.ast_diffusion import ASTDiffusionConfig, DiscreteASTDiffusion
    from vn_rsi.models.ast_vocab import ASTVocab
    from vn_rsi.models.cloud_presets import (
        MULTI_SLM_REGISTRY,
        PRESET_SPECS,
        VALID_PRESETS,
        HardwareSafetyGuard,
        PresetArchitecture,
        SLMFamilySpec,
        detect_cloud_compute,
        get_preset_spec,
        get_slm_spec,
        verify_sub1b_blueprint_zero_ram,
    )
    from vn_rsi.models.dca_backbone import (
        BACKBONE_ZOO_FAMILIES,
        DCAMicroLM,
        QuantBackboneModel,
    )
    from vn_rsi.models.frontier_arena import (
        FrontierChallengerRunner,
        FrontierChallengerSpec,
        FrontierCombatArena,
        FrontierCombatResult,
        OrthogonalRewardEngine,
    )
    from vn_rsi.models.holo_maveq import (
        HoloHRMReasoner,
        HoloMAVEQEngine,
        HoloMAVEQResult,
        TopologicalTreeDiffusion,
    )
    from vn_rsi.models.hrm_reasoner import HRMConfig, HRMReasoner
    from vn_rsi.models.maveq_v4_veteran import (
        ControllerOutput,
        ControllerParams,
        DevilsAdvocatePreMortem,
        HierarchicalRegimeConvictionController,
        MAVEQv4Engine,
        MAVEQv4Result,
        VeteranCaseMemory,
    )
    from vn_rsi.models.maveq_v5_chronos import (
        AdversarialHypothesisRefuter,
        AsymBetaNTZController,
        AsymBetaNTZParams,
        ChronosKalmanHedge,
        DCAMoSEHyperGate,
        MAVEQv5Engine,
        MAVEQv5Result,
        RefutationVerdict,
        SplitConformalDormantVeto,
    )
    from vn_rsi.models.modular_backend import ModularMicroRSIBackend

_LAZY_SUBMODULES: dict[str, str] = {
    "ASTDiffusionConfig": "vn_rsi.models.ast_diffusion",
    "DiscreteASTDiffusion": "vn_rsi.models.ast_diffusion",
    "ASTVocab": "vn_rsi.models.ast_vocab",
    "MULTI_SLM_REGISTRY": "vn_rsi.models.cloud_presets",
    "PRESET_SPECS": "vn_rsi.models.cloud_presets",
    "VALID_PRESETS": "vn_rsi.models.cloud_presets",
    "HardwareSafetyGuard": "vn_rsi.models.cloud_presets",
    "PresetArchitecture": "vn_rsi.models.cloud_presets",
    "SLMFamilySpec": "vn_rsi.models.cloud_presets",
    "detect_cloud_compute": "vn_rsi.models.cloud_presets",
    "get_preset_spec": "vn_rsi.models.cloud_presets",
    "get_slm_spec": "vn_rsi.models.cloud_presets",
    "verify_sub1b_blueprint_zero_ram": "vn_rsi.models.cloud_presets",
    "BACKBONE_ZOO_FAMILIES": "vn_rsi.models.dca_backbone",
    "DCAMicroLM": "vn_rsi.models.dca_backbone",
    "QuantBackboneModel": "vn_rsi.models.dca_backbone",
    "FrontierChallengerRunner": "vn_rsi.models.frontier_arena",
    "FrontierChallengerSpec": "vn_rsi.models.frontier_arena",
    "FrontierCombatArena": "vn_rsi.models.frontier_arena",
    "FrontierCombatResult": "vn_rsi.models.frontier_arena",
    "OrthogonalRewardEngine": "vn_rsi.models.frontier_arena",
    "HoloHRMReasoner": "vn_rsi.models.holo_maveq",
    "HoloMAVEQEngine": "vn_rsi.models.holo_maveq",
    "HoloMAVEQResult": "vn_rsi.models.holo_maveq",
    "TopologicalTreeDiffusion": "vn_rsi.models.holo_maveq",
    "HRMConfig": "vn_rsi.models.hrm_reasoner",
    "HRMReasoner": "vn_rsi.models.hrm_reasoner",
    "ControllerOutput": "vn_rsi.models.maveq_v4_veteran",
    "ControllerParams": "vn_rsi.models.maveq_v4_veteran",
    "DevilsAdvocatePreMortem": "vn_rsi.models.maveq_v4_veteran",
    "HierarchicalRegimeConvictionController": "vn_rsi.models.maveq_v4_veteran",
    "MAVEQv4Engine": "vn_rsi.models.maveq_v4_veteran",
    "MAVEQv4Result": "vn_rsi.models.maveq_v4_veteran",
    "VeteranCaseMemory": "vn_rsi.models.maveq_v4_veteran",
    "AdversarialHypothesisRefuter": "vn_rsi.models.maveq_v5_chronos",
    "AsymBetaNTZController": "vn_rsi.models.maveq_v5_chronos",
    "AsymBetaNTZParams": "vn_rsi.models.maveq_v5_chronos",
    "ChronosKalmanHedge": "vn_rsi.models.maveq_v5_chronos",
    "DCAMoSEHyperGate": "vn_rsi.models.maveq_v5_chronos",
    "MAVEQv5Engine": "vn_rsi.models.maveq_v5_chronos",
    "MAVEQv5Result": "vn_rsi.models.maveq_v5_chronos",
    "RefutationVerdict": "vn_rsi.models.maveq_v5_chronos",
    "SplitConformalDormantVeto": "vn_rsi.models.maveq_v5_chronos",
    "ModularMicroRSIBackend": "vn_rsi.models.modular_backend",
}

__all__ = [
    "ASTDiffusionConfig",
    "ASTVocab",
    "AdversarialHypothesisRefuter",
    "AsymBetaNTZController",
    "AsymBetaNTZParams",
    "BACKBONE_ZOO_FAMILIES",
    "ChronosKalmanHedge",
    "ControllerOutput",
    "ControllerParams",
    "DCAMicroLM",
    "DCAMoSEHyperGate",
    "DevilsAdvocatePreMortem",
    "DiscreteASTDiffusion",
    "FrontierChallengerRunner",
    "FrontierChallengerSpec",
    "FrontierCombatArena",
    "FrontierCombatResult",
    "HRMConfig",
    "HRMReasoner",
    "HardwareSafetyGuard",
    "HierarchicalRegimeConvictionController",
    "HoloHRMReasoner",
    "HoloMAVEQEngine",
    "HoloMAVEQResult",
    "MAVEQv4Engine",
    "MAVEQv4Result",
    "MAVEQv5Engine",
    "MAVEQv5Result",
    "MULTI_SLM_REGISTRY",
    "ModularMicroRSIBackend",
    "OrthogonalRewardEngine",
    "PRESET_SPECS",
    "PresetArchitecture",
    "QuantBackboneModel",
    "RefutationVerdict",
    "SLMFamilySpec",
    "SplitConformalDormantVeto",
    "TopologicalTreeDiffusion",
    "VALID_PRESETS",
    "VeteranCaseMemory",
    "detect_cloud_compute",
    "get_preset_spec",
    "get_slm_spec",
    "verify_sub1b_blueprint_zero_ram",
]


def __getattr__(name: str) -> Any:
    mod_path = _LAZY_SUBMODULES.get(name)
    if mod_path is None:
        raise AttributeError(f"module 'vn_rsi.models' has no attribute {name!r}")
    mod = importlib.import_module(mod_path)
    val = getattr(mod, name)
    globals()[name] = val
    return val
