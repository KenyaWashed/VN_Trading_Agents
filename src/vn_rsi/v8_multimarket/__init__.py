"""MAVE-Q v8.1 Production Multi-Market & Micro-Capital (`100,000 VND`) Autopilot Package."""

from vn_rsi.v8_multimarket.micro_scalp_broker import (
    MultiMarketMicroBroker,
    OpenMicroPosition,
    ScalpSignalTicket,
)
from vn_rsi.v8_multimarket.multimarket_feed import (
    GLOBAL_ASSET_SPECS,
    MARKET_POOLS,
    SPEC_BY_SYMBOL,
    AssetSpec,
    MultiMarketBundle,
    MultiMarketFeedSynchronizer,
)
from vn_rsi.v8_multimarket.news_macro_router import (
    LiveNewsMacroHarvester,
    MarketPoolDecision,
    NewsHeadlineItem,
    SelfLearningMarketAllocator,
    build_causal_macro_panel,
)

__all__ = [
    "AssetSpec",
    "GLOBAL_ASSET_SPECS",
    "LiveNewsMacroHarvester",
    "MARKET_POOLS",
    "MarketPoolDecision",
    "MultiMarketBundle",
    "MultiMarketFeedSynchronizer",
    "MultiMarketMicroBroker",
    "NewsHeadlineItem",
    "OpenMicroPosition",
    "SPEC_BY_SYMBOL",
    "ScalpSignalTicket",
    "SelfLearningMarketAllocator",
    "build_causal_macro_panel",
]
