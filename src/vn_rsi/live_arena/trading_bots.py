"""9 Causal Retail/Research Trading Bots for `live_arena` (reuses `vn_rsi.v7_production.rival_bots`)."""

from vn_rsi.v7_production.rival_bots import (
    BaseBracketBot,
    BollingerReversionBot,
    ChoBotStyleSwingBot,
    FreqtradeMACDRSISBot,
    GridDCABot,
    SixAgentPricePredVNBot,
    SupertrendATRBot,
    TurtleDonchianBot,
    VNIchimokuBreakoutBot,
    VSASmartMoneyBot,
    build_9_rival_bots,
)

FreqtradeMACDRSIBot = FreqtradeMACDRSISBot

__all__ = [
    "BaseBracketBot",
    "BollingerReversionBot",
    "ChoBotStyleSwingBot",
    "FreqtradeMACDRSIBot",
    "FreqtradeMACDRSISBot",
    "GridDCABot",
    "SixAgentPricePredVNBot",
    "SupertrendATRBot",
    "TurtleDonchianBot",
    "VNIchimokuBreakoutBot",
    "VSASmartMoneyBot",
    "build_9_rival_bots",
]
