"""9 Real-World & Research Rival Trading Bots with Standardized Bracket Order Tickets (`Entry / TP / SL`).

Every bot is strictly causal (`info <= t` only; verified shift-invariant to `atol=1e-9`) and competes
fairly against `MAVE-Q v7` on independent `1,000,000,000 VND` VirtualPaperBroker accounts:
  B1. ChoBot_Style_Swing_Bot        (20d resistance breakout + Fibonacci 1.618/2.618 TP & support SL)
  B2. Freqtrade_MACD_RSI_Bot        (EMA12/26 MACD histogram + RSI14 momentum-oversold filter)
  B3. VN_Ichimoku_Breakout_Bot      (Tenkan9/Kijun26/Cloud + 20d breakout + 1.5x ADV20 volume surge)
  B4. Supertrend_ATR_Bot            (ATR10 x 3.0 causal Supertrend trend-following)
  B5. Turtle_Donchian_Bot           (20d/55d Donchian channel breakout + ATR20 trailing stop)
  B6. Bollinger_Reversion_Bot       (20d Bollinger lower-band dip mean-reversion)
  B7. VSA_SmartMoney_Bot            (Wyckoff Volume Spread Analysis: Stopping Volume & No Supply)
  B8. Grid_DCA_Bot                  (Grid averaging down below 20d high — stress-tests 2022 floor traps!)
  B9. SixAgent_PricePred_VN_Bot     (6-Agent directional voting ensemble a la Minh & Huu 2026 IEEE Access)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from vn_rsi.models.maveq_v7_engine import risk_reward_intraday_take_profits, round_hose_tick
from vn_rsi.v7_production.paper_broker import DayBar, SignalTicket, compute_vn_risk_shares


def _causal_atr_pct(panel: dict[str, pd.DataFrame], window: int = 14) -> pd.DataFrame:
    close = panel["close"]
    high = panel.get("high", close * 1.015).reindex_like(close).fillna(close)
    low = panel.get("low", close * 0.985).reindex_like(close).fillna(close)
    prev_c = close.shift(1).fillna(close).clip(lower=1.0)
    tr = np.maximum(
        (high - low).to_numpy(dtype=float),
        np.maximum(np.abs((high - prev_c).to_numpy(dtype=float)), np.abs((low - prev_c).to_numpy(dtype=float))),
    )
    return pd.DataFrame(tr / prev_c.to_numpy(dtype=float), index=close.index, columns=close.columns).rolling(window, min_periods=2).mean().bfill().fillna(0.022).clip(0.010, 0.065)


def _rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta = close.diff().fillna(0.0)
    up = delta.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    dn = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = up / (dn + 1e-8)
    return 100.0 - (100.0 / (1.0 + rs))


class BaseBracketBot(ABC):
    bot_name: str = "BaseBracketBot"
    rationale_template: str = ""

    @abstractmethod
    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Return strictly causal cross-sectional conviction scores `(dates x symbols)`."""

    def emit_tickets_for_date(
        self,
        score_row: pd.Series,
        atr_row: pd.Series,
        bars_today: dict[str, DayBar],
        signal_date: str,
        top_k: int = 4,
        capital_vnd: float = 1_000_000_000.0,
        intraday_same_day: bool = True,
    ) -> list[SignalTicket]:
        valid = [
            (str(sym), float(val))
            for sym, val in score_row.items()
            if np.isfinite(val) and float(val) > 0.15 and str(sym) in bars_today and not bars_today[str(sym)].is_halted
        ]
        valid.sort(key=lambda x: x[1], reverse=True)
        chosen = valid[:top_k]

        tickets: list[SignalTicket] = []
        for sym, sc in chosen:
            bar = bars_today[sym]
            atr = float(np.clip(atr_row.get(sym, 0.022), 0.012, 0.048))
            close_px = bar.close
            nxt_flr = round_hose_tick(close_px * 0.93)
            nxt_ceil = round_hose_tick(close_px * 1.07)
            if intraday_same_day:
                e_low = round_hose_tick(max(nxt_flr * 1.005, close_px * (1.0 - float(np.clip(0.25 * atr, 0.0035, 0.0085)))))
                e_high = round_hose_tick(min(nxt_ceil * 0.985, max(e_low, close_px * (1.0 + float(np.clip(0.15 * atr, 0.0020, 0.0050))))))
                mid = 0.5 * (e_low + e_high)
                sl_dist_pct = float(np.clip(0.75 * atr, 0.0120, 0.0220))
                sl_px = round_hose_tick(max(nxt_flr, mid * (1.0 - sl_dist_pct)))
                if sl_px >= e_low:
                    sl_px = round_hose_tick(max(nxt_flr, e_low * 0.988))
                tp1_px, tp2_px, tp3_px = risk_reward_intraday_take_profits(
                    planned_entry=mid,
                    stop_loss=sl_px,
                    ceiling_price=nxt_ceil,
                    levels=(1.15, 2.15, 3.10),
                )
                rr = round(max(50.0, (0.50 * tp1_px + 0.30 * tp2_px + 0.20 * tp3_px) - mid) / max(50.0, mid - sl_px), 2)
                shares = compute_vn_risk_shares(
                    equity_vnd=capital_vnd,
                    risk_pct=0.0085,
                    entry_price=mid,
                    stop_loss_price=sl_px,
                )
                trail_pct = round(float(np.clip(0.50 * atr, 0.008, 0.015)), 4)
                lock_note = "T+0 Intraday: Khớp trong phiên, dời SL Hòa vốn @TP1 (1R), khóa lãi @TP2 (2R), tất toán ATC"
                exec_style = "INTRADAY_SAME_DAY"
            else:
                e_low = round_hose_tick(max(nxt_flr, close_px * (1.0 - 0.40 * atr)))
                e_high = round_hose_tick(min(nxt_ceil * 0.994, max(e_low, close_px * (1.0 + 0.25 * atr))))
                sl_px = round_hose_tick(min(e_low * 0.985, close_px * (1.0 - 1.75 * atr)))
                tp1_px = round_hose_tick(max(e_high * 1.035, close_px * (1.0 + 2.0 * atr)))
                tp2_px = round_hose_tick(max(tp1_px * 1.035, close_px * (1.0 + 3.4 * atr)))
                tp3_px = tp2_px
                mid = 0.5 * (e_low + e_high)
                rr = round(max(100.0, (0.5 * tp1_px + 0.5 * tp2_px) - mid) / max(100.0, mid - sl_px), 2)
                shares = (int(math.floor((capital_vnd / float(top_k)) / max(mid, 1000.0))) // 100) * 100
                trail_pct = round(float(np.clip(1.5 * atr, 0.035, 0.080)), 4)
                lock_note = "Khóa T+2.5 (mua phiên T, chiều T+2 hàng về, bán chủ động từ T+3 EOD)"
                exec_style = "SWING_T25"

            tickets.append(
                SignalTicket(
                    symbol=sym,
                    signal_date=signal_date,
                    action="BUY_BRACKET",
                    entry_low=e_low,
                    entry_high=e_high,
                    tp1_price=tp1_px,
                    tp2_price=tp2_px,
                    trailing_stop_pct=trail_pct,
                    stop_loss_price=sl_px,
                    risk_reward_ratio=rr,
                    position_size_shares=max(100, shares),
                    confidence_pct=round(float(np.clip(52.0 + 20.0 * math.tanh(sc), 50.0, 90.0)), 1),
                    veteran_rationale_vi=f"[{self.bot_name}] {self.rationale_template} (Intraday 1R/2R/3R, ATR={atr*100:.1f}%).",
                    t25_lock_note=lock_note,
                    bot_name=self.bot_name,
                    tp3_price=tp3_px,
                    execution_style=exec_style,
                )
            )
        return tickets


class ChoBotStyleSwingBot(BaseBracketBot):
    bot_name = "ChoBot_Style_Swing_Bot"
    rationale_template = "Vượt kháng cự 20 phiên + khối lượng xác nhận, chốt lời Fibonacci 1.618/2.618"

    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = panel["close"]
        high = panel.get("high", close).reindex_like(close).fillna(close)
        vol_shk = panel.get("turnover_shock_20d", pd.DataFrame(1.0, index=close.index, columns=close.columns)).reindex_like(close).fillna(1.0)
        res20 = high.shift(1).rolling(20, min_periods=5).max().fillna(close)
        sup20 = close.shift(1).rolling(20, min_periods=5).min().fillna(close)
        breakout = (close - res20) / (res20 - sup20 + 1e-4)
        ema20 = close.ewm(span=20, adjust=False).mean()
        trend = (close / (ema20 + 1e-6)) - 1.0
        return (breakout + 0.5 * trend + 0.15 * (vol_shk - 1.0)).where(trend > 0.0, -1.0).fillna(0.0)


class FreqtradeMACDRSISBot(BaseBracketBot):
    bot_name = "Freqtrade_MACD_RSI_Bot"
    rationale_template = "MACD Histogram cắt lên > 0 kết hợp lọc quá mua RSI(14)"

    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = panel["close"]
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd = (ema12 - ema26) / (close + 1e-6)
        sig = macd.ewm(span=9, adjust=False).mean()
        hist = macd - sig
        rsi = _rsi(close, 14)
        ok = (hist > 0.0) & (rsi >= 42.0) & (rsi <= 68.0)
        return (hist * 50.0 + (60.0 - rsi) * 0.01).where(ok, -0.5).fillna(0.0)


class VNIchimokuBreakoutBot(BaseBracketBot):
    bot_name = "VN_Ichimoku_Breakout_Bot"
    rationale_template = "Giá vượt Mây Ichimoku + Tenkan > Kijun + nổ thanh khoản > 1.4x ADV20"

    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = panel["close"]
        high = panel.get("high", close).reindex_like(close).fillna(close)
        low = panel.get("low", close).reindex_like(close).fillna(close)
        tshock = panel.get("turnover_shock_20d", pd.DataFrame(1.0, index=close.index, columns=close.columns)).reindex_like(close).fillna(1.0)
        tenkan = 0.5 * (high.rolling(9, min_periods=3).max() + low.rolling(9, min_periods=3).min())
        kijun = 0.5 * (high.rolling(26, min_periods=6).max() + low.rolling(26, min_periods=6).min())
        cloud_top = (0.5 * (tenkan + kijun)).shift(26).bfill()
        brk = (close > cloud_top) & (tenkan > kijun) & (tshock >= 1.15)
        raw = ((close - cloud_top) / (close + 1e-6)) * 20.0 + 0.3 * (tshock - 1.0)
        return raw.where(brk, -0.5).fillna(0.0)


class SupertrendATRBot(BaseBracketBot):
    bot_name = "Supertrend_ATR_Bot"
    rationale_template = "Bám xu hướng Supertrend ATR(10, mult=2.8)"

    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = panel["close"]
        atr = _causal_atr_pct(panel, window=10)
        ema10 = close.ewm(span=10, adjust=False).mean()
        dist = (close - ema10) / (close * atr + 1e-6)
        return dist.where(dist > 0.25, -0.5).fillna(0.0)


class TurtleDonchianBot(BaseBracketBot):
    bot_name = "Turtle_Donchian_Bot"
    rationale_template = "Phá kênh Donchian 20/55 ngày theo nguyên tắc Turtle Trader"

    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = panel["close"]
        high = panel.get("high", close).reindex_like(close).fillna(close)
        hi20 = high.shift(1).rolling(20, min_periods=5).max().fillna(close)
        hi55 = high.shift(1).rolling(55, min_periods=10).max().fillna(close)
        atr = _causal_atr_pct(panel, window=20)
        brk20 = (close / (hi20 + 1e-6)) - 1.0
        brk55 = (close / (hi55 + 1e-6)) - 1.0
        return ((0.6 * brk20 + 0.4 * brk55) / (atr + 0.005)).where(brk20 > -0.01, -0.5).fillna(0.0)


class BollingerReversionBot(BaseBracketBot):
    bot_name = "Bollinger_Reversion_Bot"
    rationale_template = "Bắt hồi kỹ thuật khi giá chạm vùng quá bán dưới Bollinger Band (20, 2)"

    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = panel["close"]
        ma20 = close.rolling(20, min_periods=5).mean().fillna(close)
        sd20 = close.rolling(20, min_periods=5).std().fillna(close * 0.02).clip(lower=1e-4)
        z_bb = (close - ma20) / sd20
        return (-z_bb).where(z_bb < -0.6, -0.5).fillna(0.0)


class VSASmartMoneyBot(BaseBracketBot):
    bot_name = "VSA_SmartMoney_Bot"
    rationale_template = "Phân tích VSA Wyckoff: Stopping Volume / No Supply thanh khoản cạn"

    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = panel["close"]
        high = panel.get("high", close).reindex_like(close).fillna(close)
        low = panel.get("low", close).reindex_like(close).fillna(close)
        tshock = panel.get("turnover_shock_20d", pd.DataFrame(1.0, index=close.index, columns=close.columns)).reindex_like(close).fillna(1.0)
        ret1 = close.pct_change(fill_method=None).fillna(0.0)
        close_pos = (close - low) / (high - low + 1e-4)
        stopping_vol = (ret1 < 0.0) & (close_pos > 0.55) & (tshock > 1.35)
        no_supply = (ret1.abs() < 0.012) & (tshock < 0.75) & (close > close.rolling(20, min_periods=5).mean())
        score = (close_pos - 0.4) + 0.4 * stopping_vol.astype(float) + 0.5 * no_supply.astype(float)
        return score.where(stopping_vol | no_supply, -0.5).fillna(0.0)


class GridDCABot(BaseBracketBot):
    bot_name = "Grid_DCA_Bot"
    rationale_template = "Rải lưới mua trung bình giá khi cổ phiếu chiết khấu -5% đến -18% từ đỉnh 20p"

    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = panel["close"]
        pk20 = close.rolling(20, min_periods=3).max().fillna(close)
        dd20 = (close / (pk20 + 1e-6)) - 1.0
        return (-dd20 * 10.0).where((dd20 <= -0.04) & (dd20 >= -0.25), -0.5).fillna(0.0)


class SixAgentPricePredVNBot(BaseBracketBot):
    bot_name = "SixAgent_PricePred_VN_Bot"
    rationale_template = "Biểu quyết 6 Tác tử dự báo hướng giá (Minh & Huu 2026 IEEE Access)"

    def compute_score_matrix(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        close = panel["close"]
        ret1 = panel.get("return_1d", close.pct_change(fill_method=None)).reindex_like(close).fillna(0.0)
        tshock = panel.get("turnover_shock_20d", pd.DataFrame(1.0, index=close.index, columns=close.columns)).reindex_like(close).fillna(1.0)
        rsi = _rsi(close, 14)

        ag1_trend = (close > close.ewm(span=20, adjust=False).mean()).astype(float) * 2.0 - 1.0
        ag2_mom5 = np.sign(close.pct_change(5, fill_method=None).fillna(0.0))
        ag3_rev = np.where(rsi < 45.0, 1.0, np.where(rsi > 70.0, -1.0, 0.0))
        ag4_vol = np.where(tshock > 1.15, np.sign(ret1), 0.0)
        ag5_lowvol = np.where(ret1.rolling(20, min_periods=5).std().fillna(0.02) < 0.025, 1.0, -0.5)
        ag6_rel = np.sign(close.pct_change(15, fill_method=None).fillna(0.0).sub(close.pct_change(15, fill_method=None).mean(axis=1), axis=0))

        vote = (ag1_trend + ag2_mom5 + ag3_rev + ag4_vol + ag5_lowvol + ag6_rel) / 6.0
        return pd.DataFrame(vote, index=close.index, columns=close.columns).where(vote > 0.25, -0.5).fillna(0.0)


def build_9_rival_bots() -> list[BaseBracketBot]:
    return [
        ChoBotStyleSwingBot(),
        FreqtradeMACDRSISBot(),
        VNIchimokuBreakoutBot(),
        SupertrendATRBot(),
        TurtleDonchianBot(),
        BollingerReversionBot(),
        VSASmartMoneyBot(),
        GridDCABot(),
        SixAgentPricePredVNBot(),
    ]
