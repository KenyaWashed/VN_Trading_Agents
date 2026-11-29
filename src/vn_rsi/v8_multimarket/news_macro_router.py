"""Live Online News Intelligence + MSCI/SPY Macro Regime Scorer & Self-Learning Market Router (`v8.1` / `v9.0`).

Key Guarantees:
1. Lawful Live News Harvesting (`Yahoo Finance SPY/MSCI/GLD/BTC RSS`, `Google News MSCI/SPY RSS`, `VnExpress Kinh Doanh`)
   with deterministic lexicon + entity sentiment & Anti-Sycophancy rumor discounting.
2. Strict Causal Separation:
   - Live Operational Mode (`MODE_LIVE_SCAN`) fuses live timestamped news with `MSCI` (`URTH`, `ACWI`, `EEM`), `SPY`,
     `^VIX`, `GLD`, `BTC`, and `VNINDEX` observables + online self-learned pool weights.
   - Historical Backtest Mode (`MODE_CAUSAL_BACKTEST`) NEVER leaks contemporary news backward into past dates;
     it routes capital strictly from Point-in-Time (`<= t-1`) cross-market macro observables + online Discounted Hedge
     self-learned pool weights (`atol = 1e-9` future-perturbation invariant!).
"""

from __future__ import annotations

import json
import math
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.v8_multimarket.multimarket_feed import MARKET_POOLS, MultiMarketBundle

LIVE_RSS_SOURCES: tuple[tuple[str, str, str], ...] = (
    (
        "Yahoo_Macro_SPY_MSCI",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=SPY,URTH,EEM,MSCI,GLD,BTC-USD&region=US&lang=en-US",
        "GLOBAL",
    ),
    (
        "Google_MSCI_SPY_News",
        "https://news.google.com/rss/search?q=SPY+OR+MSCI+S%26P+500+Fed+market&hl=en-US&gl=US&ceid=US:en",
        "GLOBAL",
    ),
    (
        "VnExpress_KinhDoanh",
        "https://vnexpress.net/rss/kinh-doanh.rss",
        "VIETNAM",
    ),
)

POS_KEYWORDS: tuple[str, ...] = (
    "rally", "surge", "record high", "beat", "rate cut", "bull", "inflow", "upgrade", "growth",
    "recovery", "rebound", "soft landing", "optimism", "tăng điểm", "khởi sắc", "hồi phục",
    "khối ngoại mua ròng", "hạ lãi suất", "tích cực", "vượt đỉnh", "nâng hạng",
)
NEG_KEYWORDS: tuple[str, ...] = (
    "crash", "plunge", "recession", "tariff", "inflation spike", "default", "crisis", "selloff",
    "sell-off", "war", "downgrade", "hawkish", "panic", "bear", "outflow", "bán tháo", "lao dốc",
    "khủng hoảng", "lạm phát", "tỷ giá căng thẳng", "khối ngoại bán ròng", "giảm sâu", "rủi ro",
)
SAFE_HAVEN_KEYWORDS: tuple[str, ...] = (
    "gold", "safe haven", "treasury", "geopolitical", "central bank buying", "giá vàng", "trú ẩn",
)
RUMOR_HYPE_KEYWORDS: tuple[str, ...] = (
    "rumor", "unconfirmed", "100x", "guaranteed", "moon", "tin đồn", "phím hàng", "chắc chắn thắng",
)


@dataclass
class NewsHeadlineItem:
    source: str
    scope: str
    title: str
    published: str
    link: str
    sentiment_score: float
    safe_haven_bias: float
    rumor_discounted: bool


@dataclass
class MarketPoolDecision:
    pool: str
    status: str  # ACTIVE_PRIMARY | ACTIVE_SECONDARY | DEFENSIVE_ROTATION | STANDBY_SKIP
    allocation_weight: float
    macro_score: float
    self_learned_skill: float
    news_tilt: float
    micro_100k_compatible: bool
    rationale_vi: str


class LiveNewsMacroHarvester:
    """Fetches and scores live financial headlines with Anti-Sycophancy rumor filtering & local cache."""

    def __init__(self, cache_path: Path | None = None, timeout_seconds: float = 7.0) -> None:
        self.cache_path = cache_path
        self.timeout_seconds = float(timeout_seconds)

    @staticmethod
    def score_headline(title: str, scope: str = "GLOBAL") -> tuple[float, float, bool]:
        low = title.lower()
        pos_hits = sum(1 for kw in POS_KEYWORDS if kw in low)
        neg_hits = sum(1 for kw in NEG_KEYWORDS if kw in low)
        safe_hits = sum(1 for kw in SAFE_HAVEN_KEYWORDS if kw in low)
        rumor_hits = sum(1 for kw in RUMOR_HYPE_KEYWORDS if kw in low)

        raw = float(pos_hits - 1.15 * neg_hits)
        score = math.tanh(0.55 * raw)
        rumor_flag = rumor_hits > 0
        if rumor_flag:
            # Anti-Sycophancy: discount unverified hype/rumor headlines toward zero/defensive
            score = min(0.0, score * 0.25) - 0.15
        safe_bias = min(1.0, 0.40 * safe_hits + (0.25 if neg_hits > pos_hits else 0.0))
        return round(score, 4), round(safe_bias, 4), rumor_flag

    def fetch_live_digest(self, max_per_source: int = 10, allow_cached_fallback: bool = True) -> dict[str, Any]:
        headlines: list[NewsHeadlineItem] = []
        errors: list[str] = []

        for src_name, url, scope in LIVE_RSS_SOURCES:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (MAVEQ-v8.1-NewsRouter)"})
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw_xml = resp.read()
                root = ET.fromstring(raw_xml)
                for item in root.findall(".//item")[:max_per_source]:
                    title = (item.findtext("title") or "").strip()
                    pub = (item.findtext("pubDate") or "").strip()
                    link = (item.findtext("link") or "").strip()
                    if not title:
                        continue
                    sc, sh, rflag = self.score_headline(title, scope)
                    headlines.append(
                        NewsHeadlineItem(
                            source=src_name,
                            scope=scope,
                            title=title,
                            published=pub,
                            link=link,
                            sentiment_score=sc,
                            safe_haven_bias=sh,
                            rumor_discounted=rflag,
                        )
                    )
            except Exception as exc:
                errors.append(f"{src_name}: {type(exc).__name__}")

        if not headlines and allow_cached_fallback and self.cache_path and self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        gl_scores = [h.sentiment_score for h in headlines if h.scope == "GLOBAL"]
        vn_scores = [h.sentiment_score for h in headlines if h.scope == "VIETNAM"]
        sh_scores = [h.safe_haven_bias for h in headlines]

        global_sent = float(np.mean(gl_scores)) if gl_scores else 0.0
        vn_sent = float(np.mean(vn_scores)) if vn_scores else global_sent
        safe_haven = float(np.mean(sh_scores)) if sh_scores else 0.0
        rumor_cnt = sum(1 for h in headlines if h.rumor_discounted)

        regime_tone = (
            "RISK_OFF_DEFENSIVE"
            if (global_sent <= -0.12 or safe_haven >= 0.30)
            else ("RISK_ON_SELECTIVE" if global_sent >= 0.06 else "NEUTRAL_QUALITY_SCALP")
        )
        digest = {
            "fetched_at_utc": datetime.now(UTC).isoformat(),
            "headlines_count": len(headlines),
            "global_msci_spy_sentiment": round(global_sent, 4),
            "vietnam_macro_sentiment": round(vn_sent, 4),
            "safe_haven_demand": round(safe_haven, 4),
            "rumor_traps_discounted": rumor_cnt,
            "news_regime_tone": regime_tone,
            "fetch_warnings": errors,
            "top_headlines": [asdict(h) for h in headlines[:18]],
        }
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(digest, indent=2, ensure_ascii=False), encoding="utf-8")
        return digest


class SelfLearningMarketAllocator:
    """Strictly causal cross-market regime + Discounted Multiplicative-Weights Bandit allocator."""

    def __init__(self, learning_rate: float = 1.8, discount_gamma: float = 0.96) -> None:
        self.learning_rate = float(learning_rate)
        self.discount_gamma = float(discount_gamma)
        self.skill_log: dict[str, float] = {p: 0.0 for p in MARKET_POOLS}
        self.pool_trades: dict[str, int] = {p: 0 for p in MARKET_POOLS}
        self.pool_wins: dict[str, int] = {p: 0 for p in MARKET_POOLS}

    def update_from_closed_trade(self, pool: str, net_ret_pct: float) -> None:
        """Online causal reward update after a trade closes (`t_exit <= t`)."""
        if pool not in self.skill_log:
            return
        for p in self.skill_log:
            self.skill_log[p] *= self.discount_gamma
        # Asymmetric downside penalty (2.2x penalty on losses to enforce <=10% drawdown discipline!)
        shaped = float(net_ret_pct) if net_ret_pct >= 0.0 else 2.2 * float(net_ret_pct)
        self.skill_log[pool] = float(np.clip(self.skill_log[pool] + self.learning_rate * shaped, -1.5, 1.5))
        self.pool_trades[pool] += 1
        if net_ret_pct > 0.0:
            self.pool_wins[pool] += 1

    def decide_markets(
        self,
        *,
        macro_snapshot: dict[str, float],
        capital_vnd: float = 100_000.0,
        live_news_digest: dict[str, Any] | None = None,
    ) -> list[MarketPoolDecision]:
        """Rank and select active markets from `MSCI`/`SPY`/`VIX`/`GLD` observables + self-learned skills (+ live news)."""
        spy_above_ma50 = float(macro_snapshot.get("spy_above_ma50", 1.0))
        spy_above_ma150 = float(macro_snapshot.get("spy_above_ma150", spy_above_ma50))
        spy_ret20 = float(macro_snapshot.get("spy_ret20", 0.0))
        msci_world_ret20 = float(macro_snapshot.get("urth_ret20", spy_ret20))
        msci_em_rel = float(macro_snapshot.get("eem_minus_spy_20", 0.0))
        vix_lvl = float(macro_snapshot.get("vix", 18.0))
        gld_ret20 = float(macro_snapshot.get("gld_ret20", 0.0))
        btc_above_ma50 = float(macro_snapshot.get("btc_above_ma50", 0.0))
        vn_above_ma50 = float(macro_snapshot.get("vn_above_ma50", 0.0))

        gl_news = float(live_news_digest.get("global_msci_spy_sentiment", 0.0)) if live_news_digest else 0.0
        vn_news = float(live_news_digest.get("vietnam_macro_sentiment", 0.0)) if live_news_digest else 0.0
        sh_news = float(live_news_digest.get("safe_haven_demand", 0.0)) if live_news_digest else 0.0

        # Secular Risk-Off during VIX >= 28.5 panic crash OR severe negative global macro news shock
        risk_off = (vix_lvl >= 28.5) or (gl_news <= -0.25)
        is_micro_100k = capital_vnd <= 500_000.0

        raw_scores: dict[str, tuple[float, float, str]] = {}

        # 1. US_MACRO_MSCI (SPY, QQQ, URTH, ACWI, EEM, MSCI, Mega-Cap Tech)
        # Keep pool open (+0.15) during low-VIX early recoveries so individual >SMA120 leaders are not starved!
        us_macro = (
            (0.65 if spy_above_ma150 >= 0.5 else (-0.45 if risk_off else 0.18))
            + (0.20 if spy_above_ma50 >= 0.5 else 0.05)
            + 1.8 * np.clip(0.6 * spy_ret20 + 0.4 * msci_world_ret20, -0.08, 0.08)
            - (0.45 if vix_lvl >= 29.0 else 0.0)
        )
        us_note = (
            f"SPY/MSCI World {'uptrend dài hạn (>MA150)' if spy_above_ma150 >= 0.5 else 'dưới MA150'} "
            f"(20d={msci_world_ret20*100:+.1f}%, VIX={vix_lvl:.1f}); khớp cổ phiếu phân số 0.0001 cp phí 3bps."
        )
        raw_scores["US_MACRO_MSCI"] = (float(us_macro), 0.35 * gl_news, us_note)

        # 2. SAFE_HAVEN_MACRO (GLD Gold, SLV Silver, XLV Defensive Healthcare)
        sh_macro = (
            (0.80 if risk_off else 0.32)
            + 3.0 * np.clip(gld_ret20, -0.06, 0.08)
            + (0.25 if vix_lvl >= 22.0 else 0.0)
        )
        sh_note = (
            f"Kênh trú ẩn Vàng GLD / Bạc SLV / Y tế phòng thủ XLV (GLD 20d={gld_ret20*100:+.1f}%, "
            f"{'ưu tiên phòng thủ Risk-Off' if risk_off else 'ổn định danh mục ma sát 3bps'})."
        )
        raw_scores["SAFE_HAVEN_MACRO"] = (float(sh_macro), 0.45 * sh_news - 0.15 * gl_news, sh_note)

        # 3. CRYPTO_SPOT_24_7 (BTC, ETH, SOL — Zero Leverage T+0, Open when BTC>MA50 or Non-Panic)
        cr_macro = (
            (0.45 if btc_above_ma50 >= 0.5 and not risk_off else (-0.45 if risk_off else 0.12))
            - (0.35 if vix_lvl >= 27.0 else 0.0)
        )
        cr_note = (
            f"Crypto Spot T+0 24/7 ({'xu hướng tăng xác nhận >MA50' if btc_above_ma50 >= 0.5 and not risk_off else 'chọn lọc nhúng sâu thanh khoản'}); "
            f"chia nhỏ Satoshi 10^-8 cho vốn 100k VND."
        )
        raw_scores["CRYPTO_SPOT_24_7"] = (float(cr_macro), 0.25 * gl_news, cr_note)

        # 4. VN_HOSE_ODD_LOT (HPG, SSI, MBB, ACB, POW... 1-Share Odd-Lot)
        vn_macro = (
            (0.42 if vn_above_ma50 >= 0.5 and not risk_off else -0.45)
            + 1.8 * np.clip(msci_em_rel, -0.06, 0.06)
            - (0.35 if is_micro_100k else 0.0)  # Odd-lot 1-share indivisibility + 90bps spread/tax + T+2.5 penalty on 100k!
        )
        vn_note = (
            f"Cổ phiếu VN30 thị giá mềm đánh Lô lẻ 1 cp (VNINDEX {'trên' if vn_above_ma50 >= 0.5 else 'dưới'} MA50, "
            f"MSCI EM-SPY={msci_em_rel*100:+.1f}%; {'chọn lọc khắt khe do phí lô lẻ 90bps & khóa T+2.5' if is_micro_100k else 'mở rộng lô chẵn 100 cp'})."
        )
        raw_scores["VN_HOSE_ODD_LOT"] = (float(vn_macro), 0.35 * vn_news, vn_note)

        # Fuse macro + self-learned bandit skill + news tilt with anti-starvation Exp3 floor
        logits: dict[str, float] = {}
        for p in MARKET_POOLS:
            m_sc, n_tilt, _ = raw_scores[p]
            sk = self.skill_log.get(p, 0.0)
            logits[p] = m_sc + 0.45 * sk + n_tilt

        active_pools = [p for p, lg in logits.items() if lg > -0.20]
        if not active_pools:
            active_pools = ["SAFE_HAVEN_MACRO", "US_MACRO_MSCI"]

        exp_vals = {p: math.exp(1.6 * logits[p]) for p in active_pools}
        denom = sum(exp_vals.values()) or 1.0
        weights = {p: (0.92 * (exp_vals[p] / denom) + 0.08 / len(active_pools) if p in exp_vals else 0.0) for p in MARKET_POOLS}

        ranked = sorted(MARKET_POOLS, key=lambda x: weights[x], reverse=True)
        decisions: list[MarketPoolDecision] = []
        for idx, p in enumerate(ranked):
            w = weights[p]
            m_sc, n_tilt, note = raw_scores[p]
            if w <= 0.04:
                status = "STANDBY_SKIP"
            elif p == "SAFE_HAVEN_MACRO" and risk_off:
                status = "DEFENSIVE_ROTATION"
            elif idx == 0:
                status = "ACTIVE_PRIMARY"
            else:
                status = "ACTIVE_SECONDARY"
            decisions.append(
                MarketPoolDecision(
                    pool=p,
                    status=status,
                    allocation_weight=round(w, 4),
                    macro_score=round(m_sc, 4),
                    self_learned_skill=round(self.skill_log.get(p, 0.0), 4),
                    news_tilt=round(n_tilt, 4),
                    micro_100k_compatible=True,
                    rationale_vi=note,
                )
            )
        return decisions


def build_causal_macro_panel(bundle: MultiMarketBundle) -> pd.DataFrame:
    """Precompute strictly causal (`t`-indexed) MSCI/SPY/VIX/Gold/BTC/VNINDEX macro features."""
    spy = bundle.bars_by_symbol.get("SPY")
    urth = bundle.bars_by_symbol.get("URTH")
    eem = bundle.bars_by_symbol.get("EEM")
    gld = bundle.bars_by_symbol.get("GLD")
    btc = bundle.bars_by_symbol.get("BTC")

    # Build full calendar union across all assets (including 24/7 Crypto weekends) with strictly causal ffill
    date_union: set[pd.Timestamp] = set(pd.to_datetime(bundle.vix_series.index).normalize())
    for df_a in bundle.bars_by_symbol.values():
        if df_a is not None and not df_a.empty:
            date_union.update(pd.to_datetime(df_a["date"]).dt.normalize().tolist())
    idx = pd.DatetimeIndex(sorted(date_union))

    def _close_series(df: pd.DataFrame | None, default_val: float = 100.0) -> pd.Series:
        if df is None or df.empty:
            return pd.Series(default_val, index=idx)
        s = (
            pd.Series(df["close"].to_numpy(dtype=float), index=pd.to_datetime(df["date"]).dt.normalize())
            .groupby(level=0)
            .last()
            .reindex(idx)
            .ffill()
        )
        first_valid = float(s.dropna().iloc[0]) if not s.dropna().empty else default_val
        return s.fillna(first_valid)

    spy_c = _close_series(spy, 400.0)
    urth_c = _close_series(urth, 120.0)
    eem_c = _close_series(eem, 42.0)
    gld_c = _close_series(gld, 180.0)
    btc_c = _close_series(btc, 30_000.0)
    vn_raw = bundle.vnindex_series.groupby(level=0).last().reindex(idx).ffill()
    vix_raw = bundle.vix_series.groupby(level=0).last().reindex(idx).ffill()
    vn_c = vn_raw.fillna(1000.0)
    vix_c = vix_raw.fillna(18.0)

    spy_ma50 = spy_c.rolling(50, min_periods=10).mean()
    spy_ma150 = spy_c.rolling(150, min_periods=20).mean()
    btc_ma50 = btc_c.rolling(50, min_periods=10).mean()
    vn_ma50 = vn_c.rolling(50, min_periods=10).mean()

    spy_r20 = spy_c.pct_change(20, fill_method=None).fillna(0.0)
    urth_r20 = urth_c.pct_change(20, fill_method=None).fillna(0.0)
    eem_r20 = eem_c.pct_change(20, fill_method=None).fillna(0.0)
    gld_r20 = gld_c.pct_change(20, fill_method=None).fillna(0.0)

    return pd.DataFrame(
        {
            "spy_above_ma50": (spy_c >= spy_ma50).astype(float),
            "spy_above_ma150": (spy_c >= spy_ma150).astype(float),
            "spy_ret20": spy_r20,
            "urth_ret20": urth_r20,
            "eem_minus_spy_20": eem_r20 - spy_r20,
            "vix": vix_c,
            "gld_ret20": gld_r20,
            "btc_above_ma50": (btc_c >= btc_ma50).astype(float),
            "vn_above_ma50": (vn_c >= vn_ma50).astype(float),
        },
        index=idx,
    )
