"""Multi-Market Real Data Feed (`US_MACRO_MSCI`, `SAFE_HAVEN_MACRO`, `CRYPTO_SPOT_24_7`, `VN_HOSE_ODD_LOT`).

Provides lawful multi-market OHLCV synchronization (Yahoo Finance v8 Chart API + cached VN30 Parquet snapshot)
with Point-in-Time `USD/VND` (`VND=X`) conversion so micro-capital accounts (e.g., `100,000 VND`) can trade
fractional global ETFs/equities/crypto alongside `1`-share Vietnam odd-lots without currency look-ahead bias.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.data import SnapshotManager
from vn_rsi.v7_production.tv_market_feed import TradingViewFeedEngine


@dataclass(frozen=True)
class AssetSpec:
    symbol: str
    yahoo_ticker: str
    market_pool: str  # US_MACRO_MSCI | SAFE_HAVEN_MACRO | CRYPTO_SPOT_24_7 | VN_HOSE_ODD_LOT | MACRO_INDEX
    currency: str  # USD | VND | INDEX
    allow_fractional: bool
    min_lot_units: float  # 0.0001 for fractional USD/Crypto, 1.0 for VN Odd-Lot
    min_order_vnd: float  # Minimum practical ticket notional in VND
    one_way_cost_bps: float  # Realistic commission + half-spread bps for micro orders
    sell_tax_bps: float  # 10.0 bps statutory VN sell tax; 0.0 bps US/Crypto/ETF
    settlement_days: int  # 0 for intraday/fractional scalp, 3 for VN T+2.5 EOD hold
    allow_same_day_exit: bool
    display_name: str


GLOBAL_ASSET_SPECS: tuple[AssetSpec, ...] = (
    # Pool 1: US Macro, S&P 500 (SPY), Nasdaq (QQQ), MSCI Global/EM Capital Benchmarks & Liquid Leaders
    AssetSpec("SPY", "SPY", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 3.0, 0.0, 0, True, "SPDR S&P 500 ETF"),
    AssetSpec("QQQ", "QQQ", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 3.0, 0.0, 0, True, "Invesco Nasdaq-100 ETF"),
    AssetSpec("URTH", "URTH", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 4.0, 0.0, 0, True, "iShares MSCI World ETF"),
    AssetSpec("ACWI", "ACWI", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 4.0, 0.0, 0, True, "iShares MSCI ACWI ETF"),
    AssetSpec("EEM", "EEM", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 4.5, 0.0, 0, True, "iShares MSCI Emerging Markets"),
    AssetSpec("MSCI", "MSCI", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 5.0, 0.0, 0, True, "MSCI Inc."),
    AssetSpec("NVDA", "NVDA", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 4.0, 0.0, 0, True, "NVIDIA Corp."),
    AssetSpec("MSFT", "MSFT", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 3.5, 0.0, 0, True, "Microsoft Corp."),
    AssetSpec("AAPL", "AAPL", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 3.5, 0.0, 0, True, "Apple Inc."),
    AssetSpec("GOOGL", "GOOGL", "US_MACRO_MSCI", "USD", True, 0.000001, 2_000.0, 3.5, 0.0, 0, True, "Alphabet Inc."),
    # Pool 2: Defensive Safe-Haven Macro (Gold, Silver, Defensive US Healthcare Low-Beta)
    AssetSpec("GLD", "GLD", "SAFE_HAVEN_MACRO", "USD", True, 0.000001, 2_000.0, 3.0, 0.0, 0, True, "SPDR Gold Shares (XAU Proxy)"),
    AssetSpec("SLV", "SLV", "SAFE_HAVEN_MACRO", "USD", True, 0.000001, 2_000.0, 4.5, 0.0, 0, True, "iShares Silver Trust"),
    AssetSpec("XLV", "XLV", "SAFE_HAVEN_MACRO", "USD", True, 0.000001, 2_000.0, 3.0, 0.0, 0, True, "Health Care Select Sector SPDR"),
    # Pool 3: 24/7 Spot Crypto Majors (Zero Leverage, T+0 Instant Settlement, 1e-8 Satoshi precision)
    AssetSpec("BTC", "BTC-USD", "CRYPTO_SPOT_24_7", "USD", True, 1e-8, 2_000.0, 10.0, 0.0, 0, True, "Bitcoin Spot (BTC/USD)"),
    AssetSpec("ETH", "ETH-USD", "CRYPTO_SPOT_24_7", "USD", True, 1e-7, 2_000.0, 10.0, 0.0, 0, True, "Ethereum Spot (ETH/USD)"),
    AssetSpec("SOL", "SOL-USD", "CRYPTO_SPOT_24_7", "USD", True, 1e-6, 2_000.0, 12.0, 0.0, 0, True, "Solana Spot (SOL/USD)"),
    # Pool 4: Vietnam HOSE Liquid Affordable Leaders (Odd-Lot 1-Share Capable, VSDC T+2.5)
    AssetSpec("HPG", "HPG.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 15_000.0, 40.0, 10.0, 3, False, "Hòa Phát Group (HOSE)"),
    AssetSpec("SSI", "SSI.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 15_000.0, 40.0, 10.0, 3, False, "Chứng khoán SSI (HOSE)"),
    AssetSpec("VND", "VND.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 14_000.0, 42.0, 10.0, 3, False, "VNDirect Securities (HOSE)"),
    AssetSpec("MBB", "MBB.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 15_000.0, 40.0, 10.0, 3, False, "MB Bank (HOSE)"),
    AssetSpec("ACB", "ACB.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 15_000.0, 40.0, 10.0, 3, False, "Ngân hàng Á Châu (HOSE)"),
    AssetSpec("TCB", "TCB.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 18_000.0, 40.0, 10.0, 3, False, "Techcombank (HOSE)"),
    AssetSpec("VPB", "VPB.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 18_000.0, 40.0, 10.0, 3, False, "VPBank (HOSE)"),
    AssetSpec("VIB", "VIB.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 14_000.0, 42.0, 10.0, 3, False, "Ngân hàng Quốc Tế VIB (HOSE)"),
    AssetSpec("POW", "POW.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 13_000.0, 42.0, 10.0, 3, False, "PV Power (HOSE)"),
    AssetSpec("FPT", "FPT.VN", "VN_HOSE_ODD_LOT", "VND", False, 1.0, 95_000.0, 38.0, 10.0, 3, False, "FPT Corp (HOSE)"),
)

SPEC_BY_SYMBOL: dict[str, AssetSpec] = {s.symbol: s for s in GLOBAL_ASSET_SPECS}
MARKET_POOLS: tuple[str, ...] = (
    "US_MACRO_MSCI",
    "SAFE_HAVEN_MACRO",
    "CRYPTO_SPOT_24_7",
    "VN_HOSE_ODD_LOT",
)


@dataclass
class MultiMarketBundle:
    bars_by_symbol: dict[str, pd.DataFrame]
    vix_series: pd.Series
    usdvnd_series: pd.Series
    vnindex_series: pd.Series
    is_synthetic: bool
    date_min: str
    date_max: str
    manifest: dict[str, Any]


class MultiMarketFeedSynchronizer:
    """Fetches, aligns, and caches real empirical multi-market OHLCV + FX + VIX (`2019–2026`)."""

    def __init__(self, repo_root: Path, rate_limit_seconds: float = 0.08) -> None:
        self.repo_root = Path(repo_root)
        self.cache_dir = self.repo_root / "data/snapshots/v81_multimarket_real_snapshot"
        self.vn_snap_root = self.repo_root / "data/snapshots"
        self.tv_feed = TradingViewFeedEngine(rate_limit_seconds=rate_limit_seconds)

    def sync_or_load(
        self,
        start_date: str = "2019-01-02",
        end_date: str | None = None,
        force_refresh: bool = False,
        verbose: bool = False,
    ) -> MultiMarketBundle:
        end_str = end_date or datetime.now(UTC).date().isoformat()
        bars_parquet = self.cache_dir / "multimarket_bars.parquet"
        macro_parquet = self.cache_dir / "macro_aux.parquet"
        manifest_path = self.cache_dir / "manifest.json"

        has_cache = bars_parquet.exists() and macro_parquet.exists() and manifest_path.exists()
        if (not force_refresh) and has_cache:
            if verbose:
                print("  [Feed] Đang nạp nhanh bộ nhớ đệm Parquet đa thị trường...", file=sys.stderr, flush=True)
            return self._load_cached(bars_parquet, macro_parquet, manifest_path)

        # Fast incremental tail refresh (~25 recent days) when cache already exists!
        fetch_start = start_date
        cached_bars_df: pd.DataFrame | None = None
        cached_macro_df: pd.DataFrame | None = None
        if force_refresh and has_cache:
            try:
                cached_bars_df = pd.read_parquet(bars_parquet)
                cached_macro_df = pd.read_parquet(macro_parquet)
                max_dt = pd.to_datetime(cached_bars_df["date"]).max()
                fetch_start = (max_dt - timedelta(days=20)).date().isoformat()
                if verbose:
                    print(
                        f"  [Feed] Đồng bộ tăng trưởng nhanh từ {fetch_start} -> {end_str} (kế thừa cache 2019–2026)...",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception:
                cached_bars_df = None
                cached_macro_df = None
                fetch_start = start_date

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        frames: list[pd.DataFrame] = []
        if cached_bars_df is not None and not cached_bars_df.empty:
            frames.append(
                cached_bars_df[
                    ["date", "symbol", "market_pool", "currency", "open", "high", "low", "close", "volume"]
                ].copy()
            )
        fetched_global = 0

        # 1. Load Vietnam equities + VNINDEX from existing verified real snapshot first
        vn_bars_map: dict[str, pd.DataFrame] = {}
        vnindex_s = pd.Series(dtype=float)
        if (self.vn_snap_root / "vn_real_v7_snapshot").exists():
            vn_snap = SnapshotManager(self.vn_snap_root).load_snapshot("vn_real_v7_snapshot")
            for sym_v, grp in vn_snap.bars.groupby("symbol"):
                vn_bars_map[str(sym_v)] = grp.sort_values("date").copy()
            if not vn_snap.benchmark.empty:
                bm = vn_snap.benchmark.sort_values("date")
                vnindex_s = pd.Series(
                    bm["close"].to_numpy(dtype=float),
                    index=pd.to_datetime(bm["date"]).dt.normalize(),
                )

        # 2. Fetch FX (`VND=X`) and `^VIX`
        if verbose:
            print("  [Feed] Quét tỷ giá USD/VND (VND=X) & chỉ số biến động ^VIX...", file=sys.stderr, flush=True)
        fx_df = self.tv_feed._fetch_yahoo_chart("VND=X", fetch_start, end_str)
        time.sleep(self.tv_feed.rate_limit_seconds)
        vix_df = self.tv_feed._fetch_yahoo_chart("^VIX", fetch_start, end_str)
        time.sleep(self.tv_feed.rate_limit_seconds)

        # 3. Fetch Global ETFs / Stocks / Gold / Crypto & merge VN Odd-Lot Leaders
        global_specs = [s for s in GLOBAL_ASSET_SPECS if s.market_pool != "VN_HOSE_ODD_LOT"]
        g_idx = 0
        for spec in GLOBAL_ASSET_SPECS:
            if spec.market_pool == "VN_HOSE_ODD_LOT" and spec.symbol in vn_bars_map:
                vdf = vn_bars_map[spec.symbol]
                sub = pd.DataFrame(
                    {
                        "date": pd.to_datetime(vdf["date"]).dt.normalize(),
                        "symbol": spec.symbol,
                        "market_pool": spec.market_pool,
                        "currency": "VND",
                        "open": vdf["open"].astype(float),
                        "high": vdf["high"].astype(float),
                        "low": vdf["low"].astype(float),
                        "close": vdf["close"].astype(float),
                        "volume": vdf["volume"].astype(float),
                    }
                )
                frames.append(sub.sort_values("date").drop_duplicates("date"))
                continue

            g_idx += 1
            if verbose:
                print(
                    f"  [Feed {g_idx:02d}/{len(global_specs):02d}] {spec.symbol:5s} ({spec.market_pool})...",
                    file=sys.stderr,
                    flush=True,
                )
            gdf = self.tv_feed._fetch_yahoo_chart(spec.yahoo_ticker, fetch_start, end_str)
            time.sleep(self.tv_feed.rate_limit_seconds)
            min_rows = 1 if cached_bars_df is not None else 100
            if gdf is not None and len(gdf) >= min_rows:
                fetched_global += 1
                sub = pd.DataFrame(
                    {
                        "date": pd.to_datetime(gdf["date"]).dt.normalize(),
                        "symbol": spec.symbol,
                        "market_pool": spec.market_pool,
                        "currency": spec.currency,
                        "open": gdf["open"].astype(float),
                        "high": gdf["high"].astype(float),
                        "low": gdf["low"].astype(float),
                        "close": gdf["close"].astype(float),
                        "volume": gdf["volume"].astype(float),
                    }
                )
                frames.append(sub.sort_values("date").drop_duplicates("date"))

        is_synth = False
        if fetched_global < 6 and cached_bars_df is None:
            # Offline deterministic fallback only if network AND local cache are completely unavailable
            frames.extend(self._build_offline_global_fallback(start_date, end_str))
            is_synth = True

        all_bars = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["symbol", "date"])
            .drop_duplicates(subset=["symbol", "date"], keep="last")
            .reset_index(drop=True)
        )
        all_dates = pd.DatetimeIndex(sorted(all_bars["date"].unique()))

        fx_parts: list[pd.Series] = []
        vix_parts: list[pd.Series] = []
        if cached_macro_df is not None and not cached_macro_df.empty:
            c_idx = pd.to_datetime(cached_macro_df["date"]).dt.normalize()
            if "usdvnd" in cached_macro_df:
                fx_parts.append(pd.Series(cached_macro_df["usdvnd"].to_numpy(dtype=float), index=c_idx))
            if "vix" in cached_macro_df:
                vix_parts.append(pd.Series(cached_macro_df["vix"].to_numpy(dtype=float), index=c_idx))

        if fx_df is not None and not fx_df.empty:
            fx_parts.append(
                pd.Series(fx_df["close"].to_numpy(dtype=float), index=pd.to_datetime(fx_df["date"]).dt.normalize())
            )
        if fx_parts:
            fx_s = pd.concat(fx_parts).groupby(level=0).last().reindex(all_dates).ffill().bfill()
            fx_s = fx_s.where((fx_s >= 20_000.0) & (fx_s <= 30_000.0)).ffill().bfill().fillna(25_400.0)
        else:
            fx_s = pd.Series(25_400.0, index=all_dates)

        if vix_df is not None and not vix_df.empty:
            vix_parts.append(
                pd.Series(vix_df["close"].to_numpy(dtype=float), index=pd.to_datetime(vix_df["date"]).dt.normalize())
            )
        if vix_parts:
            vix_s = pd.concat(vix_parts).groupby(level=0).last().reindex(all_dates).ffill().bfill().fillna(18.0)
        else:
            vix_s = pd.Series(18.0, index=all_dates)

        if vnindex_s.empty:
            vnindex_s = pd.Series(1250.0, index=all_dates)
        else:
            vnindex_s = vnindex_s.groupby(level=0).last().reindex(all_dates).ffill().bfill().fillna(1250.0)

        # Attach causal Point-in-Time VND prices (`close_vnd`, `open_vnd`, `high_vnd`, `low_vnd`)
        fx_map = fx_s.to_dict()
        fx_col = all_bars["date"].map(lambda d: float(fx_map.get(pd.Timestamp(d), 25_400.0)))
        mult = np.where(all_bars["currency"] == "USD", fx_col, 1.0)
        all_bars["fx_usdvnd"] = np.where(all_bars["currency"] == "USD", fx_col, 1.0)
        all_bars["open_vnd"] = all_bars["open"] * mult
        all_bars["high_vnd"] = all_bars["high"] * mult
        all_bars["low_vnd"] = all_bars["low"] * mult
        all_bars["close_vnd"] = all_bars["close"] * mult

        macro_df = pd.DataFrame(
            {
                "date": all_dates,
                "vix": vix_s.to_numpy(dtype=float),
                "usdvnd": fx_s.to_numpy(dtype=float),
                "vnindex": vnindex_s.to_numpy(dtype=float),
            }
        )

        all_bars.to_parquet(bars_parquet, index=False)
        macro_df.to_parquet(macro_parquet, index=False)
        manifest = {
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "is_synthetic": is_synth,
            "symbols_count": int(all_bars["symbol"].nunique()),
            "total_bars": int(len(all_bars)),
            "date_min": str(all_dates.min().date()),
            "date_max": str(all_dates.max().date()),
            "pools": list(MARKET_POOLS),
            "specs": [asdict(s) for s in GLOBAL_ASSET_SPECS if s.symbol in set(all_bars["symbol"].unique())],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return self._load_cached(bars_parquet, macro_parquet, manifest_path)

    def _load_cached(self, bars_parquet: Path, macro_parquet: Path, manifest_path: Path) -> MultiMarketBundle:
        all_bars = pd.read_parquet(bars_parquet)
        all_bars["date"] = pd.to_datetime(all_bars["date"]).dt.normalize()
        macro_df = pd.read_parquet(macro_parquet)
        macro_idx = pd.to_datetime(macro_df["date"]).dt.normalize()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        bars_by_sym = {
            str(sym): grp.sort_values("date").reset_index(drop=True)
            for sym, grp in all_bars.groupby("symbol")
        }
        return MultiMarketBundle(
            bars_by_symbol=bars_by_sym,
            vix_series=pd.Series(macro_df["vix"].to_numpy(dtype=float), index=macro_idx),
            usdvnd_series=pd.Series(macro_df["usdvnd"].to_numpy(dtype=float), index=macro_idx),
            vnindex_series=pd.Series(macro_df["vnindex"].to_numpy(dtype=float), index=macro_idx),
            is_synthetic=bool(manifest.get("is_synthetic", False)),
            date_min=str(manifest.get("date_min", "")),
            date_max=str(manifest.get("date_max", "")),
            manifest=manifest,
        )

    @staticmethod
    def _build_offline_global_fallback(start_date: str, end_date: str) -> list[pd.DataFrame]:
        rng = np.random.default_rng(20260801)
        dates = pd.bdate_range(start=start_date, end=end_date)
        out: list[pd.DataFrame] = []
        for spec in GLOBAL_ASSET_SPECS:
            if spec.market_pool == "VN_HOSE_ODD_LOT":
                continue
            base_px = 450.0 if spec.symbol == "SPY" else (220.0 if spec.symbol == "GLD" else 45_000.0)
            rets = rng.normal(0.00045, 0.011 if spec.market_pool != "CRYPTO_SPOT_24_7" else 0.026, size=len(dates))
            close = base_px * np.cumprod(1.0 + rets)
            spread = np.abs(rng.normal(0.008, 0.004, size=len(dates)))
            open_p = close * (1.0 + rng.normal(0.0, 0.003, size=len(dates)))
            high = np.maximum(open_p, close) * (1.0 + spread)
            low = np.minimum(open_p, close) * (1.0 - spread)
            out.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "symbol": spec.symbol,
                        "market_pool": spec.market_pool,
                        "currency": spec.currency,
                        "open": open_p,
                        "high": high,
                        "low": low,
                        "close": close,
                        "volume": 1e7,
                    }
                )
            )
        return out
