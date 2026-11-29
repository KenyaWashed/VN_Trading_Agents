"""Unit, Causal Shift-Invariance, CPPI Fault-Tolerance, & Py/JS Parity Tests for `MAVE-Q v8.1` & `v9.0`."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from vn_rsi.models.maveq_v9_research import (
    DEFAULT_V9_CHAMPION,
    V9MultiMarketEngine,
    compute_causal_asset_features,
)
from vn_rsi.v8_multimarket import (
    LiveNewsMacroHarvester,
    MultiMarketBundle,
    MultiMarketMicroBroker,
    ScalpSignalTicket,
    SelfLearningMarketAllocator,
    build_causal_macro_panel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_multimarket_bundle(n_days: int = 180) -> MultiMarketBundle:
    rng = np.random.default_rng(202609)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    fx = pd.Series(24_500.0 + np.linspace(0.0, 900.0, n_days), index=dates)
    vix = pd.Series(17.5 + 2.0 * np.sin(np.linspace(0.0, 8.0, n_days)), index=dates)
    vnidx = pd.Series(1_080.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.008, n_days)), index=dates)

    bars_by_sym: dict[str, pd.DataFrame] = {}
    configs = [
        ("SPY", "US_MACRO_MSCI", "USD", 420.0, 0.0007, 0.009),
        ("URTH", "US_MACRO_MSCI", "USD", 118.0, 0.0006, 0.008),
        ("EEM", "US_MACRO_MSCI", "USD", 40.0, 0.0004, 0.010),
        ("GLD", "SAFE_HAVEN_MACRO", "USD", 185.0, 0.0006, 0.007),
        ("BTC", "CRYPTO_SPOT_24_7", "USD", 42_000.0, 0.0012, 0.022),
        ("HPG", "VN_HOSE_ODD_LOT", "VND", 26_000.0, 0.0006, 0.016),
    ]
    for sym, pool, cur, base_px, mu, sig in configs:
        rets = rng.normal(mu, sig, n_days)
        close = base_px * np.cumprod(1.0 + rets)
        open_p = close * (1.0 + rng.normal(0.0, sig * 0.35, n_days))
        high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.004, 0.003, n_days)))
        low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.005, 0.003, n_days)))
        mult = fx.to_numpy() if cur == "USD" else np.ones(n_days)
        bars_by_sym[sym] = pd.DataFrame(
            {
                "date": dates,
                "symbol": sym,
                "market_pool": pool,
                "currency": cur,
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": np.full(n_days, 1_000_000.0),
                "open_vnd": open_p * mult,
                "high_vnd": high * mult,
                "low_vnd": low * mult,
                "close_vnd": close * mult,
            }
        )

    return MultiMarketBundle(
        bars_by_symbol=bars_by_sym,
        vix_series=vix,
        usdvnd_series=fx,
        vnindex_series=vnidx,
        is_synthetic=True,
        date_min=str(dates[0].date()),
        date_max=str(dates[-1].date()),
        manifest={"symbols_count": len(bars_by_sym), "total_bars": len(bars_by_sym) * n_days},
    )


def test_causal_asset_features_and_macro_panel_shift_invariance() -> None:
    """Perturbing bars strictly after cutoff `t_cut` must have zero effect (`atol = 1e-9`) at or before `t_cut`."""
    b1 = _make_synthetic_multimarket_bundle(180)
    b2 = _make_synthetic_multimarket_bundle(180)
    cut_idx = 140
    cut_date = str(b1.bars_by_symbol["SPY"].iloc[cut_idx]["date"].date())

    # Apply extreme 50x future shock strictly after `cut_idx`
    for sym, df2 in b2.bars_by_symbol.items():
        for col in ("open", "high", "low", "close", "open_vnd", "high_vnd", "low_vnd", "close_vnd"):
            df2.loc[df2.index > cut_idx, col] *= 50.0 if sym != "BTC" else 0.02
    b2.vix_series.iloc[cut_idx + 1 :] = 85.0
    b2.vnindex_series.iloc[cut_idx + 1 :] *= 0.2

    f1 = compute_causal_asset_features(b1.bars_by_symbol["SPY"]).iloc[: cut_idx + 1]
    f2 = compute_causal_asset_features(b2.bars_by_symbol["SPY"]).iloc[: cut_idx + 1]
    for col in ("rsi2", "ibs", "atr_pct", "sma5_vnd", "sma50", "sma120", "v9_conviction"):
        np.testing.assert_allclose(f1[col].to_numpy(), f2[col].to_numpy(), atol=1e-9)

    m1 = build_causal_macro_panel(b1).loc[:cut_date]
    m2 = build_causal_macro_panel(b2).loc[:cut_date]
    for col in m1.columns:
        np.testing.assert_allclose(m1[col].to_numpy(), m2[col].to_numpy(), atol=1e-9)

    eng1 = V9MultiMarketEngine(b1, DEFAULT_V9_CHAMPION)
    eng2 = V9MultiMarketEngine(b2, DEFAULT_V9_CHAMPION)
    alloc1 = SelfLearningMarketAllocator()
    alloc2 = SelfLearningMarketAllocator()
    tks1, dec1 = eng1.generate_tickets_for_next_session(as_of_date=cut_date, allocator=alloc1, capital_vnd=100_000.0)
    tks2, dec2 = eng2.generate_tickets_for_next_session(as_of_date=cut_date, allocator=alloc2, capital_vnd=100_000.0)
    assert [t.to_dict() for t in tks1] == [t.to_dict() for t in tks2]
    assert dec1 == dec2


def test_news_rumor_discount_and_market_router() -> None:
    """Anti-sycophancy news scorer must discount rumor/pump headlines and shift to Safe-Haven on VIX panic."""
    s_rumor, sh_r, disc_r = LiveNewsMacroHarvester.score_headline(
        "Tin đồn đội lái phím hàng x2 trần liên tục tuần tới"
    )
    assert disc_r is True
    assert s_rumor < 0.0
    assert sh_r >= 0.0

    s_panic, sh_p, disc_p = LiveNewsMacroHarvester.score_headline(
        "Global recession panic and tariff shock spark flight to gold safe haven"
    )
    assert disc_p is False
    assert s_panic < 0.0
    assert sh_p > 0.25

    alloc = SelfLearningMarketAllocator()
    decs_panic = alloc.decide_markets(
        macro_snapshot={"spy_above_ma50": 0.0, "spy_above_ma150": 0.0, "vix": 34.0, "gld_ret20": 0.05},
        capital_vnd=100_000.0,
        live_news_digest={"global_msci_spy_sentiment": -0.35, "safe_haven_demand": 0.55},
    )
    assert decs_panic[0].pool == "SAFE_HAVEN_MACRO"
    assert decs_panic[0].status == "DEFENSIVE_ROTATION"


def test_micro_100k_vnd_fractional_and_vn_odd_lot_t25() -> None:
    """Verify 100,000 VND account executes fractional SPY/BTC same-day scalps and enforces 3-bar T+2.5 on 1-share HPG."""
    broker = MultiMarketMicroBroker(initial_capital_vnd=100_000.0, max_positions=3, base_risk_per_trade_pct=0.02)

    # Day 0: Fill fractional SPY intraday scalp + 1-share HPG odd-lot
    t_spy = ScalpSignalTicket(
        symbol="SPY",
        market_pool="US_MACRO_MSCI",
        signal_date="2025-01-02",
        entry_limit_vnd=14_000_000.0,
        tp1_vnd=14_090_000.0,
        tp2_vnd=14_180_000.0,
        tp3_vnd=14_280_000.0,
        sl_vnd=13_500_000.0,
        sma5_vnd=14_150_000.0,
        alpha_conviction=1.5,
    )
    t_hpg = ScalpSignalTicket(
        symbol="HPG",
        market_pool="VN_HOSE_ODD_LOT",
        signal_date="2025-01-02",
        entry_limit_vnd=25_000.0,
        tp1_vnd=26_000.0,
        tp2_vnd=27_000.0,
        tp3_vnd=28_000.0,
        sl_vnd=23_500.0,
        sma5_vnd=25_800.0,
        alpha_conviction=1.2,
    )
    broker.step_day(
        day_idx=0,
        date_str="2025-01-03",
        bars_today_vnd={
            "SPY": {"open_vnd": 14_020_000.0, "high_vnd": 14_320_000.0, "low_vnd": 13_980_000.0, "close_vnd": 14_300_000.0, "sma5_vnd": 14_100_000.0},
            "HPG": {"open_vnd": 25_100.0, "high_vnd": 26_500.0, "low_vnd": 24_900.0, "close_vnd": 26_200.0, "sma5_vnd": 25_800.0},
        },
        pending_tickets=[t_spy, t_hpg],
    )
    assert broker.event_counts["TP1_INTRADAY"] == 1
    assert broker.event_counts["TP2_INTRADAY"] == 1
    assert broker.event_counts["TP3_INTRADAY"] == 1
    assert "HPG" in broker.positions
    assert broker.positions["HPG"].units == 1.0

    # Day 1 & Day 2: HPG hits SL/TP intraday, MUST remain locked under VSDC T+2.5 (`held_bars < 3`)
    for d_i, d_s in ((1, "2025-01-06"), (2, "2025-01-07")):
        broker.step_day(
            day_idx=d_i,
            date_str=d_s,
            bars_today_vnd={"HPG": {"open_vnd": 24_000.0, "high_vnd": 26_800.0, "low_vnd": 23_000.0, "close_vnd": 25_500.0, "sma5_vnd": 25_600.0}},
            pending_tickets=[],
        )
    assert "HPG" in broker.positions
    assert broker.event_counts["VN_T25_LOCKED_HOLD"] == 2

    # Day 3 (`held_bars == 3`): HPG becomes available and harvests 1-share odd-lot cleanly at TP1_SWING
    broker.step_day(
        day_idx=3,
        date_str="2025-01-08",
        bars_today_vnd={"HPG": {"open_vnd": 25_800.0, "high_vnd": 26_600.0, "low_vnd": 25_600.0, "close_vnd": 26_400.0, "sma5_vnd": 25_900.0}},
        pending_tickets=[],
    )
    assert "HPG" not in broker.positions
    assert broker.event_counts["TP1_SWING"] == 1


def test_cppi_10pct_fault_tolerance_under_crash_stress() -> None:
    """CPPI quadratic drawdown shield must strictly bound MaxDD <= 10.0% across repeated SL shocks on 100k VND."""
    broker = MultiMarketMicroBroker(
        initial_capital_vnd=100_000.0,
        max_positions=2,
        max_dd_ceiling=0.085,
        base_risk_per_trade_pct=0.018,
        enable_cppi_shield=True,
    )
    px = 10_000_000.0
    for idx in range(25):
        tkt = ScalpSignalTicket(
            symbol="SPY",
            market_pool="US_MACRO_MSCI",
            signal_date=f"2025-02-{idx+1:02d}",
            entry_limit_vnd=px,
            tp1_vnd=px * 1.02,
            tp2_vnd=px * 1.04,
            tp3_vnd=px * 1.06,
            sl_vnd=px * 0.96,
            sma5_vnd=px * 1.01,
            alpha_conviction=1.0,
        )
        # Adversarial stop-loss hit every single day
        broker.step_day(
            day_idx=idx,
            date_str=f"2025-03-{idx+1:02d}",
            bars_today_vnd={"SPY": {"open_vnd": px, "high_vnd": px * 1.002, "low_vnd": px * 0.94, "close_vnd": px * 0.95, "sma5_vnd": px}},
            pending_tickets=[tkt],
        )
        px *= 0.97

    sm = broker.summary()
    assert sm["fault_tolerance_10pct_pass"] is True
    assert sm["max_drawdown_pct"] >= -10.0
    assert broker.event_counts["SKIPPED_CPPI_SHIELD"] > 0


def test_python_js_multimarket_micro_parity_and_web_backtester() -> None:
    """Verify exact Python-to-JavaScript parity (`atol <= 1 VND`) on 100,000 VND and live bundle >90% win rate."""
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required for Py-JS parity verification"

    days = [
        {
            "date": "2025-01-02",
            "barsBySymbol": {
                "SPY": {"open_vnd": 14_000_000.0, "high_vnd": 14_260_000.0, "low_vnd": 13_950_000.0, "close_vnd": 14_250_000.0, "sma5_vnd": 14_100_000.0},
                "BTC": {"open_vnd": 2_400_000_000.0, "high_vnd": 2_435_000_000.0, "low_vnd": 2_380_000_000.0, "close_vnd": 2_410_000_000.0, "sma5_vnd": 2_420_000_000.0},
            },
            "pendingTickets": [
                {
                    "symbol": "SPY",
                    "market_pool": "US_MACRO_MSCI",
                    "signal_date": "2025-01-01",
                    "entry_limit_vnd": 13_980_000.0,
                    "tp1_vnd": 14_070_000.0,
                    "tp2_vnd": 14_150_000.0,
                    "tp3_vnd": 14_230_000.0,
                    "sl_vnd": 13_500_000.0,
                    "sma5_vnd": 14_100_000.0,
                    "alpha_conviction": 1.4,
                    "max_hold_bars": 18,
                    "tranche1_frac": 0.25,
                },
                {
                    "symbol": "BTC",
                    "market_pool": "CRYPTO_SPOT_24_7",
                    "signal_date": "2025-01-01",
                    "entry_limit_vnd": 2_390_000_000.0,
                    "tp1_vnd": 2_415_000_000.0,
                    "tp2_vnd": 2_445_000_000.0,
                    "tp3_vnd": 2_475_000_000.0,
                    "sl_vnd": 2_280_000_000.0,
                    "sma5_vnd": 2_420_000_000.0,
                    "alpha_conviction": 1.2,
                    "max_hold_bars": 18,
                    "tranche1_frac": 0.25,
                },
            ],
        },
        {
            "date": "2025-01-03",
            "barsBySymbol": {
                "SPY": {"open_vnd": 14_260_000.0, "high_vnd": 14_320_000.0, "low_vnd": 14_200_000.0, "close_vnd": 14_290_000.0, "sma5_vnd": 14_150_000.0},
                "BTC": {"open_vnd": 2_420_000_000.0, "high_vnd": 2_460_000_000.0, "low_vnd": 2_410_000_000.0, "close_vnd": 2_455_000_000.0, "sma5_vnd": 2_430_000_000.0},
            },
            "pendingTickets": [],
        },
        {
            "date": "2025-01-06",
            "barsBySymbol": {
                "SPY": {"open_vnd": 14_290_000.0, "high_vnd": 14_310_000.0, "low_vnd": 14_250_000.0, "close_vnd": 14_300_000.0, "sma5_vnd": 14_200_000.0},
                "BTC": {"open_vnd": 2_455_000_000.0, "high_vnd": 2_490_000_000.0, "low_vnd": 2_440_000_000.0, "close_vnd": 2_480_000_000.0, "sma5_vnd": 2_440_000_000.0},
            },
            "pendingTickets": [],
        },
    ]

    py_broker = MultiMarketMicroBroker(
        initial_capital_vnd=100_000.0,
        max_positions=3,
        max_dd_ceiling=0.085,
        base_risk_per_trade_pct=0.0165,
    )
    for idx, d in enumerate(days):
        tks = [ScalpSignalTicket(**t) for t in d["pendingTickets"]]
        py_broker.step_day(day_idx=idx, date_str=d["date"], bars_today_vnd=d["barsBySymbol"], pending_tickets=tks)
    py_sm = py_broker.summary()

    js_path = (REPO_ROOT / "site/js/v7_bracket_backtester.js").as_posix()
    candles_path = (REPO_ROOT / "site/data/market_candles.json").as_posix()
    node_code = f"""
const fs = require('fs');
const bt = require('{js_path}');
const days = {json.dumps(days)};
const sim = bt.simulateMultiMarketMicroSeries(days, null, {{
  initialCapitalVnd: 100000,
  maxPositions: 3,
  maxDdCeiling: 0.085,
  baseRiskPct: 0.0165
}});
let liveBt = null;
if (fs.existsSync('{candles_path}')) {{
  const mc = JSON.parse(fs.readFileSync('{candles_path}', 'utf8'));
  liveBt = bt.runBacktest('MAVE-Q_v81_MULTIMARKET', [], {{
    initialCapitalVnd: 100000,
    startDate: '2020-01-01',
    endDate: '2026-12-31',
    allCandlesBySymbol: mc.candles,
    assetSpecs: mc.asset_specs
  }});
}}
console.log(JSON.stringify({{
  simFinalNav: sim.finalNavVnd,
  simExits: sim.tradesClosed,
  simWinRate: sim.winRatePct,
  liveFinalNav: liveBt ? liveBt.finalNavVnd : null,
  liveWinRate: liveBt ? liveBt.winRatePct : null,
  liveMaxDd: liveBt ? liveBt.maxDrawdownPct : null,
  liveMs: liveBt ? liveBt.elapsedMs : null
}}));
"""
    proc = subprocess.run([node_bin, "-e", node_code], capture_output=True, text=True, check=True)
    js_out = json.loads(proc.stdout.strip())

    assert abs(js_out["simFinalNav"] - py_sm["final_nav_vnd"]) <= 1.0
    assert js_out["simExits"] == py_sm["total_exits"]
    assert abs(js_out["simWinRate"] - py_sm["exit_win_rate_pct"]) <= 0.05

    if js_out["liveFinalNav"] is not None:
        assert js_out["liveFinalNav"] > 125_000
        assert js_out["liveWinRate"] >= 90.0
        assert js_out["liveMaxDd"] >= -10.0
        assert js_out["liveMs"] < 500.0
