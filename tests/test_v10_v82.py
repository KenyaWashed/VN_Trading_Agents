"""Tests for Research `MAVE-Q v10` (FAGO) and Production `v8.2` (Momentum-Rotation Autopilot)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from vn_rsi.research_v10 import (
    BookSpec,
    RiskDial,
    build_book_weights,
    build_price_panel,
    cscv_pbo,
    deflated_sharpe_ratio,
    max_growth_multiple,
    perf_stats,
    probability_drawdown_exceeds,
    required_sharpe,
    rolling_covariances,
    run_backtest,
    walk_forward_selection,
)
from vn_rsi.v8_multimarket import MultiMarketBundle
from vn_rsi.v82_production import (
    PRESETS,
    AccountState,
    MomentumRotationAutopilot,
    target_weights_row,
)

SYMS = [
    ("SPY", "US_MACRO_MSCI", 420.0, 0.0006, 0.010),
    ("QQQ", "US_MACRO_MSCI", 350.0, 0.0008, 0.013),
    ("GLD", "SAFE_HAVEN_MACRO", 180.0, 0.0003, 0.008),
    ("BTC", "CRYPTO_SPOT_24_7", 30_000.0, 0.0015, 0.030),
    ("ETH", "CRYPTO_SPOT_24_7", 2_000.0, 0.0012, 0.040),
]


def _bundle(n_days: int = 520, shock_after: int | None = None, seed: int = 7) -> MultiMarketBundle:
    rng = np.random.default_rng(seed)
    shock_rng = np.random.default_rng(seed + 1000)
    dates = pd.bdate_range("2019-01-01", periods=n_days)
    fx = pd.Series(24_000.0, index=dates)
    bars: dict[str, pd.DataFrame] = {}
    for sym, pool, px0, mu, sig in SYMS:
        rets = rng.normal(mu, sig, n_days)
        noise = rng.normal(0.0, sig * 0.3, n_days)
        if shock_after is not None:
            rets[shock_after + 1 :] = shock_rng.normal(-0.02, 0.08, n_days - shock_after - 1)
        close = px0 * np.cumprod(1.0 + rets)
        open_ = close / (1.0 + noise)
        bars[sym] = pd.DataFrame(
            {
                "date": dates, "symbol": sym, "market_pool": pool, "currency": "USD",
                "open": open_, "high": np.maximum(open_, close) * 1.004, "low": np.minimum(open_, close) * 0.996,
                "close": close, "volume": 1e6,
                "open_vnd": open_ * 24_000.0, "high_vnd": np.maximum(open_, close) * 1.004 * 24_000.0,
                "low_vnd": np.minimum(open_, close) * 0.996 * 24_000.0, "close_vnd": close * 24_000.0,
            }
        )
    return MultiMarketBundle(bars, pd.Series(18.0, index=dates), fx, pd.Series(1200.0, index=dates), True,
                             str(dates[0].date()), str(dates[-1].date()), {})


# ----------------------------------------------------------------------------- feasibility
def test_feasibility_certificate_math() -> None:
    s = required_sharpe(10.0, 0.30)
    assert s == pytest.approx(math.sqrt(2 * math.log(10.0) / 0.30), rel=1e-12)
    assert s == pytest.approx(3.918, abs=1e-3)
    # inverse relationship
    assert max_growth_multiple(s, 0.30) == pytest.approx(10.0, rel=1e-9)
    # +20%/month needs almost the same Sharpe as 10x/yr
    assert required_sharpe(1.2**12, 0.30) == pytest.approx(3.819, abs=1e-3)
    assert probability_drawdown_exceeds(1.0, 0.5) == pytest.approx(0.5)
    assert probability_drawdown_exceeds(0.5, 0.5) == pytest.approx(0.125)


# ----------------------------------------------------------------------------- causality
@pytest.mark.parametrize("rebalance", ["daily", "weekly"])
def test_v10_books_and_engine_are_causal(rebalance: str) -> None:
    cut = 400
    p1 = build_price_panel(_bundle(), min_history_days=200)
    p2 = build_price_panel(_bundle(shock_after=cut), min_history_days=200)
    spec = BookSpec("blend", topk=2, rebalance=rebalance)
    w1, w2 = build_book_weights(p1, spec), build_book_weights(p2, spec)
    # weights decided at the close of `cut` may only use data <= cut. (Weekly mode: the
    # calendar flag is identical in both panels, so the comparison is exact.)
    np.testing.assert_allclose(w1[: cut + 1], w2[: cut + 1], atol=1e-12)
    dial = RiskDial(target_vol=0.6, lev_cap=1.0, dd_budget=0.3)
    r1 = run_backtest(p1, w1, dial, rolling_covariances(p1), start=str(p1.dates[200].date()))
    r2 = run_backtest(p2, w2, dial, rolling_covariances(p2), start=str(p2.dates[200].date()))
    cut_date = p1.dates[cut]
    np.testing.assert_allclose(r1.nav[r1.nav.index <= cut_date].to_numpy(), r2.nav[r2.nav.index <= cut_date].to_numpy(), atol=1e-12)


def test_v10_engine_cash_and_costs() -> None:
    p = build_price_panel(_bundle(), min_history_days=200)
    covs = rolling_covariances(p)
    zero = np.zeros((len(p.dates), p.n_assets))
    r0 = run_backtest(p, zero, RiskDial(), covs, start=str(p.dates[100].date()))
    assert np.allclose(r0.nav.to_numpy(), 1.0)
    # flip-flopping weights every day must pay costs
    flip = np.zeros_like(zero)
    flip[::2, 0] = 1.0
    flip[1::2, 1] = 1.0
    rf = run_backtest(p, flip, RiskDial(target_vol=5.0, lev_cap=1.0, rebalance_band=0.0), covs, start=str(p.dates[100].date()))
    assert rf.cost_paid > 0.0 and rf.trades > 100


def test_rs_gz_floor_cuts_exposure_after_crash() -> None:
    p = build_price_panel(_bundle(shock_after=380, seed=11), min_history_days=200)
    covs = rolling_covariances(p)
    w = np.zeros((len(p.dates), p.n_assets))
    w[:, p.symbols.index("BTC")] = 1.0
    no_floor = run_backtest(p, w, RiskDial(target_vol=2.0, lev_cap=1.0, dd_budget=1.0), covs, start=str(p.dates[260].date()))
    floor = run_backtest(p, w, RiskDial(target_vol=2.0, lev_cap=1.0, dd_budget=0.25, min_participation=0.1), covs,
                         start=str(p.dates[260].date()))
    assert floor.exposure.iloc[-1] < no_floor.exposure.iloc[-1]
    assert perf_stats(floor.nav)["max_drawdown"] > perf_stats(no_floor.nav)["max_drawdown"]


# ----------------------------------------------------------------------------- evaluation
def test_perf_stats_monthly_and_yearly() -> None:
    idx = pd.bdate_range("2021-01-01", "2022-12-31")
    nav = pd.Series(np.linspace(1.01, 2.0, len(idx)), index=idx)
    st = perf_stats(nav)
    assert st["final_multiple"] == pytest.approx(2.0)
    assert set(st["yearly_returns"]) == {"2021", "2022"}
    prod = (1 + st["yearly_returns"]["2021"]) * (1 + st["yearly_returns"]["2022"])
    assert prod == pytest.approx(2.0, rel=1e-3)
    assert st["n_months"] == 24


def test_dsr_pbo_and_walk_forward_shapes() -> None:
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-01", "2024-12-31")
    rets = {f"c{i}": pd.Series(rng.normal(0.0003 * i, 0.01, len(idx)), index=idx) for i in range(6)}
    trial = [float(s.mean() / s.std()) for s in rets.values()]
    d = deflated_sharpe_ratio(rets["c5"], trial)
    assert 0.0 <= d["dsr"] <= 1.0
    pbo = cscv_pbo(rets, n_blocks=6)
    assert 0.0 <= pbo["pbo"] <= 1.0 and pbo["n_splits"] == 20
    for sel in ("growth", "sharpe", "ensemble"):
        wf = walk_forward_selection(rets, first_test_year=2022, selector=sel, top_n=3)
        assert [p["year"] for p in wf["picks"]] == [2022, 2023, 2024]
        assert wf["oos_nav"].index.min() >= pd.Timestamp("2022-01-01")


# ----------------------------------------------------------------------------- production v8.2
def test_v82_target_weights_respect_caps() -> None:
    syms = ["A", "B", "C", "D"]
    vote = pd.Series([1.0, 0.8, 0.6, -0.4], index=syms)
    ram = pd.Series([3.0, 2.0, 1.0, -1.0], index=syms)
    vol = pd.Series([0.2, 0.3, 0.4, 0.5], index=syms)
    trad = pd.Series(True, index=syms)
    for key, preset in PRESETS.items():
        w = target_weights_row(vote, ram, vol, trad, preset)
        assert w.sum() <= 1.0 + 1e-9, key
        assert (w <= preset.max_weight_per_asset + 1e-9).all(), key
        assert w["D"] == 0.0, key  # negative trend vote never held


def test_v82_backtest_and_live_plan() -> None:
    b = _bundle(n_days=520)
    ap = MomentumRotationAutopilot(b, "can_bang")
    res = ap.backtest(capital_vnd=100_000.0, start=str(ap.dates[200].date()))
    eq = res["equity"]
    assert (eq > 0).all() and len(eq) > 250
    assert res["fees_vnd"] >= 0.0
    st = AccountState(cash_vnd=100_000.0)
    plan = ap.live_plan(st, news_tone="RISK_OFF_DEFENSIVE", force_rebalance=True)
    assert plan["governor"]["news_throttle"] == 0.5
    assert sum(plan["target_weights"].values()) <= 1.0 + 1e-9
    for tk in plan["tickets"]:
        assert tk["side"] in ("BUY", "SELL") and tk["notional_vnd"] > 0
    # a huge venue minimum must turn every order into a warning (100k VND cannot meet a 1M VND minimum)
    ap_big = MomentumRotationAutopilot(b, "can_bang", venue_min_order_vnd=1_000_000.0)
    plan2 = ap_big.live_plan(AccountState(cash_vnd=100_000.0), force_rebalance=True)
    assert plan2["tickets"] == [] and plan2["warnings"]


def test_v82_decision_is_causal() -> None:
    cut = 420
    a1 = MomentumRotationAutopilot(_bundle(), "manh_tay")
    a2 = MomentumRotationAutopilot(_bundle(shock_after=cut), "manh_tay")
    s1, s2 = AccountState(cash_vnd=100_000.0), AccountState(cash_vnd=100_000.0)
    t1, _ = a1.decide(cut, s1, 100_000.0, force_rebalance=True)
    t2, _ = a2.decide(cut, s2, 100_000.0, force_rebalance=True)
    np.testing.assert_allclose(t1.to_numpy(), t2.to_numpy(), atol=1e-12)
    r1 = a1.backtest(start=str(a1.dates[200].date()), end=str(a1.dates[cut].date()))
    r2 = a2.backtest(start=str(a2.dates[200].date()), end=str(a2.dates[cut].date()))
    np.testing.assert_allclose(r1["equity"].to_numpy(), r2["equity"].to_numpy(), atol=1e-9)


def test_v82_us_holiday_and_partial_crypto_bar_do_not_flatten_book() -> None:
    """A weekday where only crypto prints (US holiday / today's partial bar) must not drop US assets."""
    b = _bundle(n_days=520)
    last = b.bars_by_symbol["SPY"]["date"].iloc[-1]
    extra_day = last + pd.offsets.BDay(1)
    for sym in ("BTC", "ETH"):  # only crypto prints on the extra (partial) session
        df = b.bars_by_symbol[sym]
        row = df.iloc[[-1]].copy()
        row["date"] = extra_day
        b.bars_by_symbol[sym] = pd.concat([df, row], ignore_index=True)
    ap = MomentumRotationAutopilot(b, "can_bang")
    assert ap.dates[-1] == extra_day
    plan = ap.live_plan(AccountState(cash_vnd=100_000.0), force_rebalance=True)
    # decision is taken on the last complete session, not the crypto-only bar
    assert plan["as_of"] == str(last.date())
    ref = MomentumRotationAutopilot(_bundle(n_days=520), "can_bang")
    plan_ref = ref.live_plan(AccountState(cash_vnd=100_000.0), force_rebalance=True)
    assert plan["target_weights"] == plan_ref["target_weights"]
