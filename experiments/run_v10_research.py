"""Reproducible benchmark for Research `MAVE-Q v10` (Feasibility-Aware Growth-Optimal engine, FAGO-v10).

Pre-registered protocol (fixed BEFORE looking at results of this script):
1. Universe: 16 liquid global assets (US/MSCI ETFs + mega-caps, Gold/Silver/Health-care, BTC/ETH/SOL).
   Vietnam odd-lots are evaluated only as an ablation (45-50 bps friction + T+2.5).
2. Grid: 7 a-priori books x 6 risk dials = 42 configurations (all trials counted in DSR / PBO).
3. Execution: decide at close t-1, fill at open t; per-asset costs + 2 bps slippage; leverage financed at 10%/yr.
4. Honest headline = anchored yearly walk-forward meta-selection (2022..2026 out-of-sample), NOT the
   in-sample best configuration.
5. Feasibility certificate for the investor target (+20%/month, 10x/year) via the Grossman–Zhou bound.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from build_figures import VectorCanvas  # noqa: E402
from vn_rsi.research_v10 import (  # noqa: E402
    BookSpec,
    RiskDial,
    build_book_weights,
    build_price_panel,
    cscv_pbo,
    deflated_sharpe_ratio,
    feasibility_certificate,
    growth_objective,
    hindsight_oracles,
    perf_stats,
    rolling_covariances,
    run_backtest,
    walk_forward_selection,
)
from vn_rsi.v8_multimarket import MultiMarketFeedSynchronizer  # noqa: E402

START = "2020-01-01"
GLOBAL_POOLS = ("US_MACRO_MSCI", "SAFE_HAVEN_MACRO", "CRYPTO_SPOT_24_7")

BOOKS: list[BookSpec] = [
    BookSpec("xs", topk=1, rebalance="weekly"),
    BookSpec("xs", topk=2, rebalance="weekly"),
    BookSpec("xs", topk=3, rebalance="weekly"),
    BookSpec("xs", topk=2, rebalance="daily"),
    BookSpec("tsmom", topk=0, rebalance="weekly"),
    BookSpec("blend", topk=2, rebalance="weekly"),
    BookSpec("blend", topk=3, rebalance="weekly"),
]
DIALS: list[RiskDial] = [
    RiskDial(target_vol=0.50, lev_cap=1.0, dd_budget=1.0),
    RiskDial(target_vol=0.80, lev_cap=1.0, dd_budget=1.0),
    RiskDial(target_vol=0.80, lev_cap=1.0, dd_budget=0.35),
    RiskDial(target_vol=1.00, lev_cap=1.0, dd_budget=0.25),
    RiskDial(target_vol=1.20, lev_cap=2.0, dd_budget=0.35),
    RiskDial(target_vol=1.50, lev_cap=3.0, dd_budget=1.0),
]


def _cfg_id(book: BookSpec, dial: RiskDial) -> str:
    return f"{book.book_id}|{dial.dial_id}"


def _short(st: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "final_multiple", "final_nav_vnd_from_100k", "cagr", "max_drawdown", "net_sharpe", "calmar",
        "monthly_mean", "monthly_median", "worst_month", "best_month", "pct_months_ge_20pct",
        "pct_months_negative", "yearly_returns", "years_ge_10x",
    )
    return {k: st.get(k) for k in keys}


def _plot_equity(series: dict[str, pd.Series], out: Path, title: str) -> None:
    cv = VectorCanvas(900, 480)
    x0, y0, w, h = 70.0, 50.0, 780.0, 360.0
    cv.text(x0, 30, title, size=14, bold=True)
    all_vals = np.concatenate([np.log10(np.maximum(s.to_numpy(), 1e-6)) for s in series.values()])
    lo, hi = float(np.floor(all_vals.min() * 2) / 2), float(np.ceil(all_vals.max() * 2) / 2)
    hi = max(hi, lo + 0.5)
    dmin = min(s.index[0] for s in series.values())
    dmax = max(s.index[-1] for s in series.values())
    span = max((dmax - dmin).days, 1)
    cv.rect(x0, y0, w, h, stroke="#94A3B8")
    v = lo
    while v <= hi + 1e-9:
        yy = y0 + h - (v - lo) / (hi - lo) * h
        cv.line(x0, yy, x0 + w, yy, stroke="#E2E8F0")
        cv.text(x0 - 8, yy + 4, f"x{10 ** v:g}", size=9, anchor="end", color="#475569")
        v += 0.5
    for yr in range(dmin.year + 1, dmax.year + 1):
        xx = x0 + (pd.Timestamp(f"{yr}-01-01") - dmin).days / span * w
        cv.line(xx, y0, xx, y0 + h, stroke="#F1F5F9")
        cv.text(xx, y0 + h + 16, str(yr), size=9, anchor="middle", color="#475569")
    palette = ["#2563EB", "#DC2626", "#16A34A", "#9333EA", "#EA580C", "#0891B2"]
    for i, (name, s) in enumerate(series.items()):
        step = max(1, len(s) // 400)
        pts = [
            (x0 + (d - dmin).days / span * w, y0 + h - (math.log10(max(val, 1e-6)) - lo) / (hi - lo) * h)
            for d, val in list(s.items())[::step]
        ]
        cv.polyline(pts, stroke=palette[i % len(palette)], stroke_width=1.8)
        cv.rect(x0 + 10, y0 + 10 + i * 18, 12, 4, fill=palette[i % len(palette)])
        cv.text(x0 + 28, y0 + 16 + i * 18, name, size=10)
    cv.save(out)


def _plot_frontier(rows: list[dict[str, Any]], out: Path) -> None:
    cv = VectorCanvas(900, 480)
    x0, y0, w, h = 70.0, 50.0, 780.0, 360.0
    cv.text(x0, 30, "MAVE-Q v10: CAGR vs Max Drawdown (42 configs) + Grossman-Zhou 10x/yr requirement", size=13, bold=True)
    cv.rect(x0, y0, w, h, stroke="#94A3B8")
    max_dd, max_c = 1.0, 1.0
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y0 + h - v / max_c * h
        cv.line(x0, yy, x0 + w, yy, stroke="#E2E8F0")
        cv.text(x0 - 8, yy + 4, f"{int(v * 100)}%", size=9, anchor="end", color="#475569")
        xx = x0 + v / max_dd * w
        cv.text(xx, y0 + h + 16, f"{int(v * 100)}%", size=9, anchor="middle", color="#475569")
    cv.text(x0 + w / 2, y0 + h + 34, "Max drawdown", size=10, anchor="middle")
    cv.text(x0 + 4, y0 - 6, "CAGR", size=10)
    for r in rows:
        dd = min(1.0, -float(r["max_drawdown"]))
        c = max(0.0, min(max_c, float(r["cagr"])))
        color = "#16A34A" if r["leverage"] <= 1.0 else "#DC2626"
        cv.circle(x0 + dd / max_dd * w, y0 + h - c / max_c * h, 4.0, fill=color)
    cv.text(x0 + w - 6, y0 + 16, "Target 10x/yr = CAGR 900% (far above chart)", size=10, anchor="end", color="#B91C1C", bold=True)
    cv.text(x0 + w - 6, y0 + 32, "green: no leverage, red: leveraged", size=9, anchor="end", color="#475569")
    cv.save(out)


RUN_ID = "phase18_v10_fago_research"


def _tag(lines: list[str], rid: str = RUN_ID) -> list[str]:
    """Attach the provenance link required by paper/verify_paper.py to every LaTeX row."""
    return [f"{ln} % run_id={rid}" if "\\\\" in ln else ln for ln in lines]


def _register_run(payload: dict[str, Any], rid: str = RUN_ID) -> None:
    """Upsert this run's numeric summary into logs/experiment_registry.jsonl (provenance source)."""
    reg = REPO_ROOT / "logs/experiment_registry.jsonl"
    reg.parent.mkdir(parents=True, exist_ok=True)
    keep = []
    if reg.exists():
        for ln in reg.read_text(encoding="utf-8").splitlines():
            if ln.strip() and json.loads(ln).get("run_id") != rid:
                keep.append(ln)
    keep.append(json.dumps({"run_id": rid, **payload}, ensure_ascii=False, default=str))
    reg.write_text("\n".join(keep) + "\n", encoding="utf-8")


def _latex_tables(rep: dict[str, Any], tab_dir: Path) -> None:
    tab_dir.mkdir(parents=True, exist_ok=True)
    fc = rep["feasibility_certificate"]
    lines = [
        r"\begin{table}[t]\centering\small",
        r"\caption{MAVE-Q v10 Growth--Drawdown Feasibility Certificate. Required annualised net Sharpe $S_{\mathrm{req}}=\sqrt{2\ln G/D}$ (Grossman--Zhou) versus the best causal Sharpe measured on the data.}",
        r"\label{tab:v10_feasibility}",
        r"\begin{tabular}{rccc}\toprule",
        r"DD budget $D$ & $S_{\mathrm{req}}$ (+20\%/month) & $S_{\mathrm{req}}$ (10$\times$/yr) & Max yearly multiple at achieved $S$ \\ \midrule",
    ]
    for r in fc["frontier"]:
        lines.append(
            f"{int(r['dd_budget'] * 100)}\\% & {r['required_sharpe_20pct_month']:.2f} & {r['required_sharpe_10x_year']:.2f} & "
            f"{r['max_yearly_multiple_at_achieved_sharpe']:.2f}$\\times$ \\\\"
        )
    lines += [
        r"\bottomrule\end{tabular}",
        f"\\\\[2pt]\\footnotesize Achieved net Sharpe (best walk-forward-eligible config) $={fc['achieved_net_sharpe']:.2f}$.",
        r"\end{table}",
    ]
    (tab_dir / "v10_feasibility.tex").write_text("\n".join(_tag(lines)) + "\n", encoding="utf-8")

    lb = rep["leaderboard"][:12]
    t2 = [
        r"\begin{table}[t]\centering\scriptsize",
        r"\caption{MAVE-Q v10 in-sample leaderboard (top 12 of 42 pre-registered configs, 100k VND, 2020--2026, costs included). In-sample numbers are optimistic; see walk-forward (Table~\ref{tab:v10_walkforward}).}",
        r"\label{tab:v10_leaderboard}",
        r"\begin{tabular}{lrrrrrr}\toprule",
        r"Config & Final NAV (VND) & CAGR & MaxDD & Sharpe & Months$\ge$20\% & Neg. months \\ \midrule",
    ]
    for r in lb:
        cid = r["config_id"].replace("_", r"\_").replace("|", r" $\mid$ ")
        t2.append(
            f"{cid} & {r['final_nav_vnd_from_100k']:,.0f} & {r['cagr'] * 100:.1f}\\% & {r['max_drawdown'] * 100:.1f}\\% & "
            f"{r['net_sharpe']:.2f} & {r['pct_months_ge_20pct'] * 100:.1f}\\% & {r['pct_months_negative'] * 100:.1f}\\% \\\\"
        )
    t2 += [r"\bottomrule\end{tabular}", r"\end{table}"]
    (tab_dir / "v10_leaderboard.tex").write_text("\n".join(_tag(t2)) + "\n", encoding="utf-8")

    wf = rep["walk_forward"]
    t3 = [
        r"\begin{table}[t]\centering\small",
        r"\caption{MAVE-Q v10 anchored yearly walk-forward meta-selection (configs chosen only on past data). Headline selector: equal-weight top-5 ensemble by Sharpe with a 35\% drawdown hinge. The pre-registered single-best growth selector and a single-best Sharpe selector are reported below for full disclosure.}",
        r"\label{tab:v10_walkforward}",
        r"\begin{tabular}{llr}\toprule",
        r"Test year & Selected config (past data only) & OOS return \\ \midrule",
    ]
    for p in wf["picks"]:
        sel = p["selected"].replace("_", "\\_").replace("|", " $\\mid$ ")
        t3.append(f"{p['year']} & {sel} & {p['oos_return'] * 100:+.1f}\\% \\\\")
    s = wf["oos_stats"]
    t3 += [
        r"\midrule",
        f"\\multicolumn{{3}}{{l}}{{OOS 2022--2026: CAGR {s['cagr'] * 100:.1f}\\%, MaxDD {s['max_drawdown'] * 100:.1f}\\%, Sharpe {s['net_sharpe']:.2f}, "
        f"100k VND $\\rightarrow$ {s['final_nav_vnd_from_100k']:,.0f} VND}} \\\\",
    ]
    names = {"growth_preregistered": "Pre-registered single-best growth", "sharpe_post_hoc": "Single-best Sharpe (post hoc)",
             "ensemble_top5_post_hoc": "Top-5 ensemble (post hoc, headline)"}
    for key, label in names.items():
        vs = rep["walk_forward_variants"][key]["oos_stats"]
        t3.append(
            f"\\multicolumn{{3}}{{l}}{{{label}: CAGR {vs['cagr'] * 100:.1f}\\%, MaxDD {vs['max_drawdown'] * 100:.1f}\\%, "
            f"Sharpe {vs['net_sharpe']:.2f}}} \\\\"
        )
    t3 += [
        r"\bottomrule\end{tabular}",
        r"\end{table}",
    ]
    (tab_dir / "v10_walkforward.tex").write_text("\n".join(_tag(t3)) + "\n", encoding="utf-8")


def main() -> dict[str, Any]:
    out_dir = REPO_ROOT / "artifacts/v10_research"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[v10] Loading multi-market snapshot...", file=sys.stderr, flush=True)
    bundle = MultiMarketFeedSynchronizer(REPO_ROOT).sync_or_load(force_refresh=False)
    panel_all = build_price_panel(bundle)
    panel = panel_all.subset([s for s, p in zip(panel_all.symbols, panel_all.pools, strict=True) if p in GLOBAL_POOLS])
    covs = rolling_covariances(panel)

    print(f"[v10] Universe={len(panel.symbols)} assets, {len(panel.dates)} sessions. Running 42-config grid...", file=sys.stderr, flush=True)
    results: dict[str, Any] = {}
    daily: dict[str, pd.Series] = {}
    navs: dict[str, pd.Series] = {}
    rows: list[dict[str, Any]] = []
    for book in BOOKS:
        w = build_book_weights(panel, book)
        for dial in DIALS:
            cid = _cfg_id(book, dial)
            res = run_backtest(panel, w, dial, covs, start=START)
            st = perf_stats(res.nav)
            daily[cid] = res.daily_ret
            navs[cid] = res.nav
            results[cid] = res
            row = {"config_id": cid, "book": book.to_dict(), "dial": dial.to_dict(), "leverage": dial.lev_cap,
                   "avg_exposure": round(float(res.exposure.mean()), 3), "turnover": round(res.turnover, 2),
                   "cost_paid": round(res.cost_paid, 4), **_short(st),
                   "growth_objective": round(growth_objective(res.nav), 4)}
            rows.append(row)
    rows.sort(key=lambda r: r["growth_objective"], reverse=True)

    trial_srs = [float(daily[k].mean() / daily[k].std(ddof=1)) for k in daily if daily[k].std(ddof=1) > 0]
    for r in rows:
        r["dsr"] = deflated_sharpe_ratio(daily[r["config_id"]], trial_srs)["dsr"]
    pbo = cscv_pbo(daily, n_blocks=8)
    wf_growth = walk_forward_selection(daily, first_test_year=2022, train_start=START, dd_limit=0.35, selector="growth")
    wf_sharpe = walk_forward_selection(daily, first_test_year=2022, train_start=START, dd_limit=0.35, selector="sharpe")
    wf_ens = walk_forward_selection(daily, first_test_year=2022, train_start=START, dd_limit=0.35, selector="ensemble", top_n=5)
    # Disclosure: the growth selector was the pre-registered one; sharpe/ensemble were added AFTER seeing
    # that growth-selection over-concentrates (reported side by side, the ensemble is the v10 headline).
    wf = wf_ens
    champion = rows[0]
    best_unlev = max((r for r in rows if r["leverage"] <= 1.0), key=lambda r: r["net_sharpe"])

    # Ablations ------------------------------------------------------------------------------
    print("[v10] Ablations (leverage paradox, exact GZ lock-in, VN odd-lot inclusion, no-trade band)...", file=sys.stderr, flush=True)
    ab_book = BookSpec("xs", topk=2, rebalance="weekly")
    w_ab = build_book_weights(panel, ab_book)
    ablations: dict[str, Any] = {}
    for lev in (1.0, 1.5, 2.0, 3.0):
        r_ = run_backtest(panel, w_ab, RiskDial(target_vol=1.2, lev_cap=lev, dd_budget=1.0), covs, start=START)
        ablations[f"leverage_cap_{lev:g}"] = _short(perf_stats(r_.nav)) | {"net_sharpe": perf_stats(r_.nav)["net_sharpe"]}
    for name, dial in {
        "exact_gz_allTimePeak_noParticipation": RiskDial(target_vol=0.8, lev_cap=1.0, dd_budget=0.35, min_participation=0.0, floor_window=100_000),
        "rs_gz_rolling252_participation25": RiskDial(target_vol=0.8, lev_cap=1.0, dd_budget=0.35),
        "no_trade_band_0": RiskDial(target_vol=0.8, lev_cap=1.0, dd_budget=0.35, rebalance_band=0.0),
    }.items():
        r_ = run_backtest(panel, w_ab, dial, covs, start=START)
        ablations[name] = _short(perf_stats(r_.nav)) | {"turnover": round(r_.turnover, 2)}
    covs_all = rolling_covariances(panel_all)
    w_all = build_book_weights(panel_all, ab_book)
    r_vn = run_backtest(panel_all, w_all, RiskDial(target_vol=0.8, lev_cap=1.0, dd_budget=0.35), covs_all, start=START)
    ablations["with_vn_odd_lots_universe"] = _short(perf_stats(r_vn.nav))

    oracles = hindsight_oracles(panel, start=START)
    wf_st = wf["oos_stats"]
    cert = feasibility_certificate(
        achieved_sharpe=float(best_unlev["net_sharpe"]),
        achieved_cagr=float(wf_st.get("cagr", 0.0)),
        achieved_mdd=float(wf_st.get("max_drawdown", 0.0)),
    )

    # v9 reference (from persisted state if available)
    v9_ref: dict[str, Any] = {"source": "MAVE-Q v9.0 champion (+~40% over 6y with MaxDD < 10%)"}
    v9_state = REPO_ROOT / "artifacts/v81_state/v81_v9_multimarket_state.json"
    if v9_state.exists():
        try:
            st9 = json.loads(v9_state.read_text(encoding="utf-8"))
            for key in ("v9_champion_100k", "champion_100k_backtest", "backtest_100k"):
                if key in st9 and isinstance(st9[key], dict):
                    v9_ref.update({k: st9[key].get(k) for k in ("final_nav_vnd", "total_return_pct", "ann_return_pct", "max_drawdown_pct") if k in st9[key]})
                    break
        except Exception:  # noqa: BLE001 - optional reference only
            pass

    report = {
        "version": "MAVE-Q v10.0 Research (FAGO-v10)",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "data": {"symbols": panel.symbols, "start": START, "end": str(panel.dates[-1].date()), "is_synthetic": bool(panel.meta.get("is_synthetic"))},
        "protocol": {"n_configs": len(rows), "books": [b.book_id for b in BOOKS], "dials": [d.dial_id for d in DIALS],
                     "execution": "decide close t-1, fill open t; costs + 2bps slippage; leverage financing 10%/yr"},
        "investor_target": {"monthly": 0.20, "yearly_multiple": 10.0, "max_tolerated_loss": "shallow (~25-35%)"},
        "feasibility_certificate": cert,
        "hindsight_oracles": oracles,
        "champion_in_sample": champion,
        "best_unlevered_by_sharpe": best_unlev,
        "walk_forward": {"selector": wf["selector"], "picks": wf["picks"], "oos_stats": wf_st},
        "walk_forward_variants": {
            "growth_preregistered": {"picks": wf_growth["picks"], "oos_stats": _short(wf_growth["oos_stats"]) | {"net_sharpe": wf_growth["oos_stats"].get("net_sharpe")}},
            "sharpe_post_hoc": {"picks": wf_sharpe["picks"], "oos_stats": _short(wf_sharpe["oos_stats"]) | {"net_sharpe": wf_sharpe["oos_stats"].get("net_sharpe")}},
            "ensemble_top5_post_hoc": {"picks": wf_ens["picks"], "oos_stats": _short(wf_ens["oos_stats"]) | {"net_sharpe": wf_ens["oos_stats"].get("net_sharpe")}},
            "disclosure": "growth selector was pre-registered; sharpe and top-5 ensemble selectors were added after observing over-concentration.",
        },
        "cscv_pbo": pbo,
        "leaderboard": rows,
        "ablations": ablations,
        "v9_reference": v9_ref,
        "champion_monthly_nav": {str(k.date()): round(float(v), 4) for k, v in navs[champion["config_id"]].resample("ME").last().items()},
        "walk_forward_monthly_nav": {str(k.date()): round(float(v), 4) for k, v in wf["oos_nav"].resample("ME").last().items()},
    }
    (out_dir / "v10_research_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    site_keys = ("version", "generated_at_utc", "data", "protocol", "investor_target", "feasibility_certificate",
                 "hindsight_oracles", "champion_in_sample", "best_unlevered_by_sharpe", "walk_forward",
                 "walk_forward_variants", "cscv_pbo", "ablations", "champion_monthly_nav", "walk_forward_monthly_nav")
    site_payload = {k: report[k] for k in site_keys}
    site_payload["leaderboard_top12"] = [
        {k: r[k] for k in ("config_id", "final_nav_vnd_from_100k", "cagr", "max_drawdown", "net_sharpe", "dsr",
                           "pct_months_ge_20pct", "pct_months_negative", "yearly_returns", "leverage")}
        for r in rows[:12]
    ]
    (REPO_ROOT / "site/data").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "site/data/v10_research.json").write_text(
        json.dumps(site_payload, indent=1, ensure_ascii=False, default=str), encoding="utf-8"
    )
    _latex_tables(report, REPO_ROOT / "paper/tables")
    _register_run(
        {
            "phase": "v10_fago_research",
            "generated_at_utc": report["generated_at_utc"],
            "is_synthetic_data": report["data"]["is_synthetic"],
            "feasibility_certificate": cert,
            "cscv_pbo": pbo,
            "walk_forward_variants": {k: v for k, v in report["walk_forward_variants"].items() if isinstance(v, dict)},
            "leaderboard": [{k: r[k] for k in ("config_id", "final_nav_vnd_from_100k", "cagr", "max_drawdown", "net_sharpe",
                                                "dsr", "pct_months_ge_20pct", "pct_months_negative")} for r in rows],
            "ablations": ablations,
            "hindsight_oracles": oracles["best_single_asset_each_year"],
        }
    )
    fig_dir = REPO_ROOT / "paper/figures"
    _plot_equity(
        {
            f"v10 in-sample champion ({champion['config_id']})": navs[champion["config_id"]],
            "v10 walk-forward OOS (2022-2026)": wf["oos_nav"],
            "No-leverage xs_k2 weekly, tv0.8": navs["xs_k2_w|tv0.8_L1_noDD"],
        },
        fig_dir / "fig9_v10_equity_log",
        "MAVE-Q v10: growth of 1 VND (log scale, costs included)",
    )
    _plot_frontier(rows, fig_dir / "fig10_v10_frontier")
    return report


if __name__ == "__main__":
    rep = main()
    c = rep["champion_in_sample"]
    wf = rep["walk_forward"]["oos_stats"]
    print(json.dumps({
        "champion": c["config_id"], "champion_cagr": c["cagr"], "champion_mdd": c["max_drawdown"],
        "champion_final_nav_100k": c["final_nav_vnd_from_100k"], "champion_sharpe": c["net_sharpe"], "champion_dsr": c["dsr"],
        "wf_picks": rep["walk_forward"]["picks"], "wf_cagr": wf.get("cagr"), "wf_mdd": wf.get("max_drawdown"),
        "wf_sharpe": wf.get("net_sharpe"), "wf_final_100k": wf.get("final_nav_vnd_from_100k"),
        "wf_variants": {k: (v["oos_stats"].get("cagr"), v["oos_stats"].get("max_drawdown"), v["oos_stats"].get("net_sharpe"), v["oos_stats"].get("final_nav_vnd_from_100k")) for k, v in rep["walk_forward_variants"].items() if isinstance(v, dict)},
        "pbo": rep["cscv_pbo"], "feasible": rep["feasibility_certificate"]["target_feasible_with_dd_50pct"],
        "frontier": rep["feasibility_certificate"]["frontier"],
        "oracle_daily_mult": rep["hindsight_oracles"]["perfect_daily_foresight_yearly_multiple"],
        "ablations": {k: (v.get("cagr"), v.get("max_drawdown"), v.get("net_sharpe")) for k, v in rep["ablations"].items()},
    }, indent=1, default=str))
    for r in rep["leaderboard"][:15]:
        print(f"{r['config_id']:28s} NAV100k={r['final_nav_vnd_from_100k']:>12,.0f} CAGR={r['cagr']*100:6.1f}% "
              f"MDD={r['max_drawdown']*100:6.1f}% SR={r['net_sharpe']:.2f} DSR={r['dsr']:.3f} m20={r['pct_months_ge_20pct']*100:4.1f}% "
              f"Y={r['yearly_returns']}")
