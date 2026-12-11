"""Production `MAVE-Q v8.2` Momentum-Rotation Autopilot (100,000 VND+ paper account, spot only).

Usage (PowerShell, repo root):
    .\\.venv\\Scripts\\python.exe scripts\\run_v82_production.py                    # fast: cached bars + live news
    .\\.venv\\Scripts\\python.exe scripts\\run_v82_production.py --sync-live        # refresh Yahoo bars first
    .\\.venv\\Scripts\\python.exe scripts\\run_v82_production.py --preset manh_tay  # an_toan | can_bang | manh_tay
    .\\.venv\\Scripts\\python.exe scripts\\run_v82_production.py --rebacktest       # recompute preset backtests

Each run: (1) load/refresh bars, (2) harvest live news tone (throttle can only REDUCE risk),
(3) compute governor + target weights + order tickets, (4) paper-fill tickets on the virtual account,
(5) persist state, SHA-256 ledger and the dashboard JSON (`site/data/v82_production.json`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = REPO_ROOT / "artifacts/v82_state"
SITE_JSON = REPO_ROOT / "site/data/v82_production.json"
LEDGER = REPO_ROOT / "logs/v82_production_ledger.jsonl"
V82_RUN_ID = "phase18_v82_production_backtests"


def _log(msg: str) -> None:
    print(f"[MAVE-Q v8.2] {msg}", file=sys.stderr, flush=True)


def _append_ledger(payload: dict[str, Any]) -> str:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    prev = "0" * 64
    if LEDGER.exists():
        lines = [ln for ln in LEDGER.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            prev = str(json.loads(lines[-1]).get("sha256_seal", prev))
    rec = {**payload, "prev_hash": prev}
    seal = hashlib.sha256(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    rec["sha256_seal"] = seal
    with LEDGER.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return seal


def _backtest_summaries(bundle: Any, capital: float) -> dict[str, Any]:
    from vn_rsi.research_v10.evaluation import perf_stats
    from vn_rsi.v82_production import PRESETS, MomentumRotationAutopilot

    out: dict[str, Any] = {}
    for key in PRESETS:
        ap = MomentumRotationAutopilot(bundle, key)
        out[key] = {}
        for label, start in (("full_2020_2026", "2020-01-01"), ("recent_2022_2026", "2022-01-01")):
            _log(f"    backtest {key} {label}...")
            res = ap.backtest(capital_vnd=capital, start=start)
            st = perf_stats(res["equity"], initial_capital_vnd=capital)
            out[key][label] = {
                **{k: st[k] for k in ("final_nav_vnd_from_100k", "final_multiple", "cagr", "max_drawdown", "net_sharpe",
                                      "monthly_mean", "monthly_median", "worst_month", "best_month", "pct_months_ge_20pct",
                                      "pct_months_negative", "yearly_returns")},
                "trades": len(res["trades"]),
                "fees_vnd": res["fees_vnd"],
                "monthly_stop_events": res["monthly_stop_events"],
                "monthly_nav": {str(k.date()): round(float(v) * capital, 0) for k, v in res["equity"].resample("ME").last().items()},
            }
    return out


def _write_latex_table(bts: dict[str, Any]) -> None:
    ascii_names = {"an_toan": "Safe (an\\_toan)", "can_bang": "Balanced (can\\_bang, default)", "manh_tay": "Aggressive (manh\\_tay)"}
    lines = [
        r"\begin{table}[t]\centering\scriptsize",
        r"\caption{Production MAVE-Q v8.2 Momentum-Rotation Autopilot on a $100{,}000$\,VND paper account (event-driven, next-open fills, fees + 3\,bps slippage, spot only). The 2022--2026 window excludes the 2020--2021 crypto mania and is the conservative estimate.}",
        r"\label{tab:v82_production}",
        r"\begin{tabular}{lrrrrrr}\toprule",
        r"Preset & NAV 2022--26 & CAGR & MaxDD & NAV 2020--26 & CAGR & MaxDD \\ \midrule",
    ]
    for k in ("an_toan", "can_bang", "manh_tay"):
        if k not in bts:
            continue
        r, f = bts[k]["recent_2022_2026"], bts[k]["full_2020_2026"]
        lines.append(
            f"{ascii_names[k]} & {r['final_nav_vnd_from_100k']:,.0f} & {r['cagr'] * 100:.1f}\\% & {r['max_drawdown'] * 100:.1f}\\% & "
            f"{f['final_nav_vnd_from_100k']:,.0f} & {f['cagr'] * 100:.1f}\\% & {f['max_drawdown'] * 100:.1f}\\% \\\\"
        )
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    lines = [f"{ln} % run_id={V82_RUN_ID}" if "\\\\" in ln else ln for ln in lines]
    out = REPO_ROOT / "paper/tables/v82_production.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    reg = REPO_ROOT / "logs/experiment_registry.jsonl"
    keep = []
    if reg.exists():
        keep = [ln for ln in reg.read_text(encoding="utf-8").splitlines() if ln.strip() and json.loads(ln).get("run_id") != V82_RUN_ID]
    slim = {k: {w: {m: v[w][m] for m in ("final_nav_vnd_from_100k", "cagr", "max_drawdown", "net_sharpe", "pct_months_ge_20pct")}
                for w in ("full_2020_2026", "recent_2022_2026")} for k, v in bts.items()}
    keep.append(json.dumps({"run_id": V82_RUN_ID, "phase": "v82_production_backtests", "presets": slim}, ensure_ascii=False))
    reg.write_text("\n".join(keep) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="MAVE-Q Production v8.2 Momentum-Rotation Autopilot")
    ap.add_argument("--preset", default="can_bang", choices=["an_toan", "can_bang", "manh_tay"])
    ap.add_argument("--capital", type=float, default=100_000.0, help="Initial paper capital (VND) for a NEW account")
    ap.add_argument("--sync-live", action="store_true", help="Incrementally refresh Yahoo bars before deciding")
    ap.add_argument("--no-news", action="store_true", help="Skip live RSS news throttle")
    ap.add_argument("--rebacktest", action="store_true", help="Recompute the 3 preset backtests (~2-4 min)")
    ap.add_argument("--force-rebalance", action="store_true", help="Rebalance today even if it is not Friday")
    ap.add_argument("--no-paper-fill", action="store_true", help="Only print tickets, do not update paper account")
    ap.add_argument("--venue-min-order", type=float, default=None, help="Override minimum order notional in VND")
    ap.add_argument("--all-presets", action="store_true", help="Update the 3 paper accounts (an_toan/can_bang/manh_tay)")
    ap.add_argument("--rebuild-paper-from", default=None, help="Re-simulate paper accounts from YYYY-MM-DD (e.g. after a fix)")
    args = ap.parse_args()

    _log("[1/5] Nạp dữ liệu đa thị trường (US/MSCI, vàng/bạc, crypto)...")
    import pandas as pd

    from vn_rsi.v8_multimarket import LiveNewsMacroHarvester, MultiMarketFeedSynchronizer
    from vn_rsi.v82_production import PRESETS, AccountState, MomentumRotationAutopilot

    bundle = MultiMarketFeedSynchronizer(REPO_ROOT).sync_or_load(force_refresh=args.sync_live, verbose=True)

    news: dict[str, Any] = {"news_regime_tone": None, "headlines_count": 0}
    if not args.no_news:
        _log("[2/5] Quét tin tức trực tuyến (chỉ được phép GIẢM rủi ro)...")
        try:
            news = LiveNewsMacroHarvester(cache_path=STATE_DIR / "latest_news.json").fetch_live_digest()
        except Exception as exc:  # noqa: BLE001 - news is optional
            _log(f"    cảnh báo tin tức: {type(exc).__name__}")
    else:
        _log("[2/5] Bỏ qua tin tức (--no-news).")

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    run_presets = list(PRESETS) if args.all_presets else [args.preset]
    plans: dict[str, dict[str, Any]] = {}
    accounts: dict[str, dict[str, Any]] = {}
    engine: MomentumRotationAutopilot | None = None
    for key in run_presets:
        _log(f"[3/5] Tính tín hiệu động lượng + bộ điều tốc rủi ro (preset={key})...")
        acct_path = STATE_DIR / f"account_{key}.json"
        engine = MomentumRotationAutopilot(bundle, key, venue_min_order_vnd=args.venue_min_order)
        if args.rebuild_paper_from:
            # Deterministic re-simulation of the paper account from a start date (next-open fills).
            _log(f"    re-simulating paper account {key} from {args.rebuild_paper_from}...")
            replay = engine.backtest(capital_vnd=args.capital, start=args.rebuild_paper_from)
            state = AccountState.from_dict(replay["final_state"])
            state.last_mark_date = ""
        elif acct_path.exists():
            state = AccountState.from_dict(json.loads(acct_path.read_text(encoding="utf-8")))
        else:
            state = AccountState(cash_vnd=args.capital)
        plan_k = engine.live_plan(state, news_tone=news.get("news_regime_tone"), force_rebalance=args.force_rebalance)

        _log("[4/5] Khớp lệnh giấy (paper) tại giá tham chiếu..." if not args.no_paper_fill else "[4/5] Chỉ in lệnh (không khớp).")
        prices = engine.close.loc[pd.Timestamp(plan_k["as_of"])].fillna(0.0)
        if not args.no_paper_fill and plan_k["tickets"]:
            tgt = pd.Series({s: float(plan_k["target_weights"].get(s, 0.0)) for s in engine.symbols})
            fills: list[dict[str, Any]] = []
            engine._execute(state, tgt, prices, float(plan_k["nav_vnd"]), plan_k["as_of"], fills)
            plan_k["paper_fills"] = fills
        if plan_k["governor"].get("rebalance_day") and not args.no_paper_fill:
            state.last_rebalance_date = plan_k["as_of"]
        nav_k = state.nav(prices.to_dict())
        acct_path.write_text(json.dumps(state.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        plans[key] = plan_k
        accounts[key] = {"nav_vnd": round(nav_k, 0), "cash_vnd": round(state.cash_vnd, 0),
                         "units": {k: round(v, 8) for k, v in state.units.items()},
                         "started_capital_vnd": args.capital}
    assert engine is not None
    selected = args.preset if args.preset in plans else run_presets[0]
    plan = plans[selected]
    nav_after = float(accounts[selected]["nav_vnd"])

    _log("[5/5] Lưu trạng thái, sổ cái SHA-256 & dữ liệu dashboard...")
    bt_path = STATE_DIR / "preset_backtests.json"
    if args.rebacktest or not bt_path.exists():
        bts = _backtest_summaries(bundle, 100_000.0)
        bt_path.write_text(json.dumps(bts, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        bts = json.loads(bt_path.read_text(encoding="utf-8"))
    _write_latex_table(bts)

    last_px = engine.close.loc[pd.Timestamp(plan["as_of"])].fillna(0.0).to_dict()
    for key in PRESETS:
        f = STATE_DIR / f"account_{key}.json"
        if key not in accounts and f.exists():
            st_k = AccountState.from_dict(json.loads(f.read_text(encoding="utf-8")))
            accounts[key] = {"nav_vnd": round(st_k.nav(last_px), 0), "cash_vnd": round(st_k.cash_vnd, 0),
                             "units": {k: round(v, 8) for k, v in st_k.units.items()}, "started_capital_vnd": args.capital}

    payload = {
        "version": "MAVE-Q Production v8.2 (Momentum-Rotation Autopilot)",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "preset_selected": selected,
        "presets": {k: p.to_dict() for k, p in PRESETS.items()},
        "news": {k: news.get(k) for k in ("news_regime_tone", "headlines_count", "global_msci_spy_sentiment", "safe_haven_demand")},
        "plan": plan,
        "plans_by_preset": {k: {m: v.get(m) for m in ("as_of", "governor", "target_weights", "tickets", "warnings")} for k, v in plans.items()},
        "paper_account": accounts[selected],
        "paper_accounts": accounts,
        "backtests_100k": bts,
        "honesty_note_vi": (
            "Kết quả backtest là mô phỏng quá khứ có phí; giai đoạn 2020-2021 có bong bóng crypto nên số liệu toàn kỳ lạc quan. "
            "Ước lượng thận trọng hơn là giai đoạn 2022-2026. Mục tiêu +20%/tháng hay x10/năm KHÔNG khả thi một cách bền vững "
            "(xem chứng nhận khả thi v10)."
        ),
        "data_end": str(engine.dates[-1].date()),
    }
    SITE_JSON.parent.mkdir(parents=True, exist_ok=True)
    SITE_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (STATE_DIR / "latest_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    seal = _append_ledger({"ts": payload["generated_at_utc"], "preset": selected, "presets_run": run_presets, "as_of": plan["as_of"],
                           "nav_vnd": round(nav_after, 0), "tickets": len(plan["tickets"]),
                           "gross": plan["governor"].get("gross_exposure")})

    print(json.dumps({
        "as_of": plan["as_of"], "preset": selected, "paper_navs_vnd": {k: v["nav_vnd"] for k, v in accounts.items()}, "paper_nav_vnd": round(nav_after, 0),
        "governor": plan["governor"], "target_weights": plan["target_weights"],
        "tickets": [{k: t[k] for k in ("side", "symbol", "units", "limit_price_vnd", "notional_vnd", "reason_vi")} for t in plan["tickets"]],
        "warnings": plan["warnings"], "news_tone": news.get("news_regime_tone"),
        "backtest_recent_2022_2026": {k: {m: v["recent_2022_2026"][m] for m in ("final_nav_vnd_from_100k", "cagr", "max_drawdown")} for k, v in bts.items()},
        "sha256_seal": seal[:16],
    }, indent=1, ensure_ascii=False, default=str))
    _log(f"Hoàn tất! Seal={seal[:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
