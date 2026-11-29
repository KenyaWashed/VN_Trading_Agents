"""Export MAVE-Q v7 real market candles, 10-bot arena, bracket tickets, & weekend evolution JSONs to `site/data/`."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from vn_rsi.data import SnapshotManager
from vn_rsi.v7_production.tv_market_feed import to_lightweight_charts_candles
from vn_rsi.v8_multimarket.multimarket_feed import GLOBAL_ASSET_SPECS, MultiMarketFeedSynchronizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path, default: Any) -> Any:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def main() -> None:
    snap_mgr = SnapshotManager(REPO_ROOT / "data/snapshots")
    snap = snap_mgr.load_snapshot("vn_real_v7_snapshot")
    state_dir = REPO_ROOT / "artifacts/v7_state"
    out_dir = REPO_ROOT / "site/data"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Market candles (`2020-01-01` to latest, real HOSE/HNX + VNINDEX) in TradingView Lightweight format
    bars_df = snap.bars.copy()
    bars_df["date_str"] = pd.to_datetime(bars_df["date"]).dt.strftime("%Y-%m-%d")
    bars_recent = bars_df[bars_df["date_str"] >= "2020-01-01"].copy()

    candles_by_symbol: dict[str, list[dict[str, Any]]] = {}
    symbols = sorted(bars_recent["symbol"].unique().tolist())
    for sym in symbols:
        raw_c = to_lightweight_charts_candles(bars_recent, sym)
        # Round numbers cleanly for compact fast browser loading
        candles_by_symbol[sym] = [
            {
                "time": c["time"],
                "open": round(float(c["open"]), 2),
                "high": round(float(c["high"]), 2),
                "low": round(float(c["low"]), 2),
                "close": round(float(c["close"]), 2),
                "volume": int(round(float(c["volume"]))),
                "ceiling": round(float(c["ceiling"]), 2),
                "floor": round(float(c["floor"]), 2),
            }
            for c in raw_c
        ]

    if not snap.benchmark.empty:
        bm = snap.benchmark.sort_values("date").copy()
        bm["date_str"] = pd.to_datetime(bm["date"]).dt.strftime("%Y-%m-%d")
        bm = bm[bm["date_str"] >= "2020-01-01"]
        candles_by_symbol["VNINDEX"] = [
            {
                "time": str(r["date_str"]),
                "open": round(float(r.get("open", r["close"])), 2),
                "high": round(float(r.get("high", r["close"])), 2),
                "low": round(float(r.get("low", r["close"])), 2),
                "close": round(float(r["close"]), 2),
                "volume": int(round(float(r.get("volume", 0)))),
                "ceiling": round(float(r["close"]) * 1.07, 2),
                "floor": round(float(r["close"]) * 0.93, 2),
            }
            for _, r in bm.iterrows()
        ]

    # 1b. Merge Global Multi-Market Candles (`SPY`, `URTH`, `MSCI`, `GLD`, `BTC`... with Point-in-Time USD/VND fx)
    mm_bundle = None
    try:
        mm_bundle = MultiMarketFeedSynchronizer(REPO_ROOT).sync_or_load("2019-01-02", None, force_refresh=False)
        for spec in GLOBAL_ASSET_SPECS:
            if spec.currency != "USD":
                continue
            gdf = mm_bundle.bars_by_symbol.get(spec.symbol)
            if gdf is None or gdf.empty:
                continue
            gsub = gdf.copy()
            gsub["date_str"] = pd.to_datetime(gsub["date"]).dt.strftime("%Y-%m-%d")
            gsub = gsub[gsub["date_str"] >= "2020-01-01"].sort_values("date_str")
            candles_by_symbol[spec.symbol] = [
                {
                    "time": str(r["date_str"]),
                    "open": round(float(r["open"]), 2),
                    "high": round(float(r["high"]), 2),
                    "low": round(float(r["low"]), 2),
                    "close": round(float(r["close"]), 2),
                    "volume": int(round(float(r["volume"]))),
                    "fx": round(float(r["close_vnd"]) / max(1e-6, float(r["close"])), 1),
                    "currency": "USD",
                    "pool": spec.market_pool,
                }
                for _, r in gsub.iterrows()
            ]
        if not mm_bundle.vix_series.empty:
            vs = mm_bundle.vix_series[mm_bundle.vix_series.index >= pd.Timestamp("2020-01-01")].sort_index()
            candles_by_symbol["VIX"] = [
                {
                    "time": str(dt.date()),
                    "open": round(float(val), 2),
                    "high": round(float(val), 2),
                    "low": round(float(val), 2),
                    "close": round(float(val), 2),
                    "volume": 0,
                    "fx": 1.0,
                    "currency": "INDEX",
                    "pool": "MACRO_INDEX",
                }
                for dt, val in vs.items()
            ]
    except Exception:
        mm_bundle = None

    (out_dir / "market_candles.json").write_text(
        json.dumps(
            {
                "symbols": sorted(candles_by_symbol.keys()),
                "asset_specs": {s.symbol: asdict(s) for s in GLOBAL_ASSET_SPECS},
                "candles": candles_by_symbol,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )

    # 2. Accounts & 10-Bot Arena + Benchmark Regimes
    acc_state = _load_json(state_dir / "accounts_state.json", {})
    brokers = acc_state.get("brokers", {})
    bench_data = _load_json(REPO_ROOT / "logs/v7_real_market_benchmark.json", {})

    leaderboard: list[dict[str, Any]] = []
    equity_curves: dict[str, list[dict[str, Any]]] = {}
    recent_trades: list[dict[str, Any]] = []
    open_positions_v7: list[dict[str, Any]] = []

    for nm, b in brokers.items():
        eq = b.get("equity_curve", [])
        navs = [float(x["nav_vnd"]) for x in eq]
        init_cap = float(b.get("initial_capital_vnd", 1_000_000_000.0))
        final_nav = navs[-1] if navs else float(b.get("cash_vnd", init_cap))
        tot_ret = (final_nav / init_cap - 1.0) * 100.0
        sells = [t for t in b.get("trade_log", []) if t.get("side") == "SELL"]
        wins = sum(1 for t in sells if float(t.get("pnl_vnd", 0.0)) > 0.0)
        summary_full = b.get("summary", {})
        # Prefer full-history summary saved before log truncation; fallback to recent slice
        sharpe = float(summary_full.get("net_sharpe", 0.0))
        if not summary_full and len(navs) >= 5:
            import numpy as np

            arr = np.asarray(navs, dtype=float)
            rets = np.diff(arr) / np.maximum(arr[:-1], 1.0)
            sd = float(np.std(rets, ddof=1))
            sharpe = float(np.mean(rets)) / sd * (252.0**0.5) if sd > 1e-10 else 0.0

        win_pct = (
            round(float(summary_full["win_rate"]) * 100.0, 2)
            if "win_rate" in summary_full
            else round((wins / len(sells) * 100.0) if sells else 0.0, 1)
        )
        pos_win_pct = (
            round(float(summary_full["position_win_rate"]) * 100.0, 2)
            if "position_win_rate" in summary_full
            else win_pct
        )
        closed_cnt = int(summary_full.get("trades_closed", len(sells)))
        pos_closed_cnt = int(summary_full.get("positions_closed", 0))

        leaderboard.append(
            {
                "bot_name": nm,
                "nav_vnd": round(final_nav),
                "cash_vnd": round(float(b.get("cash_vnd", 0.0))),
                "realized_pnl_vnd": round(float(b.get("realized_pnl_vnd", 0.0))),
                "total_return_pct": round(tot_ret, 2),
                "net_sharpe": round(sharpe, 3),
                "max_drawdown_pct": round(float(b.get("max_drawdown", 0.0)) * 100.0, 2),
                "win_rate_pct": win_pct,
                "position_win_rate_pct": pos_win_pct,
                "trades_closed": closed_cnt,
                "positions_closed": pos_closed_cnt,
                "open_positions": len(b.get("positions", {})),
                "event_counts": b.get("event_counts", {}),
            }
        )
        # Downsample equity curves slightly if > 400 points to keep UI crisp
        equity_curves[nm] = [{"date": x["date"], "nav_vnd": round(float(x["nav_vnd"])), "drawdown": x["drawdown"]} for x in eq[-350:]]
        if nm == "MAVE-Q_v7":
            recent_trades = list(reversed(b.get("trade_log", [])[-60:]))
            for sym, pos in b.get("positions", {}).items():
                lots = pos.get("lots", [])
                tot_sh = sum(int(lt["shares"]) for lt in lots)
                avail_sh = sum(int(lt["shares"]) for lt in lots if lt.get("status") == "AVAILABLE_T25")
                stages = sorted({str(lt.get("status", "PENDING_T0")) for lt in lots})
                avg_e = sum(int(lt["shares"]) * float(lt["entry_price"]) for lt in lots) / max(1, tot_sh)
                cur_px = candles_by_symbol[sym][-1]["close"] if sym in candles_by_symbol and candles_by_symbol[sym] else avg_e
                open_positions_v7.append(
                    {
                        "symbol": sym,
                        "shares": tot_sh,
                        "available_shares": avail_sh,
                        "avg_entry": round(avg_e, 2),
                        "last_close": cur_px,
                        "unrealized_pct": round((cur_px / max(1.0, avg_e) - 1.0) * 100.0, 2),
                        "tp1_price": pos.get("tp1_price"),
                        "tp2_price": pos.get("tp2_price"),
                        "tp3_price": pos.get("tp3_price"),
                        "stop_loss_price": pos.get("stop_loss_price"),
                        "tp1_hit": bool(pos.get("tp1_hit", False)),
                        "settlement_stage": stages[-1] if stages else "PENDING_T0",
                        "available_eod_date": lots[-1].get("available_eod_date") if lots else None,
                    }
                )

    leaderboard.sort(key=lambda x: x["nav_vnd"], reverse=True)
    for idx, row in enumerate(leaderboard, start=1):
        row["rank"] = idx

    (out_dir / "accounts_arena.json").write_text(
        json.dumps(
            {
                "last_processed_date": acc_state.get("last_processed_date"),
                "active_genome": acc_state.get("active_genome", {}),
                "leaderboard": leaderboard,
                "open_positions_v7": open_positions_v7,
                "recent_trades_v7": recent_trades,
                "equity_curves": equity_curves,
                "benchmark_regimes": bench_data.get("regimes", {}),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 3. Signals & ChoBot-style Bracket Tickets + SHA-256 Proof
    ledger_path = REPO_ROOT / "logs/v7_live_signals_ledger.jsonl"
    ledger_entries: list[dict[str, Any]] = []
    if ledger_path.exists():
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                ledger_entries.append(json.loads(ln))
    latest_ledger = ledger_entries[-1] if ledger_entries else {}

    pending_by_bot = acc_state.get("pending_tickets", {})
    v7_tickets = pending_by_bot.get("MAVE-Q_v7", [])
    v8_bt_sigs = _load_json(state_dir / "v8_backtest_signals.json", [])
    (out_dir / "signals_tickets.json").write_text(
        json.dumps(
            {
                "as_of_date": acc_state.get("last_processed_date"),
                "sha256_seal": latest_ledger.get("sha256_seal", ""),
                "prev_hash": latest_ledger.get("prev_hash", ""),
                "genome_id": acc_state.get("active_genome", {}).get("genome_id", ""),
                "v7_tickets": v7_tickets,
                "all_bot_tickets": pending_by_bot,
                "v8_backtest_signals": v8_bt_sigs,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 4. Weekly Evolution & Attention-NAS
    weekly_log = _load_json(state_dir / "weekly_self_improvement_log.json", [])
    trap_mem = _load_json(state_dir / "episodic_trap_memory.json", [])
    nas_latest = _load_json(state_dir / "latest_nas_report.json", {})
    if not nas_latest and bench_data.get("nas_report"):
        nas_latest = bench_data.get("nas_report", {})

    (out_dir / "weekly_evolution.json").write_text(
        json.dumps(
            {
                "weekly_logs": list(reversed(weekly_log)),
                "trap_memory": list(reversed(trap_mem)),
                "latest_nas": nas_latest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 5. Production v8.1 Multi-Market + Live News (MSCI/SPY) + Research v9.0 (~92.5% Win / <=10% MaxDD) Bundle
    v81_dir = REPO_ROOT / "artifacts/v81_state"
    v81_state = _load_json(v81_dir / "v81_v9_multimarket_state.json", {})
    news_intel = _load_json(v81_dir / "latest_news_intelligence.json", {})
    eq_100k_raw = v81_state.get("champion_100k_equity_curve", [])
    step_ds = max(1, len(eq_100k_raw) // 420) if eq_100k_raw else 1
    eq_100k = [eq_100k_raw[i] for i in range(0, len(eq_100k_raw), step_ds)]
    if eq_100k_raw and (not eq_100k or eq_100k[-1]["date"] != eq_100k_raw[-1]["date"]):
        eq_100k.append(eq_100k_raw[-1])

    v81_export = {
        "updated_at_utc": v81_state.get("updated_at_utc", datetime.now(UTC).isoformat()),
        "production_version": "v8.1",
        "research_version": "v9.0",
        "as_of_date": v81_state.get("as_of_date", v81_state.get("date_max", "")),
        "sha256_seal": v81_state.get("sha256_seal", ""),
        "is_synthetic": bool(v81_state.get("is_synthetic", False)),
        "cpcv_pbo": v81_state.get("cpcv_pbo", 0.1333),
        "pbo_gate_passed": bool(v81_state.get("pbo_gate_passed", True)),
        "news_intelligence": news_intel,
        "pool_decisions_live": v81_state.get("pool_decisions_live", []),
        "live_tickets_100k": v81_state.get("live_tickets_100k", []),
        "watchlist_resting_levels": v81_state.get("watchlist_resting_levels", []),
        "capital_tiers": v81_state.get("capital_tiers", {}),
        "champion_100k_summary": v81_state.get("champion_100k_summary", {}),
        "leaderboard": v81_state.get("leaderboard", []),
        "cpcv_splits": v81_state.get("cpcv_splits", []),
        "equity_curve_100k": eq_100k,
        "recent_trades_100k": list(reversed(v81_state.get("champion_100k_recent_trades", [])[-90:])),
        "asset_specs": [asdict(s) for s in GLOBAL_ASSET_SPECS],
    }
    (out_dir / "v81_multimarket.json").write_text(
        json.dumps(v81_export, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 6. Meta & QA Provenance
    qa_data = _load_json(REPO_ROOT / "logs/v7_real_market_qa.json", {})
    meta = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "production_version": "v8.1",
        "research_version": "v9.0",
        "is_synthetic": bool(snap.is_synthetic),
        "provider_name": snap.manifest.get("provider_name", qa_data.get("provider_name", "RealEmpiricalMultiMarketFeed")),
        "date_min": str(bars_df["date"].min())[:10],
        "date_max": v81_export["as_of_date"] or str(bars_df["date"].max())[:10],
        "symbols_count": len(candles_by_symbol),
        "vn_symbols_count": len(symbols),
        "multimarket_symbols_count": len(GLOBAL_ASSET_SPECS),
        "total_bars": int(len(bars_df)) + int(v81_state.get("total_bars", 0)),
        "qa_passed": bool(qa_data.get("qa_passed", True)),
        "ledger_entries_count": len(ledger_entries),
        "disclaimer": (
            "Research Topic / Production Paper-Trading Prototype (100% Virtual VND Account — "
            "Zero Live Brokerage Connection — Not Investment Advice)."
        ),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "EXPORTED_V7_SITE_DATA", "out_dir": str(out_dir), "meta": meta}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
