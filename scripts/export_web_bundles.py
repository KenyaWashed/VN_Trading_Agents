"""Task 06 (v6): Export MAVE-Q v6.1 Real VN Candles, 10-Bot Arena, Brackets, & ATMOS-NAS JSONs to `site/data/`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.data import SnapshotManager
from vn_rsi.v7_production.tv_market_feed import to_lightweight_charts_candles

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
    snap_id = "vn_real_empirical_snapshot" if (REPO_ROOT / "data/snapshots/vn_real_empirical_snapshot").exists() else "vn_real_v7_snapshot"
    snap = snap_mgr.load_snapshot(snap_id)
    out_dir = REPO_ROOT / "site/data"
    out_dir.mkdir(parents=True, exist_ok=True)

    bars_df = snap.bars.copy()
    bars_df["date_str"] = pd.to_datetime(bars_df["date"]).dt.strftime("%Y-%m-%d")
    bars_recent = bars_df[bars_df["date_str"] >= "2020-01-01"].copy()

    candles_by_symbol: dict[str, list[dict[str, Any]]] = {}
    symbols = sorted(bars_recent["symbol"].unique().tolist())
    for sym in symbols:
        raw_c = to_lightweight_charts_candles(bars_recent, sym)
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

    (out_dir / "market_candles.json").write_text(
        json.dumps({"symbols": sorted(candles_by_symbol.keys()), "candles": candles_by_symbol}, separators=(",", ":")),
        encoding="utf-8",
    )

    arena_state = _load_json(REPO_ROOT / "logs/v6_live_bot_arena.json", {})
    if not arena_state:
        arena_state = _load_json(REPO_ROOT / "artifacts/v6_live_arena/live_portfolio_state.json", {})
    accounts = arena_state.get("accounts", {})

    leaderboard: list[dict[str, Any]] = []
    equity_curves: dict[str, list[dict[str, Any]]] = {}
    recent_trades: list[dict[str, Any]] = []
    open_positions_champ: list[dict[str, Any]] = []

    for nm, b in accounts.items():
        eq = b.get("equity_curve", [])
        navs = [float(x["nav_vnd"]) for x in eq]
        init_cap = float(b.get("initial_capital_vnd", 1_000_000_000.0))
        final_nav = navs[-1] if navs else float(b.get("cash_vnd", init_cap))
        tot_ret = (final_nav / init_cap - 1.0) * 100.0
        sells = [t for t in b.get("trade_log", []) if t.get("side") == "SELL"]
        wins = sum(1 for t in sells if float(t.get("pnl_vnd", 0.0)) > 0.0)
        sharpe = 0.0
        if len(navs) >= 5:
            arr = np.asarray(navs, dtype=float)
            rets = np.diff(arr) / np.maximum(arr[:-1], 1.0)
            sd = float(np.std(rets, ddof=1))
            sharpe = float(np.mean(rets)) / sd * (252.0**0.5) if sd > 1e-10 else 0.0

        leaderboard.append(
            {
                "bot_name": nm,
                "nav_vnd": round(final_nav),
                "cash_vnd": round(float(b.get("cash_vnd", 0.0))),
                "realized_pnl_vnd": round(float(b.get("realized_pnl_vnd", 0.0))),
                "total_return_pct": round(tot_ret, 2),
                "net_sharpe": round(sharpe, 3),
                "max_drawdown_pct": round(float(b.get("max_drawdown", 0.0)) * 100.0, 2),
                "win_rate_pct": round((wins / len(sells) * 100.0) if sells else 0.0, 1),
                "trades_closed": len(sells),
                "open_positions": len(b.get("positions", {})),
                "event_counts": b.get("event_counts", {}),
            }
        )
        equity_curves[nm] = [{"date": x["date"], "nav_vnd": round(float(x["nav_vnd"])), "drawdown": x["drawdown"]} for x in eq[-350:]]
        if nm.startswith("MAVE-Q"):
            recent_trades = list(reversed(b.get("trade_log", [])[-60:]))
            for sym, pos in b.get("positions", {}).items():
                lots = pos.get("lots", [])
                tot_sh = sum(int(lt["shares"]) for lt in lots)
                avail_sh = sum(int(lt["shares"]) for lt in lots if lt.get("status") == "AVAILABLE_T25")
                stages = sorted({str(lt.get("status", "PENDING_T0")) for lt in lots})
                avg_e = sum(int(lt["shares"]) * float(lt["entry_price"]) for lt in lots) / max(1, tot_sh)
                cur_px = candles_by_symbol[sym][-1]["close"] if sym in candles_by_symbol and candles_by_symbol[sym] else avg_e
                open_positions_champ.append(
                    {
                        "symbol": sym,
                        "shares": tot_sh,
                        "available_shares": avail_sh,
                        "avg_entry": round(avg_e, 2),
                        "last_close": cur_px,
                        "unrealized_pct": round((cur_px / max(1.0, avg_e) - 1.0) * 100.0, 2),
                        "tp1_price": pos.get("tp1_price"),
                        "tp2_price": pos.get("tp2_price"),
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
                "last_processed_date": arena_state.get("latest_date"),
                "active_genome": {"genome_id": arena_state.get("champion_genome_id", "v6.1_atmos_champion")},
                "leaderboard": leaderboard,
                "open_positions_v7": open_positions_champ,
                "recent_trades_v7": recent_trades,
                "equity_curves": equity_curves,
                "benchmark_regimes": {},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    ledger_path = REPO_ROOT / "logs/live_forward_signals.jsonl"
    ledger_entries = [json.loads(ln) for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if ledger_path.exists() else []
    latest_ledger = ledger_entries[-1] if ledger_entries else {}

    (out_dir / "signals_tickets.json").write_text(
        json.dumps(
            {
                "as_of_date": arena_state.get("latest_date"),
                "sha256_seal": latest_ledger.get("record_sha256", ""),
                "prev_hash": latest_ledger.get("prev_sha256", ""),
                "genome_id": arena_state.get("champion_genome_id", ""),
                "v7_tickets": arena_state.get("tickets", []),
                "all_bot_tickets": {"MAVE-Q_v6.1": arena_state.get("tickets", [])},
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    nas_data = _load_json(REPO_ROOT / "logs/v6_architecture_search_results.json", {})
    (out_dir / "weekly_evolution.json").write_text(
        json.dumps(
            {
                "weekly_logs": [],
                "trap_memory": [],
                "latest_nas": nas_data,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    qa_data = _load_json(REPO_ROOT / "logs/v6_real_market_qa.json", {})
    meta = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "is_synthetic": bool(snap.is_synthetic),
        "provider_name": snap.manifest.get("provider_name", qa_data.get("provider_name", "RealEmpiricalVNFeed")),
        "date_min": str(bars_df["date"].min())[:10],
        "date_max": str(bars_df["date"].max())[:10],
        "symbols_count": len(symbols),
        "total_bars": int(len(bars_df)),
        "qa_passed": bool(qa_data.get("qa_passed", True)),
        "ledger_entries_count": len(ledger_entries),
        "disclaimer": (
            "Research Topic / MAVE-Q v6.1 ATMOS-NAS Study (100% Virtual VND Arena — "
            "Zero Live Brokerage Connection — Not Investment Advice)."
        ),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "EXPORTED_WEB_BUNDLES", "out_dir": str(out_dir), "meta": meta}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
