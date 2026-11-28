"""Strictly causal Live-Step & Event-Replay Stream Arena for MAVE-Q v6.1 vs 9 Rival Bots."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from vn_rsi.data.market_rules import MarketRulesConfig
from vn_rsi.data.snapshots import MarketSnapshot
from vn_rsi.dsl.ast_spec import compute_feature_panel
from vn_rsi.live_arena.live_blotter import StatefulT25Blotter, append_live_forward_ledger
from vn_rsi.live_arena.trading_bots import BaseBracketBot, build_9_rival_bots
from vn_rsi.models.attention_nas import HybridCellGenome
from vn_rsi.models.maveq_v7_engine import DEFAULT_V7_GENOME, MAVEQv7Engine
from vn_rsi.v7_production.market_calendar import VNMarketCalendar
from vn_rsi.v7_production.paper_broker import SignalTicket, build_bars_by_date


@dataclass(frozen=True)
class MarketTickEvent:
    """Strictly causal single-session market tick (`bars <= t`)."""

    session_date: date
    symbols_count: int


def _emit_maveq_tickets(
    engine: MAVEQv7Engine,
    score_row: pd.Series,
    atr_row: pd.Series,
    bars_today: dict[str, Any],
    signal_date: str,
    regime: str,
    top_k: int = 5,
    capital_vnd: float = 1_000_000_000.0,
) -> list[SignalTicket]:
    if regime in ("BEAR_DEFENSE", "LIQUIDITY_CRUNCH"):
        return []
    valid = [
        (str(sym), float(val))
        for sym, val in score_row.items()
        if pd.notna(val) and float(val) > 0.35 and str(sym) in bars_today and not bars_today[str(sym)].is_halted
    ]
    valid.sort(key=lambda x: x[1], reverse=True)
    tickets: list[SignalTicket] = []
    for sym, sc in valid[:top_k]:
        bar = bars_today[sym]
        atr = float(atr_row.get(sym, 0.024)) if pd.notna(atr_row.get(sym, 0.024)) else 0.024
        brk = engine.quantile_head.build_bracket(
            symbol=sym,
            close_px=bar.close,
            atr_pct=atr,
            alpha_z=sc,
            floor_px=bar.floor_price,
            ceiling_px=bar.ceiling_price,
        )
        shares = (int((capital_vnd / max(1, top_k)) / max(100.0, brk.entry_high)) // 100) * 100
        if shares < 100:
            shares = 100
        tickets.append(
            SignalTicket(
                symbol=sym,
                signal_date=signal_date,
                action="BUY_BRACKET",
                entry_low=brk.entry_low,
                entry_high=brk.entry_high,
                tp1_price=brk.tp1_price,
                tp2_price=brk.tp2_price,
                trailing_stop_pct=brk.trailing_stop_pct,
                stop_loss_price=brk.stop_loss_price,
                risk_reward_ratio=brk.risk_reward_ratio,
                position_size_shares=shares,
                confidence_pct=brk.confidence_pct,
                veteran_rationale_vi=(
                    f"ATMOS-NAS {engine.genome.genome_id} | regime={regime} | alpha_z={sc:+.2f} | "
                    f"RR=1:{brk.risk_reward_ratio:.2f}"
                ),
                bot_name="MAVE-Q_v6.1",
            )
        )
    return tickets


def _build_leaderboard(
    brokers: dict[str, StatefulT25Blotter],
    last_bars: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, b in brokers.items():
        nav = b.current_nav(last_bars)
        ret_pct = (nav / max(1.0, b.initial_capital_vnd) - 1.0) * 100.0
        rows.append(
            {
                "bot_name": name,
                "nav_vnd": round(nav, 0),
                "total_return_pct": round(ret_pct, 2),
                "max_drawdown_pct": round(b.max_drawdown * 100.0, 2),
                "cash_vnd": round(b.cash_vnd, 0),
                "open_positions": len(b.positions),
                "trades": len(b.trade_log),
                "events": dict(b.event_counts),
            }
        )
    rows.sort(key=lambda r: float(r["nav_vnd"]), reverse=True)
    return rows


def run_live_arena(
    snapshot: MarketSnapshot,
    market_rules: MarketRulesConfig,
    mode: str = "live-step",
    state_dir: str | Path = "artifacts/v6_live_arena",
    ledger_path: str | Path = "logs/live_forward_signals.jsonl",
    champion_genome: HybridCellGenome | None = None,
) -> dict[str, Any]:
    """Run either incremental `--mode live-step` or causal day-by-day `--mode event-replay`."""
    if mode not in ("live-step", "event-replay"):
        raise ValueError(f"Unsupported mode: {mode}")

    t0 = time.time()
    s_dir = Path(state_dir)
    s_dir.mkdir(parents=True, exist_ok=True)
    l_path = Path(ledger_path)

    calendar = VNMarketCalendar()
    genome = champion_genome or DEFAULT_V7_GENOME
    top_k = 5
    capital_vnd = 1_000_000_000.0

    rivals: list[BaseBracketBot] = build_9_rival_bots()
    brokers: dict[str, StatefulT25Blotter] = {
        "MAVE-Q_v6.1": StatefulT25Blotter("MAVE-Q_v6.1", market_rules, calendar, capital_vnd, max_positions=top_k)
    }
    for rb in rivals:
        brokers[rb.bot_name] = StatefulT25Blotter(
            rb.bot_name, market_rules, calendar, capital_vnd, max_positions=top_k
        )

    dates_list, by_date = build_bars_by_date(snapshot.bars)
    if len(dates_list) < 30:
        raise ValueError("Snapshot must contain at least 30 trading sessions.")

    panel = compute_feature_panel(snapshot.bars, snapshot.fundamentals_pit)
    close_df = panel["close"]
    fwd_20d = close_df.shift(-20) / close_df - 1.0
    rival_scores = {rb.bot_name: rb.compute_score_matrix(panel) for rb in rivals}
    rival_atr = engine_atr = MAVEQv7Engine.compute_causal_atr_pct if hasattr(MAVEQv7Engine, "compute_causal_atr_pct") else None
    del rival_atr, engine_atr

    from vn_rsi.models.maveq_v7_engine import ConformalQuantileForecastHead

    atr_df = ConformalQuantileForecastHead.compute_causal_atr_pct(panel)

    # Fit strictly causally on prefix before simulation window
    sim_start_idx = max(25, len(dates_list) - (12 if mode == "live-step" else len(dates_list) - 120))
    if mode == "event-replay":
        sim_start_idx = min(120, max(25, len(dates_list) // 3))

    fit_end_idx = max(25, sim_start_idx - 21)
    train_dates = pd.DatetimeIndex(close_df.index[:fit_end_idx])
    engine = MAVEQv7Engine(genome=genome, seed=2026, horizon_days=20, top_k=top_k)
    engine.fit(panel, train_dates, fwd_20d)
    sig_wide, regime_series, _ = engine.predict_signals_and_brackets(panel)

    pending: dict[str, list[SignalTicket]] = {name: [] for name in brokers}
    latest_maveq_tickets: list[SignalTicket] = []
    latest_regime = "NORMAL"

    for i in range(sim_start_idx, len(dates_list)):
        d = dates_list[i]
        d_str = d.isoformat()
        bars_today = by_date[d]
        for b_name, broker in brokers.items():
            broker.process_trading_day(d, bars_today, pending.get(b_name, []))

        ts = pd.Timestamp(d)
        atr_row = atr_df.loc[ts] if ts in atr_df.index else atr_df.iloc[-1]
        reg_val = str(regime_series.loc[ts]) if ts in regime_series.index else "NORMAL"
        sc_row = sig_wide.loc[ts] if ts in sig_wide.index else sig_wide.iloc[-1]

        m_tkts = _emit_maveq_tickets(engine, sc_row, atr_row, bars_today, d_str, reg_val, top_k=top_k, capital_vnd=capital_vnd)
        pending["MAVE-Q_v6.1"] = m_tkts
        latest_maveq_tickets = m_tkts
        latest_regime = reg_val

        for rb in rivals:
            r_mat = rival_scores[rb.bot_name]
            r_row = r_mat.loc[ts] if ts in r_mat.index else r_mat.iloc[-1]
            pending[rb.bot_name] = rb.emit_tickets_for_date(
                r_row, atr_row, bars_today, d_str, top_k=top_k, capital_vnd=capital_vnd
            )

    last_date = dates_list[-1]
    last_bars = by_date[last_date]
    append_live_forward_ledger(l_path, last_date.isoformat(), latest_regime, latest_maveq_tickets)

    res: dict[str, Any] = {
        "mode": mode,
        "latest_date": last_date.isoformat(),
        "regime": latest_regime,
        "champion_genome_id": genome.genome_id,
        "latency_ms": round((time.time() - t0) * 1000.0, 2),
        "leaderboard": _build_leaderboard(brokers, last_bars),
        "tickets": [t.to_dict() for t in latest_maveq_tickets],
        "accounts": {k: v.blotter_snapshot() for k, v in brokers.items()},
    }
    (s_dir / "live_portfolio_state.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return res
