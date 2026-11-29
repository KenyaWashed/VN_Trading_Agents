"""Circadian Market-Calendar Orchestrator (`MODE_TRADING_DAY` vs `MODE_MARKET_CLOSED_WEEKLY_RSI`).

On Trading Days (Mon-Fri, non-holiday):
  - Settles T+2.5 lots, executes Entry / TP1 / TP2 / Trailing / Hard SL bracket fills across 10 accounts
    (`MAVE-Q_v7` + 9 rivals), generates next-day Bracket Tickets, appends SHA-256 chained proof to
    `logs/v7_live_signals_ledger.jsonl`, and persists `artifacts/v7_state/accounts_state.json`.

On Market-Closed Days (Weekends & VN Holidays):
  - Executes the 5-Step Weekly Consolidation & Self-Improvement Cycle:
    (A) Weekly Post-Mortem
    (B) Episodic Trap Memory Consolidation
    (C) Attention-Unit NAS Evolution (`ATMOS-NAS`) strictly on historical window <= Friday
    (D) Anti-Overfit Promotion Gate (`CPCV PBO < 0.15` mandatory; overfit candidates REJECTED!)
    (E) Weekly Vietnamese Intelligence Digest (`artifacts/v7_state/weekly_self_improvement_log.json`)
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from vn_rsi.data.market_rules import MarketRulesConfig
from vn_rsi.data.snapshots import MarketSnapshot
from vn_rsi.dsl.ast_spec import compute_feature_panel
from vn_rsi.models.attention_nas import HybridCellGenome
from vn_rsi.models.maveq_v7_engine import (
    DEFAULT_V7_GENOME,
    MAVEQv7Engine,
    V7ATMOSNASSelector,
    V7NASReport,
    round_hose_tick,
)
from vn_rsi.v7_production.market_calendar import (
    MODE_TRADING_DAY,
    VNMarketCalendar,
)
from vn_rsi.v7_production.paper_broker import (
    DayBar,
    SignalTicket,
    VirtualPaperBroker,
    build_bars_by_date,
    compute_vn_risk_shares,
)
from vn_rsi.v7_production.rival_bots import (
    BaseBracketBot,
    _causal_atr_pct,
    build_9_rival_bots,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_v7_signal_ledger(ledger_path: Path) -> tuple[bool, int]:
    """Verify SHA-256 hash chain integrity of `logs/v7_live_signals_ledger.jsonl`."""
    if not ledger_path.exists():
        return True, 0
    lines = [ln.strip() for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prev_hash = "GENESIS_V7"
    for ln in lines:
        rec = json.loads(ln)
        if rec.get("prev_hash") != prev_hash:
            return False, len(lines)
        recorded = rec.pop("sha256_seal", "")
        recomputed = _sha256_text(json.dumps(rec, sort_keys=True, ensure_ascii=False))
        if recorded != recomputed:
            return False, len(lines)
        prev_hash = recorded
    return True, len(lines)


class CircadianOrchestrator:
    """Circadian Paper-Trading & Weekly Anti-Overfit Self-Improvement Orchestrator."""

    def __init__(
        self,
        market_rules: MarketRulesConfig,
        state_dir: str | Path = "artifacts/v7_state",
        ledger_path: str | Path = "logs/v7_live_signals_ledger.jsonl",
        initial_capital_vnd: float = 1_000_000_000.0,
        top_k: int = 6,
        seed: int = 2026,
        horizon_days: int = 20,
        min_alpha_z: float = 0.45,
        intraday_same_day: bool = False,
        v8_pyramid_mode: bool = True,
    ) -> None:
        self.market_rules = market_rules
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.initial_capital_vnd = float(initial_capital_vnd)
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.horizon_days = max(1, int(horizon_days))
        self.min_alpha_z = float(min_alpha_z)
        self.intraday_same_day = bool(intraday_same_day)
        self.v8_pyramid_mode = bool(v8_pyramid_mode)
        self.calendar = VNMarketCalendar()
        self.rivals: list[BaseBracketBot] = build_9_rival_bots()

        self.accounts_state_path = self.state_dir / "accounts_state.json"
        self.weekly_log_path = self.state_dir / "weekly_self_improvement_log.json"
        self.trap_memory_path = self.state_dir / "episodic_trap_memory.json"
        self.latest_nas_path = self.state_dir / "latest_nas_report.json"
        self.v8_bt_signals_path = self.state_dir / "v8_backtest_signals.json"

        self.active_genome: HybridCellGenome = DEFAULT_V7_GENOME
        self.incumbent_nas_objective: float = 0.0
        self.brokers: dict[str, VirtualPaperBroker] = {}
        self.pending_tickets: dict[str, list[SignalTicket]] = {}
        self.last_processed_date: str | None = None
        self._init_or_load_state()

    def _init_fresh_accounts(self) -> None:
        names = ["MAVE-Q_v7"] + [b.bot_name for b in self.rivals]
        self.brokers = {
            nm: VirtualPaperBroker(
                bot_name=nm,
                market_rules=self.market_rules,
                calendar=self.calendar,
                initial_capital_vnd=self.initial_capital_vnd,
                max_positions=self.top_k,
                intraday_same_day=self.intraday_same_day,
                v8_pyramid_mode=(self.v8_pyramid_mode if nm == "MAVE-Q_v7" else False),
            )
            for nm in names
        }
        self.pending_tickets = {nm: [] for nm in names}
        self.last_processed_date = None

    def _init_or_load_state(self) -> None:
        if not self.accounts_state_path.exists():
            self._init_fresh_accounts()
            return
        try:
            data = json.loads(self.accounts_state_path.read_text(encoding="utf-8"))
            self.active_genome = HybridCellGenome.from_dict(data.get("active_genome", DEFAULT_V7_GENOME.to_dict()))
            self.incumbent_nas_objective = float(data.get("incumbent_nas_objective", 0.0))
            self.last_processed_date = data.get("last_processed_date")
            self.brokers = {
                nm: VirtualPaperBroker.from_dict(bdict, self.market_rules, self.calendar)
                for nm, bdict in data.get("brokers", {}).items()
            }
            self.pending_tickets = {
                nm: [SignalTicket(**td) for td in tlist]
                for nm, tlist in data.get("pending_tickets", {}).items()
            }
            if "MAVE-Q_v7" not in self.brokers:
                self._init_fresh_accounts()
        except Exception:
            self._init_fresh_accounts()

    def save_state(self) -> None:
        payload = {
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "last_processed_date": self.last_processed_date,
            "active_genome": self.active_genome.to_dict(),
            "incumbent_nas_objective": round(self.incumbent_nas_objective, 5),
            "brokers": {nm: b.to_dict() for nm, b in self.brokers.items()},
            "pending_tickets": {
                nm: [t.to_dict() for t in tlist] for nm, tlist in self.pending_tickets.items()
            },
        }
        self.accounts_state_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _append_sealed_tickets(self, as_of_date: str, tickets_by_bot: dict[str, list[SignalTicket]]) -> str:
        prev_hash = "GENESIS_V7"
        if self.ledger_path.exists():
            lines = [ln.strip() for ln in self.ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                prev_hash = str(json.loads(lines[-1]).get("sha256_seal", "GENESIS_V7"))
        rec: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "as_of_date": as_of_date,
            "prev_hash": prev_hash,
            "genome_id": self.active_genome.genome_id,
            "v7_tickets": [t.to_dict() for t in tickets_by_bot.get("MAVE-Q_v7", [])],
            "bot_ticket_counts": {nm: len(tl) for nm, tl in tickets_by_bot.items()},
        }
        rec["sha256_seal"] = _sha256_text(json.dumps(rec, sort_keys=True, ensure_ascii=False))
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return str(rec["sha256_seal"])

    def _compute_forward_target(self, panel: dict[str, pd.DataFrame], train_dates: pd.DatetimeIndex) -> pd.DataFrame:
        close = panel["close"]
        if self.intraday_same_day and self.horizon_days == 1:
            open_df = panel.get("open", close).reindex_like(close).fillna(close).clip(lower=1.0)
            high_df = panel.get("high", close).reindex_like(close).fillna(close)
            nxt_o = open_df.shift(-1)
            nxt_c = close.shift(-1)
            nxt_h = high_df.shift(-1)
            body_ret = (nxt_c - nxt_o) / nxt_o
            upside_imp = (nxt_h - nxt_o) / nxt_o
            # Penalize FOMO gap-ups > +1.0% where intraday tickets cancel or get faded
            gap_up = (nxt_o / close.clip(lower=1.0)) - 1.0
            fomo_pen = np.where(gap_up > 0.010, -0.015, 0.0)
            target = 0.72 * body_ret + 0.28 * upside_imp + fomo_pen
            return target.reindex(index=train_dates)
        return (close.shift(-self.horizon_days) / close - 1.0).reindex(index=train_dates)

    @staticmethod
    def _compute_intraday_sniper_panel(panel: dict[str, pd.DataFrame]) -> dict[str, Any]:
        """Strictly causal EOD(t) washout + trend resilience features for d+1 intraday Buy-Zone sniper."""
        close = panel["close"]
        low_df = panel.get("low", close).reindex_like(close).fillna(close)
        high_df = panel.get("high", close).reindex_like(close).fillna(close)
        ret1 = close.pct_change(1, fill_method=None)
        ret5 = close.pct_change(5, fill_method=None)
        ret20 = close.pct_change(20, fill_method=None)
        ret60 = close.pct_change(60, fill_method=None)
        ibs = (close - low_df) / (high_df - low_df).replace(0, np.nan)
        mkt5 = ret5.mean(axis=1).fillna(0.0)
        mkt20 = ret20.mean(axis=1).fillna(0.0)
        return {
            "ret1": ret1,
            "ret5": ret5,
            "ret20": ret20,
            "ret60": ret60,
            "ibs": ibs,
            "mkt5": mkt5,
            "mkt20": mkt20,
        }

    def _generate_v7_tickets(
        self,
        engine: MAVEQv7Engine,
        sig_row: pd.Series,
        atr_row: pd.Series,
        bars_today: dict[str, DayBar],
        regime_label: str,
        as_of_date: str,
        open_positions_count: int = 0,
        current_equity_vnd: float | None = None,
        sniper_ctx_at_ts: dict[str, Any] | None = None,
        is_live_latest: bool = False,
    ) -> list[SignalTicket]:
        # v7.2 Regime-Adaptive Intraday Liquidity-Pocket Sniper (`tradingbot` / `Pro Vàng` adapted to HOSE)
        if regime_label == "Epistemic_Abstain_Cash" or "Crunch" in regime_label:
            return []
        if (not self.intraday_same_day) and ("Bear" in regime_label) and (not is_live_latest):
            return []
        slots_left = max(0, self.top_k - int(open_positions_count))
        if slots_left <= 0:
            return []

        eq_vnd = float(current_equity_vnd if current_equity_vnd is not None else self.initial_capital_vnd)
        chosen_modes: list[tuple[str, float, str]] = []

        if self.intraday_same_day and sniper_ctx_at_ts is not None:
            mkt5_v = float(sniper_ctx_at_ts.get("mkt5", 0.0))
            mkt20_v = float(sniper_ctx_at_ts.get("mkt20", 0.0))
            if (not is_live_latest) and (mkt20_v < -0.045 or mkt5_v < -0.032):
                return []
            r1_s: pd.Series = sniper_ctx_at_ts["ret1"]
            r5_s: pd.Series = sniper_ctx_at_ts["ret5"]
            r20_s: pd.Series = sniper_ctx_at_ts["ret20"]
            r60_s: pd.Series = sniper_ctx_at_ts["ret60"]
            ib_s: pd.Series = sniper_ctx_at_ts["ibs"]

            for sym, val in sig_row.items():
                sym_s = str(sym)
                if sym_s not in bars_today or bars_today[sym_s].is_halted:
                    continue
                az = float(val) if np.isfinite(val) else 0.0
                r1 = float(r1_s.get(sym_s, np.nan))
                r5 = float(r5_s.get(sym_s, np.nan))
                r20 = float(r20_s.get(sym_s, np.nan))
                r60 = float(r60_s.get(sym_s, np.nan))
                ib = float(ib_s.get(sym_s, np.nan))
                if (
                    np.isfinite(r1)
                    and np.isfinite(r5)
                    and np.isfinite(r20)
                    and np.isfinite(ib)
                    and r1 <= -0.024
                    and r5 >= -0.085
                    and ib <= 0.26
                    and r20 >= -0.035
                ):
                    rank_sc = 10.0 + (-r1 * 30.0) + (0.30 - ib) + 0.25 * float(np.clip(az, -1.0, 2.5))
                    chosen_modes.append((sym_s, rank_sc, "WASHOUT"))
                elif (
                    np.isfinite(r20)
                    and np.isfinite(r60)
                    and np.isfinite(r5)
                    and r20 >= 0.015
                    and r60 >= 0.010
                    and r5 >= -0.045
                ):
                    rank_sc = 2.0 + r20 * 10.0 + r60 * 5.0 + 0.35 * float(np.clip(az, -1.0, 3.0))
                    chosen_modes.append((sym_s, rank_sc, "LEADER_DIP"))
            chosen_modes.sort(key=lambda x: x[1], reverse=True)
            chosen_modes = chosen_modes[:slots_left]
        else:
            pb_default = "V8_PYRAMID" if self.v8_pyramid_mode else "NONE"
            req_z = 1.65 if ("Bear" in regime_label and is_live_latest) else self.min_alpha_z
            cap_slots = min(2, slots_left) if ("Bear" in regime_label and is_live_latest) else slots_left
            valid = [
                (str(sym), float(val), pb_default)
                for sym, val in sig_row.items()
                if np.isfinite(val)
                and float(val) >= req_z
                and str(sym) in bars_today
                and not bars_today[str(sym)].is_halted
            ]
            valid.sort(key=lambda x: x[1], reverse=True)
            chosen_modes = valid[:cap_slots]

        tickets: list[SignalTicket] = []
        for sym, sc, pb_mode in chosen_modes:
            bar = bars_today[sym]
            atr = float(np.clip(atr_row.get(sym, 0.022), 0.012, 0.048))
            nxt_flr = round_hose_tick(bar.close * 0.93)
            nxt_ceil = round_hose_tick(bar.close * 1.07)
            az_raw = float(sig_row.get(sym, sc)) if np.isfinite(sig_row.get(sym, np.nan)) else 1.2
            br = engine.quantile_head.build_bracket(
                symbol=sym,
                close_px=bar.close,
                atr_pct=atr,
                alpha_z=max(0.8, az_raw),
                floor_px=nxt_flr,
                ceiling_px=nxt_ceil,
                pullback_mode=pb_mode,
            )
            mid_e = 0.5 * (br.entry_low + br.entry_high)
            if self.intraday_same_day:
                shares = compute_vn_risk_shares(
                    equity_vnd=eq_vnd,
                    risk_pct=0.0320,
                    entry_price=mid_e,
                    stop_loss_price=br.stop_loss_price,
                )
                lock_note = (
                    "T+0 Intraday (Pro Vàng Rules): Đón Limit vùng hỗ trợ đầu phiên, "
                    "chốt 50% @TP1 + dời SL Hòa vốn, khóa lãi @TP2, tất toán ATC 14:45"
                )
                exec_style = "INTRADAY_SAME_DAY"
                setup_tag = "Rũ bỏ cạn cung" if pb_mode == "WASHOUT" else "Đón nhúng cổ dẫn dắt"
                rationale = (
                    f"[MAVE-Q v7.2 Intraday | {setup_tag}] Alpha={az_raw:+.2f}, "
                    f"Buy-Zone [{br.entry_low:,.0f}-{br.entry_high:,.0f}], "
                    f"TP1={br.tp1_price:,.0f} (chốt 50% + dời SL Hòa vốn) / TP2={br.tp2_price:,.0f} / TP3={br.tp3_price:,.0f}, "
                    f"SL={br.stop_loss_price:,.0f} (R:R={br.risk_reward_ratio:.2f}) — Tất toán trong ngày tại ATC."
                )
            else:
                inv_vol_mult = float(np.clip(0.025 / atr, 0.70, 1.25))
                target_vnd = (self.initial_capital_vnd / float(self.top_k)) * inv_vol_mult
                shares = (int(target_vnd // max(1000.0, br.entry_high)) // 100) * 100
                lock_note = "Tháp v8.0 (Khóa T+2.5): Chốt 25% @TP1 (+3.3% & dời SL Hòa vốn bù phí +1.0%), 35% @TP2, gồng 40% Runner @TP3 + Trailing"
                exec_style = "V8_PYRAMID_T25" if self.v8_pyramid_mode else "SWING_T25"
                rationale = (
                    f"[MAVE-Q v8.0 Chronos-Apex | {regime_label}] Alpha={az_raw:+.2f}, Entry [{br.entry_low:,.0f}-{br.entry_high:,.0f}], "
                    f"TP1={br.tp1_price:,.0f} (chốt 25% + khóa BE+Fee) / TP2={br.tp2_price:,.0f} / TP3={br.tp3_price:,.0f}, "
                    f"SL={br.stop_loss_price:,.0f} (R:R={br.risk_reward_ratio:.2f})."
                )
            tickets.append(
                SignalTicket(
                    symbol=sym,
                    signal_date=as_of_date,
                    action="BUY_BRACKET",
                    entry_low=br.entry_low,
                    entry_high=br.entry_high,
                    tp1_price=br.tp1_price,
                    tp2_price=br.tp2_price,
                    trailing_stop_pct=br.trailing_stop_pct,
                    stop_loss_price=br.stop_loss_price,
                    risk_reward_ratio=br.risk_reward_ratio,
                    position_size_shares=max(100, shares),
                    confidence_pct=br.confidence_pct,
                    veteran_rationale_vi=rationale,
                    t25_lock_note=lock_note,
                    bot_name="MAVE-Q_v7",
                    tp3_price=br.tp3_price,
                    execution_style=exec_style,
                )
            )
        return tickets

    def run_trading_day_cycle(
        self,
        snapshot: MarketSnapshot,
        as_of_date: date | None = None,
    ) -> dict[str, Any]:
        """Execute one live daily trading-day cycle on latest bar <= as_of_date."""
        all_dates, bars_by_date = build_bars_by_date(snapshot.bars)
        if not all_dates:
            raise ValueError("Empty snapshot bars.")
        target_d = all_dates[-1] if as_of_date is None else max((d for d in all_dates if d <= as_of_date), default=all_dates[-1])
        target_ts = pd.Timestamp(target_d)

        # Slice strictly causal history <= target_d
        hist_bars = snapshot.bars[snapshot.bars["date"] <= target_ts].copy()
        hist_pit = (
            snapshot.fundamentals_pit[snapshot.fundamentals_pit["announcement_date"] <= target_ts].copy()
            if not snapshot.fundamentals_pit.empty
            else snapshot.fundamentals_pit
        )
        panel = compute_feature_panel(hist_bars, hist_pit)
        close = panel["close"]
        dates_idx = pd.DatetimeIndex(close.index)
        safe_end = max(10, len(dates_idx) - (self.horizon_days + 1))
        train_dates = dates_idx[:safe_end]
        fwd = self._compute_forward_target(panel, train_dates)

        engine = MAVEQv7Engine(genome=self.active_genome, seed=self.seed, horizon_days=self.horizon_days, top_k=self.top_k)
        engine.fit(panel, train_dates, fwd)
        v7_sig, v7_reg, atr_df = engine.predict_signals_and_brackets(panel)

        bars_today = bars_by_date[target_d]
        if self.last_processed_date != target_d.isoformat():
            for nm, broker in self.brokers.items():
                broker.process_trading_day(target_d, bars_today, self.pending_tickets.get(nm, []))

        d_str = target_d.isoformat()
        sig_ts = dates_idx[-1]
        sniper_p = self._compute_intraday_sniper_panel(panel)
        sniper_at_ts = {
            "ret1": sniper_p["ret1"].loc[sig_ts],
            "ret5": sniper_p["ret5"].loc[sig_ts],
            "ret20": sniper_p["ret20"].loc[sig_ts],
            "ret60": sniper_p["ret60"].loc[sig_ts],
            "ibs": sniper_p["ibs"].loc[sig_ts],
            "mkt5": float(sniper_p["mkt5"].loc[sig_ts]),
            "mkt20": float(sniper_p["mkt20"].loc[sig_ts]),
        }
        v7_nav = self.brokers["MAVE-Q_v7"].current_nav(bars_today)
        new_tickets: dict[str, list[SignalTicket]] = {}
        new_tickets["MAVE-Q_v7"] = self._generate_v7_tickets(
            engine,
            v7_sig.loc[sig_ts],
            atr_df.loc[sig_ts],
            bars_today,
            str(v7_reg.loc[sig_ts]),
            d_str,
            open_positions_count=len(self.brokers["MAVE-Q_v7"].positions),
            current_equity_vnd=v7_nav,
            sniper_ctx_at_ts=sniper_at_ts,
            is_live_latest=True,
        )
        for rival in self.rivals:
            r_sc = rival.compute_score_matrix(panel).loc[sig_ts]
            r_nav = self.brokers[rival.bot_name].current_nav(bars_today)
            new_tickets[rival.bot_name] = rival.emit_tickets_for_date(
                r_sc,
                atr_df.loc[sig_ts],
                bars_today,
                d_str,
                top_k=self.top_k,
                capital_vnd=r_nav,
                intraday_same_day=self.intraday_same_day,
            )

        self.pending_tickets = new_tickets
        self.last_processed_date = d_str
        seal = self._append_sealed_tickets(d_str, new_tickets)
        self.save_state()

        leaderboard = sorted(
            [b.performance_summary() for b in self.brokers.values()],
            key=lambda x: x["nav_vnd"],
            reverse=True,
        )
        return {
            "mode": MODE_TRADING_DAY,
            "as_of_date": d_str,
            "sha256_seal": seal,
            "v7_tickets_emitted": len(new_tickets["MAVE-Q_v7"]),
            "leaderboard": leaderboard,
        }

    def run_weekend_self_improvement_cycle(
        self,
        snapshot: MarketSnapshot,
        as_of_date: date | None = None,
        override_nas_report: V7NASReport | None = None,
        fast_noise_mode: bool = True,
    ) -> dict[str, Any]:
        """5-Step Weekend Consolidation & Anti-Overfit Promotion Cycle (`CPCV PBO < 0.15`)."""
        all_dates, _ = build_bars_by_date(snapshot.bars)
        cutoff_d = all_dates[-1] if as_of_date is None else max((d for d in all_dates if d <= as_of_date), default=all_dates[-1])
        cutoff_ts = pd.Timestamp(cutoff_d)

        # Step A: Weekly Post-Mortem
        v7_broker = self.brokers["MAVE-Q_v7"]
        recent_trades = v7_broker.trade_log[-25:]
        sl_hits = [tr for tr in recent_trades if "SL" in str(tr.get("reason", ""))]
        tp_hits = [tr for tr in recent_trades if "TP" in str(tr.get("reason", "")) or "TRAILING" in str(tr.get("reason", ""))]
        fomo_saved = v7_broker.event_counts.get("CANCELLED_FOMO_GAP", 0)
        t25_locks = v7_broker.event_counts.get("LOCKED_T25", 0)
        floor_traps = v7_broker.event_counts.get("FLOOR_TRAPPED", 0)

        # Step B: Memory & Trap Consolidation
        trap_mem: list[dict[str, Any]] = []
        if self.trap_memory_path.exists():
            trap_mem = json.loads(self.trap_memory_path.read_text(encoding="utf-8"))
        trap_mem.append(
            {
                "date": cutoff_d.isoformat(),
                "fomo_gaps_avoided": fomo_saved,
                "t25_locked_incidents": t25_locks,
                "floor_trapped_incidents": floor_traps,
                "recent_sl_count": len(sl_hits),
                "recent_tp_count": len(tp_hits),
            }
        )
        self.trap_memory_path.write_text(json.dumps(trap_mem[-100:], indent=2, ensure_ascii=False), encoding="utf-8")

        # Step C: Architecture & Weight Evolution on expanding history <= cutoff_d
        if override_nas_report is not None:
            nas_rep = override_nas_report
        else:
            hist_bars = snapshot.bars[snapshot.bars["date"] <= cutoff_ts].copy()
            hist_pit = (
                snapshot.fundamentals_pit[snapshot.fundamentals_pit["announcement_date"] <= cutoff_ts].copy()
                if not snapshot.fundamentals_pit.empty
                else snapshot.fundamentals_pit
            )
            sel = V7ATMOSNASSelector(
                market_rules=self.market_rules,
                bars_df=hist_bars,
                fundamentals_pit=hist_pit,
                top_k=self.top_k,
                capital_vnd=self.initial_capital_vnd,
                seed=self.seed,
            )
            nas_rep = sel.run(fast_noise_mode=fast_noise_mode)

        # Step D: Anti-Overfit Promotion Gate (CPCV PBO < 0.15 strictly enforced!)
        cand_m = nas_rep.champion_metrics
        cand_pbo = float(cand_m.pbo_assigned)
        glob_pbo = float(nas_rep.global_pbo)
        promoted = False
        if (
            cand_m.passed_all_gates
            and cand_pbo < 0.15
            and glob_pbo < 0.15
            and cand_m.nas_objective > self.incumbent_nas_objective
        ):
            self.active_genome = nas_rep.champion_genome
            self.incumbent_nas_objective = float(cand_m.nas_objective)
            promoted = True
            gate_status = "PROMOTED_NEW_CHAMPION"
            digest_vi = (
                f"Chu kỳ tự học cuối tuần ({cutoff_d.isoformat()}): Thăng cấp kiến trúc `{self.active_genome.genome_id}` "
                f"sau khi vượt cổng CPCV (PBO={cand_pbo:.3f} < 0.15, Global PBO={glob_pbo:.3f}, "
                f"OOS Sharpe={cand_m.median_cpcv_oos_sharpe:.3f}, Haircut={cand_m.haircut_ratio*100:.1f}%). "
                f"Đã chặn {fomo_saved} bẫy nhảy gap FOMO và ghi nhận {t25_locks} lượt khóa T+2.5."
            )
        else:
            gate_status = "REJECTED_ANTI_OVERFIT"
            digest_vi = (
                f"Chu kỳ tự học cuối tuần ({cutoff_d.isoformat()}): BÁC BỎ ứng viên `{nas_rep.champion_genome.genome_id}` "
                f"(PBO={cand_pbo:.3f}, Global PBO={glob_pbo:.3f}, Passed={cand_m.passed_all_gates}, "
                f"Obj={cand_m.nas_objective:.3f} vs Incumbent={self.incumbent_nas_objective:.3f}). "
                f"Giữ nguyên kiến trúc an toàn `{self.active_genome.genome_id}` để bảo vệ tài khoản tuần tới."
            )

        # Step E: Weekly Intelligence Digest
        weekly_logs: list[dict[str, Any]] = []
        if self.weekly_log_path.exists():
            weekly_logs = json.loads(self.weekly_log_path.read_text(encoding="utf-8"))
        entry = {
            "date": cutoff_d.isoformat(),
            "gate_status": gate_status,
            "promoted": promoted,
            "active_genome_id": self.active_genome.genome_id,
            "candidate_genome_id": nas_rep.champion_genome.genome_id,
            "candidate_pbo": round(cand_pbo, 4),
            "global_pbo": round(glob_pbo, 4),
            "candidate_oos_sharpe": round(cand_m.median_cpcv_oos_sharpe, 4),
            "candidate_nas_objective": round(cand_m.nas_objective, 4),
            "incumbent_nas_objective": round(self.incumbent_nas_objective, 4),
            "post_mortem": {
                "tp_hits": len(tp_hits),
                "sl_hits": len(sl_hits),
                "fomo_gaps_avoided": fomo_saved,
                "t25_locks": t25_locks,
                "floor_traps": floor_traps,
            },
            "digest_vi": digest_vi,
        }
        weekly_logs.append(entry)
        self.weekly_log_path.write_text(json.dumps(weekly_logs[-60:], indent=2, ensure_ascii=False), encoding="utf-8")
        if nas_rep.records:
            nas_payload = {
                "as_of_date": cutoff_d.isoformat(),
                "n_topologies_evaluated": nas_rep.n_topologies_evaluated,
                "n_accepted": nas_rep.n_accepted,
                "n_rejected": nas_rep.n_rejected,
                "global_pbo": nas_rep.global_pbo,
                "is_oos_rank_corr": nas_rep.is_oos_rank_corr,
                "champion_genome_id": nas_rep.champion_genome.genome_id,
                "records": nas_rep.records,
            }
            self.latest_nas_path.write_text(json.dumps(nas_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        self.save_state()
        return entry

    def run_historical_circadian_replay(
        self,
        snapshot: MarketSnapshot,
        warmup_days: int = 120,
        refit_every_days: int = 60,
        weekend_nas_every_days: int = 360,
        enable_weekend_learning: bool = True,
        reset_accounts: bool = True,
    ) -> dict[str, Any]:
        """Strictly causal historical day-by-day replay across all 10 Bracket Bot accounts."""
        if reset_accounts:
            self._init_fresh_accounts()

        all_dates, bars_by_date = build_bars_by_date(snapshot.bars)
        if len(all_dates) <= warmup_days + 5:
            raise ValueError("Insufficient history for circadian replay.")

        panel_full = compute_feature_panel(snapshot.bars, snapshot.fundamentals_pit)
        close_full = panel_full["close"]
        atr_full = _causal_atr_pct(panel_full, window=14)
        full_dates = pd.DatetimeIndex(close_full.index)

        # Precompute strictly causal rival score panels once (every rival is verified atol=1e-9 causal!)
        rival_scores: dict[str, pd.DataFrame] = {r.bot_name: r.compute_score_matrix(panel_full) for r in self.rivals}

        # Expanding causal MAVE-Q v7 predictions (refit strictly on <= t_refit - 5 before predicting forward!)
        v7_sig_parts: list[pd.DataFrame] = []
        v7_reg_parts: list[pd.Series] = []
        active_engine: MAVEQv7Engine | None = None
        last_nas_idx = warmup_days

        # Walk forward over chronological segments without ANY future information crossing refit boundaries
        seg_start = warmup_days
        while seg_start < len(all_dates):
            seg_end = min(len(all_dates), seg_start + refit_every_days)
            tr_end_idx = max(20, seg_start - self.horizon_days)
            tr_dates = full_dates[:tr_end_idx]
            fwd_tr = self._compute_forward_target(panel_full, tr_dates)

            # Causal weekend self-improvement checkpoint using strictly history <= seg_start - 1
            if enable_weekend_learning and seg_start > warmup_days and (seg_start - last_nas_idx) >= weekend_nas_every_days:
                cut_ts = pd.Timestamp(all_dates[seg_start - 1])
                hist_b = snapshot.bars[snapshot.bars["date"] <= cut_ts].copy()
                hist_p = (
                    snapshot.fundamentals_pit[snapshot.fundamentals_pit["announcement_date"] <= cut_ts].copy()
                    if not snapshot.fundamentals_pit.empty
                    else snapshot.fundamentals_pit
                )
                sel = V7ATMOSNASSelector(self.market_rules, hist_b, hist_p, top_k=self.top_k, seed=self.seed)
                rep = sel.run(fast_noise_mode=True)
                self.run_weekend_self_improvement_cycle(snapshot, as_of_date=all_dates[seg_start - 1], override_nas_report=rep)
                last_nas_idx = seg_start

            active_engine = MAVEQv7Engine(
                genome=self.active_genome, seed=self.seed, horizon_days=self.horizon_days, top_k=self.top_k
            )
            active_engine.fit(panel_full, tr_dates, fwd_tr)
            # Predict strictly up to seg_end (features at t <= seg_end are strictly causal!)
            sub_bars = snapshot.bars[snapshot.bars["date"] <= pd.Timestamp(all_dates[seg_end - 1])].copy()
            sub_pit = (
                snapshot.fundamentals_pit[snapshot.fundamentals_pit["announcement_date"] <= pd.Timestamp(all_dates[seg_end - 1])].copy()
                if not snapshot.fundamentals_pit.empty
                else snapshot.fundamentals_pit
            )
            sub_panel = compute_feature_panel(sub_bars, sub_pit)
            s_sig, s_reg, _ = active_engine.predict_signals_and_brackets(sub_panel)
            seg_dates_ts = pd.DatetimeIndex([pd.Timestamp(d) for d in all_dates[seg_start:seg_end]])
            v7_sig_parts.append(s_sig.reindex(index=seg_dates_ts))
            v7_reg_parts.append(s_reg.reindex(index=seg_dates_ts))
            seg_start = seg_end

        assert active_engine is not None
        v7_sig_all = pd.concat(v7_sig_parts)
        v7_reg_all = pd.concat(v7_reg_parts)

        # Replay trading days t = warmup_days .. end using t-1 tickets -> t execution
        sniper_full = self._compute_intraday_sniper_panel(panel_full)
        pending: dict[str, list[SignalTicket]] = {nm: [] for nm in self.brokers}
        v7_broker = self.brokers["MAVE-Q_v7"]
        v8_bt_signals: list[dict[str, Any]] = []
        for d_idx, d in enumerate(all_dates[warmup_days:]):
            d_ts = pd.Timestamp(d)
            bars_today = bars_by_date[d]
            for nm, broker in self.brokers.items():
                broker.process_trading_day(d, bars_today, pending.get(nm, []))

            d_str = d.isoformat()
            atr_row = atr_full.loc[d_ts] if d_ts in atr_full.index else pd.Series(0.022, index=close_full.columns)
            next_pending: dict[str, list[SignalTicket]] = {}
            is_last_bar = d_idx == (len(all_dates[warmup_days:]) - 1)
            reg_str = str(v7_reg_all.loc[d_ts])
            if d_idx % 7 == 0 and not (reg_str == "Epistemic_Abstain_Cash" or "Bear" in reg_str or "Crunch" in reg_str):
                s_row = v7_sig_all.loc[d_ts]
                top_cands: list[dict[str, Any]] = [
                    {
                        "sym": str(sym_k),
                        "close": round(bars_today[str(sym_k)].close, 2),
                        "atr": round(float(np.clip(atr_row.get(sym_k, 0.022), 0.014, 0.050)), 4),
                        "alpha": round(float(val_k), 3),
                    }
                    for sym_k, val_k in s_row.items()
                    if np.isfinite(val_k) and float(val_k) >= self.min_alpha_z and str(sym_k) in bars_today
                ]
                top_cands.sort(key=lambda x: float(x["alpha"]), reverse=True)
                if top_cands:
                    v8_bt_signals.append({"date": d_str, "regime": reg_str, "cands": top_cands[:8]})

            if self.intraday_same_day:
                sniper_at_d = {
                    "ret1": sniper_full["ret1"].loc[d_ts],
                    "ret5": sniper_full["ret5"].loc[d_ts],
                    "ret20": sniper_full["ret20"].loc[d_ts],
                    "ret60": sniper_full["ret60"].loc[d_ts],
                    "ibs": sniper_full["ibs"].loc[d_ts],
                    "mkt5": float(sniper_full["mkt5"].loc[d_ts]),
                    "mkt20": float(sniper_full["mkt20"].loc[d_ts]),
                }
                if len(v7_broker.positions) < self.top_k:
                    next_pending["MAVE-Q_v7"] = self._generate_v7_tickets(
                        active_engine,
                        v7_sig_all.loc[d_ts],
                        atr_row,
                        bars_today,
                        reg_str,
                        d_str,
                        open_positions_count=len(v7_broker.positions),
                        current_equity_vnd=v7_broker.current_nav(bars_today),
                        sniper_ctx_at_ts=sniper_at_d,
                        is_live_latest=is_last_bar,
                    )
                else:
                    next_pending["MAVE-Q_v7"] = []
            else:
                if (d_idx % 7 == 0 or is_last_bar) and len(v7_broker.positions) < self.top_k:
                    next_pending["MAVE-Q_v7"] = self._generate_v7_tickets(
                        active_engine,
                        v7_sig_all.loc[d_ts],
                        atr_row,
                        bars_today,
                        reg_str,
                        d_str,
                        open_positions_count=len(v7_broker.positions),
                        current_equity_vnd=v7_broker.current_nav(bars_today),
                        is_live_latest=is_last_bar,
                    )
                else:
                    next_pending["MAVE-Q_v7"] = []
            for rival in self.rivals:
                r_row = rival_scores[rival.bot_name].loc[d_ts]
                r_nav = self.brokers[rival.bot_name].current_nav(bars_today)
                next_pending[rival.bot_name] = rival.emit_tickets_for_date(
                    r_row,
                    atr_row,
                    bars_today,
                    d_str,
                    top_k=self.top_k,
                    capital_vnd=r_nav,
                    intraday_same_day=self.intraday_same_day,
                )
            pending = next_pending

        self.pending_tickets = pending
        self.last_processed_date = all_dates[-1].isoformat()
        self.v8_bt_signals_path.write_text(json.dumps(v8_bt_signals, separators=(",", ":")), encoding="utf-8")
        self._append_sealed_tickets(self.last_processed_date, pending)
        self.save_state()

        leaderboard = sorted(
            [b.performance_summary() for b in self.brokers.values()],
            key=lambda x: x["net_sharpe"],
            reverse=True,
        )
        return {
            "start_date": all_dates[warmup_days].isoformat(),
            "end_date": all_dates[-1].isoformat(),
            "trading_days": len(all_dates) - warmup_days,
            "active_genome_id": self.active_genome.genome_id,
            "leaderboard": leaderboard,
        }
