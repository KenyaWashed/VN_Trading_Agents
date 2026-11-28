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
        top_k: int = 5,
        seed: int = 2026,
        horizon_days: int = 20,
        min_alpha_z: float = 0.55,
    ) -> None:
        self.market_rules = market_rules
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.initial_capital_vnd = float(initial_capital_vnd)
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.horizon_days = max(5, int(horizon_days))
        self.min_alpha_z = float(min_alpha_z)
        self.calendar = VNMarketCalendar()
        self.rivals: list[BaseBracketBot] = build_9_rival_bots()

        self.accounts_state_path = self.state_dir / "accounts_state.json"
        self.weekly_log_path = self.state_dir / "weekly_self_improvement_log.json"
        self.trap_memory_path = self.state_dir / "episodic_trap_memory.json"
        self.latest_nas_path = self.state_dir / "latest_nas_report.json"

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

    def _generate_v7_tickets(
        self,
        engine: MAVEQv7Engine,
        sig_row: pd.Series,
        atr_row: pd.Series,
        bars_today: dict[str, DayBar],
        regime_label: str,
        as_of_date: str,
        open_positions_count: int = 0,
    ) -> list[SignalTicket]:
        # v7.1 Regime-Adaptive Cash Preservation & Throttling (strictly causal)
        if regime_label == "Epistemic_Abstain_Cash" or "Bear" in regime_label or "Crunch" in regime_label:
            return []
        slots_left = max(0, self.top_k - int(open_positions_count))
        if slots_left <= 0:
            return []
        valid = [
            (str(sym), float(val))
            for sym, val in sig_row.items()
            if np.isfinite(val)
            and float(val) >= self.min_alpha_z
            and str(sym) in bars_today
            and not bars_today[str(sym)].is_halted
        ]
        valid.sort(key=lambda x: x[1], reverse=True)
        chosen = valid[:slots_left]
        tickets: list[SignalTicket] = []
        for sym, sc in chosen:
            bar = bars_today[sym]
            atr = float(np.clip(atr_row.get(sym, 0.024), 0.014, 0.055))
            br = engine.quantile_head.build_bracket(
                symbol=sym,
                close_px=bar.close,
                atr_pct=atr,
                alpha_z=sc,
                floor_px=bar.floor_price,
                ceiling_px=bar.ceiling_price,
            )
            # Volatility-normalized conviction sizing (inversely scaled by ATR, bounded [0.70, 1.25]x)
            inv_vol_mult = float(np.clip(0.025 / atr, 0.70, 1.25))
            target_vnd = (self.initial_capital_vnd / float(self.top_k)) * inv_vol_mult
            shares = (int(target_vnd // max(1000.0, br.entry_high)) // 100) * 100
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
                    veteran_rationale_vi=(
                        f"[MAVE-Q v7.1 | {regime_label}] Alpha={sc:+.2f}, Phân vị Conformal 20d ATR={atr*100:.1f}%, "
                        f"Entry [{br.entry_low:,.0f}-{br.entry_high:,.0f}], Trần Trên TP1={br.tp1_price:,.0f}/TP2={br.tp2_price:,.0f}, "
                        f"Trần Dưới SL={br.stop_loss_price:,.0f} (R:R={br.risk_reward_ratio:.2f})."
                    ),
                    bot_name="MAVE-Q_v7",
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
        fwd = (close.shift(-self.horizon_days) / close - 1.0).reindex(index=train_dates)

        engine = MAVEQv7Engine(genome=self.active_genome, seed=self.seed, horizon_days=self.horizon_days, top_k=self.top_k)
        engine.fit(panel, train_dates, fwd)
        v7_sig, v7_reg, atr_df = engine.predict_signals_and_brackets(panel)

        bars_today = bars_by_date[target_d]
        if self.last_processed_date != target_d.isoformat():
            for nm, broker in self.brokers.items():
                broker.process_trading_day(target_d, bars_today, self.pending_tickets.get(nm, []))

        d_str = target_d.isoformat()
        sig_ts = dates_idx[-1]
        new_tickets: dict[str, list[SignalTicket]] = {}
        new_tickets["MAVE-Q_v7"] = self._generate_v7_tickets(
            engine,
            v7_sig.loc[sig_ts],
            atr_df.loc[sig_ts],
            bars_today,
            str(v7_reg.loc[sig_ts]),
            d_str,
            open_positions_count=len(self.brokers["MAVE-Q_v7"].positions),
        )
        for rival in self.rivals:
            r_sc = rival.compute_score_matrix(panel).loc[sig_ts]
            new_tickets[rival.bot_name] = rival.emit_tickets_for_date(
                r_sc, atr_df.loc[sig_ts], bars_today, d_str, top_k=self.top_k, capital_vnd=self.initial_capital_vnd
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
            fwd_tr = (close_full.shift(-self.horizon_days) / close_full - 1.0).reindex(index=tr_dates)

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
        pending: dict[str, list[SignalTicket]] = {nm: [] for nm in self.brokers}
        v7_broker = self.brokers["MAVE-Q_v7"]
        for d_idx, d in enumerate(all_dates[warmup_days:]):
            d_ts = pd.Timestamp(d)
            bars_today = bars_by_date[d]
            for nm, broker in self.brokers.items():
                broker.process_trading_day(d, bars_today, pending.get(nm, []))

            d_str = d.isoformat()
            atr_row = atr_full.loc[d_ts] if d_ts in atr_full.index else pd.Series(0.024, index=close_full.columns)
            next_pending: dict[str, list[SignalTicket]] = {}
            # Low-churn 7-session entry cadence for MAVE-Q v7 (exits & T+2.5 run every day!)
            if d_idx % 7 == 0 and len(v7_broker.positions) < self.top_k:
                next_pending["MAVE-Q_v7"] = self._generate_v7_tickets(
                    active_engine,
                    v7_sig_all.loc[d_ts],
                    atr_row,
                    bars_today,
                    str(v7_reg_all.loc[d_ts]),
                    d_str,
                    open_positions_count=len(v7_broker.positions),
                )
            else:
                next_pending["MAVE-Q_v7"] = []
            for rival in self.rivals:
                r_row = rival_scores[rival.bot_name].loc[d_ts]
                next_pending[rival.bot_name] = rival.emit_tickets_for_date(
                    r_row, atr_row, bars_today, d_str, top_k=self.top_k, capital_vnd=self.initial_capital_vnd
                )
            pending = next_pending

        self.pending_tickets = pending
        self.last_processed_date = all_dates[-1].isoformat()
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
