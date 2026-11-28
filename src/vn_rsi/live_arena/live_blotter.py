"""Stateful T+2.5 Live Blotter (`PENDING_T0 -> T1 -> T2 -> AVAILABLE_T25`) & SHA-256 Signal Ledger."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vn_rsi.data.market_rules import MarketRulesConfig
from vn_rsi.v7_production.market_calendar import VNMarketCalendar
from vn_rsi.v7_production.paper_broker import SignalTicket, VirtualPaperBroker


class StatefulT25Blotter(VirtualPaperBroker):
    """Stateful VSDC T+2.5 Paper-Trading Blotter tracking pending/available lots & SHA-256 seals."""

    def __init__(
        self,
        bot_name: str,
        market_rules: MarketRulesConfig,
        calendar: VNMarketCalendar | None = None,
        initial_capital_vnd: float = 1_000_000_000.0,
        max_positions: int = 5,
    ) -> None:
        super().__init__(
            bot_name=bot_name,
            market_rules=market_rules,
            calendar=calendar,
            initial_capital_vnd=initial_capital_vnd,
            max_positions=max_positions,
        )

    def blotter_snapshot(self) -> dict[str, Any]:
        return self.to_dict()


def append_live_forward_ledger(
    ledger_path: Path,
    signal_date: str,
    regime: str,
    tickets: list[SignalTicket],
) -> dict[str, Any]:
    """Append one tamper-evident SHA-256 chained signal record to `logs/live_forward_signals.jsonl`."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    prev_hash = "GENESIS_V6_LIVE_ARENA"
    if ledger_path.exists():
        lines = [ln.strip() for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            prev_hash = str(json.loads(lines[-1]).get("record_sha256", prev_hash))

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "signal_date": signal_date,
        "regime": regime,
        "prev_sha256": prev_hash,
        "tickets": [t.to_dict() for t in tickets],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    payload["record_sha256"] = digest
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, sort_keys=True, ensure_ascii=False) + "\n")
    return payload


def verify_live_forward_ledger(ledger_path: Path) -> tuple[bool, int]:
    """Verify hash chain & per-record SHA-256 integrity of `live_forward_signals.jsonl`."""
    if not ledger_path.exists():
        return False, 0
    lines = [ln.strip() for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_prev = "GENESIS_V6_LIVE_ARENA"
    for ln in lines:
        rec = json.loads(ln)
        stored = str(rec.pop("record_sha256", ""))
        if str(rec.get("prev_sha256", "")) != expected_prev:
            return False, len(lines)
        recomputed = hashlib.sha256(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if stored != recomputed:
            return False, len(lines)
        expected_prev = stored
    return len(lines) > 0, len(lines)
