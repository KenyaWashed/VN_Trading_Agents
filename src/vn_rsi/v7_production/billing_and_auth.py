"""Self-Hosted User Auth, VietQR/PayOS/Stripe Billing Webhooks & Pluggable Broker Adapter.

All merchant secrets & live broker flags are read strictly from environment variables (`.env`),
defaulting safely to Virtual Paper-Trading (`LIVE_BROKER_ENABLED=false`) and Sandbox Payments
(`PAYMENT_SANDBOX_MODE=true`) when live credentials are not provided. Zero external account
creation or real-money routing occurs automatically.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import urllib.parse
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

BILLING_PLANS: dict[str, dict[str, Any]] = {
    "free_paper": {
        "plan_id": "free_paper",
        "name_vi": "Gói Nghiên Cứu & Tài Khoản Ảo 1 Tỷ",
        "name_en": "Research & 1B VND Paper-Trading Free",
        "amount_vnd": 0,
        "duration_days": 3650,
        "features": ["TradingView Charts", "In-Browser T+2.5 Backtester", "10-Bot Arena View"],
    },
    "pro_signals_monthly": {
        "plan_id": "pro_signals_monthly",
        "name_vi": "Gói Pro Tín Hiệu Khung & API (Tháng)",
        "name_en": "Pro Bracket Signals & Circadian Feed (Monthly)",
        "amount_vnd": 499_000,
        "duration_days": 30,
        "features": ["ChoBot Bracket Tickets API", "SHA-256 Signal Webhook Feed", "Weekly NAS Digest"],
    },
    "quant_lab_annual": {
        "plan_id": "quant_lab_annual",
        "name_vi": "Gói Quant Lab Toàn Phần (Năm)",
        "name_en": "Full Quant Lab & Custom NAS Suite (Annual)",
        "amount_vnd": 4_990_000,
        "duration_days": 365,
        "features": ["Full CPCV PBO Diagnostics", "TradingView Webhook Router", "Priority Quant Export"],
    },
}


@dataclass(frozen=True)
class PaymentConfig:
    """Merchant payment configuration resolved strictly from environment variables."""

    vietqr_bank_bin: str
    vietqr_account_no: str
    vietqr_account_name: str
    payos_checksum_key: str
    stripe_webhook_secret: str
    sandbox_mode: bool

    @classmethod
    def from_env(cls) -> PaymentConfig:
        sb_raw = os.environ.get("PAYMENT_SANDBOX_MODE", "true").strip().lower()
        return cls(
            vietqr_bank_bin=os.environ.get("VIETQR_BANK_BIN", "970436").strip() or "970436",
            vietqr_account_no=os.environ.get("VIETQR_ACCOUNT_NO", "0000000000").strip() or "0000000000",
            vietqr_account_name=os.environ.get("VIETQR_ACCOUNT_NAME", "MAVEQ V7 RESEARCH SANDBOX").strip() or "MAVEQ V7 RESEARCH SANDBOX",
            payos_checksum_key=os.environ.get("PAYOS_CHECKSUM_KEY", "").strip(),
            stripe_webhook_secret=os.environ.get("STRIPE_WEBHOOK_SECRET", "").strip(),
            sandbox_mode=sb_raw in ("1", "true", "yes", "on"),
        )


def compute_hmac_sha256_hex(secret: str, payload: dict[str, Any] | str) -> str:
    """Canonical sorted-key HMAC-SHA256 signature helper compatible with PayOS/webhook checks."""
    msg = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False) if isinstance(payload, dict) else str(payload)
    return hmac.new(secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()


class AuthAndBillingStore:
    """Thread-safe SQLite store for user registration, PBKDF2 login, HMAC sessions, & VietQR/webhook billing."""

    def __init__(self, db_path: str | Path = "artifacts/v7_state/users_billing.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._secret = self._load_or_create_app_secret()
        self._init_schema()

    def _load_or_create_app_secret(self) -> bytes:
        env_sec = os.environ.get("APP_SECRET_KEY", "").strip()
        if env_sec:
            return env_sec.encode("utf-8")
        sec_file = self.db_path.parent / ".app_session_secret"
        if sec_file.exists():
            txt = sec_file.read_text(encoding="utf-8").strip()
            if len(txt) >= 32:
                return txt.encode("utf-8")
        gen = secrets.token_hex(32)
        sec_file.write_text(gen, encoding="utf-8")
        return gen.encode("utf-8")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'member',
                    tier TEXT NOT NULL DEFAULT 'free_paper',
                    tier_expires_utc TEXT,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS payment_orders (
                    order_code TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    plan_id TEXT NOT NULL,
                    amount_vnd INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    status TEXT NOT NULL,
                    qr_url TEXT NOT NULL,
                    checkout_url TEXT NOT NULL,
                    tx_ref TEXT,
                    created_at_utc TEXT NOT NULL,
                    paid_at_utc TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id)
                )
                """
            )
            conn.commit()

    @staticmethod
    def _hash_password(password: str, salt_hex: str) -> str:
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 120_000)
        return dk.hex()

    def register_user(self, email: str, password: str, full_name: str = "") -> dict[str, Any]:
        norm_email = email.strip().lower()
        if "@" not in norm_email or "." not in norm_email.split("@")[-1]:
            raise ValueError("Invalid email address.")
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")
        name = full_name.strip() or norm_email.split("@")[0]
        salt_hex = secrets.token_hex(16)
        pw_hash = self._hash_password(password, salt_hex)
        now_s = datetime.now(UTC).isoformat()

        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT id FROM users WHERE email = ?", (norm_email,)).fetchone()
            if existing is not None:
                raise ValueError("Email already registered.")
            cur = conn.execute(
                "INSERT INTO users (email, full_name, password_hash, salt, role, tier, created_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (norm_email, name, pw_hash, salt_hex, "member", "free_paper", now_s),
            )
            conn.commit()
            uid = int(cur.lastrowid or 0)

        token = self._issue_token(uid, norm_email)
        user = self.get_user_by_id(uid)
        return {"user": user, "token": token}

    def authenticate_user(self, email: str, password: str) -> dict[str, Any]:
        norm_email = email.strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (norm_email,)).fetchone()
        if row is None:
            raise PermissionError("Invalid email or password.")
        expected = str(row["password_hash"])
        actual = self._hash_password(password, str(row["salt"]))
        if not hmac.compare_digest(expected, actual):
            raise PermissionError("Invalid email or password.")
        uid = int(row["id"])
        return {"user": self._public_user(row), "token": self._issue_token(uid, norm_email)}

    def _issue_token(self, user_id: int, email: str, ttl_hours: int = 72) -> str:
        exp = int((datetime.now(UTC) + timedelta(hours=ttl_hours)).timestamp())
        payload = {"uid": user_id, "email": email, "exp": exp}
        b64 = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")).decode("ascii")
        sig = hmac.new(self._secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def verify_token(self, token: str) -> dict[str, Any] | None:
        if "." not in token:
            return None
        b64, sig = token.split(".", 1)
        expected = hmac.new(self._secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        try:
            payload = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
        except Exception:
            return None
        if int(payload.get("exp", 0)) < int(datetime.now(UTC).timestamp()):
            return None
        return self.get_user_by_id(int(payload["uid"]))

    @staticmethod
    def _public_user(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "email": str(row["email"]),
            "full_name": str(row["full_name"]),
            "role": str(row["role"]),
            "tier": str(row["tier"]),
            "tier_expires_utc": row["tier_expires_utc"],
            "created_at_utc": str(row["created_at_utc"]),
        }

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
        return self._public_user(row) if row is not None else None

    def create_payment_order(
        self,
        user_id: int,
        plan_id: str,
        provider: str = "vietqr",
        cfg: PaymentConfig | None = None,
    ) -> dict[str, Any]:
        plan = BILLING_PLANS.get(plan_id)
        if plan is None:
            raise ValueError(f"Unknown billing plan: {plan_id}")
        user = self.get_user_by_id(user_id)
        if user is None:
            raise ValueError("User not found.")

        p_cfg = cfg or PaymentConfig.from_env()
        prov = provider.strip().lower()
        if prov not in ("vietqr", "payos", "stripe"):
            raise ValueError(f"Unsupported payment provider: {provider}")

        amount_vnd = int(plan["amount_vnd"])
        order_code = f"MQV7{int(datetime.now(UTC).strftime('%y%m%d%H%M%S'))}{secrets.token_hex(2).upper()}"
        add_info = urllib.parse.quote(order_code)
        acc_name = urllib.parse.quote(p_cfg.vietqr_account_name)
        qr_url = (
            f"https://img.vietqr.io/image/{p_cfg.vietqr_bank_bin}-{p_cfg.vietqr_account_no}-compact2.png"
            f"?amount={amount_vnd}&addInfo={add_info}&accountName={acc_name}"
        )
        checkout_url = qr_url if prov in ("vietqr", "payos") else f"/billing/stripe-checkout-placeholder?order={order_code}"
        now_s = datetime.now(UTC).isoformat()

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO payment_orders
                (order_code, user_id, plan_id, amount_vnd, provider, status, qr_url, checkout_url, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (order_code, user_id, plan_id, amount_vnd, prov, "PENDING", qr_url, checkout_url, now_s),
            )
            conn.commit()
        return self.get_order(order_code) or {}

    def get_order(self, order_code: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM payment_orders WHERE order_code = ?", (order_code,)).fetchone()
        return dict(row) if row is not None else None

    def list_user_orders(self, user_id: int) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM payment_orders WHERE user_id = ? ORDER BY created_at_utc DESC LIMIT 25",
                (int(user_id),),
            ).fetchall()
        return [dict(r) for r in rows]

    def _mark_order_paid(self, order_code: str, tx_ref: str) -> dict[str, Any]:
        paid_s = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM payment_orders WHERE order_code = ?", (order_code,)).fetchone()
            if row is None:
                raise ValueError(f"Order {order_code} not found.")
            if str(row["status"]) == "PAID":
                return dict(row)
            plan = BILLING_PLANS[str(row["plan_id"])]
            exp_s = (datetime.now(UTC) + timedelta(days=int(plan["duration_days"]))).isoformat()
            conn.execute(
                "UPDATE payment_orders SET status = 'PAID', tx_ref = ?, paid_at_utc = ? WHERE order_code = ?",
                (tx_ref, paid_s, order_code),
            )
            conn.execute(
                "UPDATE users SET tier = ?, tier_expires_utc = ? WHERE id = ?",
                (str(row["plan_id"]), exp_s, int(row["user_id"])),
            )
            conn.commit()
            updated = conn.execute("SELECT * FROM payment_orders WHERE order_code = ?", (order_code,)).fetchone()
        return dict(updated) if updated is not None else {}

    def verify_and_apply_webhook(
        self,
        payload: dict[str, Any],
        signature: str,
        provider: str = "payos",
        cfg: PaymentConfig | None = None,
    ) -> dict[str, Any]:
        """Verify merchant HMAC-SHA256 webhook signature strictly before unlocking user subscription tier."""
        p_cfg = cfg or PaymentConfig.from_env()
        secret = p_cfg.stripe_webhook_secret if provider.lower() == "stripe" else p_cfg.payos_checksum_key
        if not secret:
            raise PermissionError(f"Webhook secret env var is not configured for provider '{provider}'.")

        expected_sig = compute_hmac_sha256_hex(secret, payload)
        if not hmac.compare_digest(signature.strip().lower(), expected_sig.lower()):
            raise PermissionError("Invalid payment webhook HMAC signature.")

        order_code = str(payload.get("order_code", "")).strip()
        amount = int(payload.get("amount_vnd", -1))
        status_str = str(payload.get("status", "")).upper()
        order = self.get_order(order_code)
        if order is None:
            raise ValueError(f"Unknown order_code: {order_code}")
        if amount != int(order["amount_vnd"]):
            raise ValueError(f"Amount mismatch for {order_code}: expected {order['amount_vnd']}, got {amount}")
        if status_str not in ("PAID", "SUCCEEDED", "COMPLETED"):
            return order
        tx_ref = str(payload.get("tx_ref", f"{provider.upper()}_{order_code}"))
        return self._mark_order_paid(order_code, tx_ref)

    def confirm_sandbox_order(self, order_code: str, user_id: int, cfg: PaymentConfig | None = None) -> dict[str, Any]:
        """Local/Dev sandbox payment confirmation — strictly blocked when PAYMENT_SANDBOX_MODE is false."""
        p_cfg = cfg or PaymentConfig.from_env()
        if not p_cfg.sandbox_mode:
            raise PermissionError("Sandbox confirmation disabled when PAYMENT_SANDBOX_MODE=false.")
        order = self.get_order(order_code)
        if order is None or int(order["user_id"]) != int(user_id):
            raise ValueError("Order not found for user.")
        return self._mark_order_paid(order_code, f"SANDBOX_OK_{order_code}")


class BrokerExecutionAdapter(ABC):
    """Pluggable execution interface separating signal generation from account routing."""

    adapter_name: str = "base"

    @abstractmethod
    def submit_bracket_ticket(self, ticket_dict: dict[str, Any]) -> dict[str, Any]:
        """Route or record a standardized Choice/ChoBot Bracket Ticket."""


class VirtualPaperBrokerAdapter(BrokerExecutionAdapter):
    """Default active adapter: 100% Virtual VND Paper-Trading Shadow Execution."""

    adapter_name = "VirtualPaperBrokerAdapter"

    def submit_bracket_ticket(self, ticket_dict: dict[str, Any]) -> dict[str, Any]:
        return {
            "accepted": True,
            "adapter": self.adapter_name,
            "mode": "VIRTUAL_PAPER_TRADING_VND",
            "symbol": ticket_dict.get("symbol"),
            "action": ticket_dict.get("action"),
        }


class ExternalBrokerAdapterBlueprint(BrokerExecutionAdapter):
    """Safety-gated blueprint for future licensed VN/Global brokerage APIs.

    Raises PermissionError unless BOTH `LIVE_BROKER_ENABLED=true` AND explicit API credentials
    are provided by the repository owner in `.env`.
    """

    adapter_name = "ExternalBrokerAdapterBlueprint"

    def submit_bracket_ticket(self, ticket_dict: dict[str, Any]) -> dict[str, Any]:
        enabled = os.environ.get("LIVE_BROKER_ENABLED", "false").strip().lower() in ("1", "true", "yes")
        api_key = os.environ.get("BROKER_API_KEY", "").strip()
        if not enabled or not api_key:
            raise PermissionError(
                "Live brokerage execution is LOCKED (LIVE_BROKER_ENABLED=false or BROKER_API_KEY missing). "
                "Using VirtualPaperBrokerAdapter only."
            )
        # Blueprint payload prepared for owner's external REST integration without hardcoding any broker secrets
        return asdict_safe_preview(ticket_dict)


def asdict_safe_preview(ticket_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        "accepted": True,
        "adapter": "ExternalBrokerAdapterBlueprint",
        "mode": "OWNER_AUTHORIZED_EXTERNAL_WEBHOOK",
        "symbol": ticket_dict.get("symbol"),
        "entry_zone": [ticket_dict.get("entry_low"), ticket_dict.get("entry_high")],
        "tp1": ticket_dict.get("tp1_price"),
        "tp2": ticket_dict.get("tp2_price"),
        "sl": ticket_dict.get("stop_loss_price"),
    }


def summary_plans() -> list[dict[str, Any]]:
    return [dict(v) for v in BILLING_PLANS.values()]


def safe_config_status() -> dict[str, Any]:
    cfg = PaymentConfig.from_env()
    return {
        "sandbox_mode": cfg.sandbox_mode,
        "vietqr_configured": cfg.vietqr_account_no != "0000000000",
        "payos_webhook_configured": bool(cfg.payos_checksum_key),
        "stripe_webhook_configured": bool(cfg.stripe_webhook_secret),
        "live_broker_enabled": os.environ.get("LIVE_BROKER_ENABLED", "false").strip().lower() == "true",
        "cfg_mask": asdict(
            PaymentConfig(
                vietqr_bank_bin=cfg.vietqr_bank_bin,
                vietqr_account_no="***" + cfg.vietqr_account_no[-4:],
                vietqr_account_name=cfg.vietqr_account_name,
                payos_checksum_key="CONFIGURED" if cfg.payos_checksum_key else "UNSET",
                stripe_webhook_secret="CONFIGURED" if cfg.stripe_webhook_secret else "UNSET",
                sandbox_mode=cfg.sandbox_mode,
            )
        ),
    }
