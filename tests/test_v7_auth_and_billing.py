"""Unit tests for self-hosted User Auth, VietQR/PayOS HMAC Billing, & Pluggable Broker Safety Gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from vn_rsi.v7_production.billing_and_auth import (
    AuthAndBillingStore,
    ExternalBrokerAdapterBlueprint,
    PaymentConfig,
    VirtualPaperBrokerAdapter,
    compute_hmac_sha256_hex,
)


def test_user_registration_login_and_vietqr_hmac_webhook_billing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = AuthAndBillingStore(db_path=tmp_path / "test_billing.db")

    # 1. Register user + verify PBKDF2 hash & duplicate block
    reg = store.register_user("researcher@example.com", "StrongPass!2026", full_name="Quant Reviewer")
    uid = int(reg["user"]["id"])
    assert reg["user"]["tier"] == "free_paper"
    assert store.verify_token(reg["token"])["email"] == "researcher@example.com"  # type: ignore[index]

    with pytest.raises(ValueError, match="already registered"):
        store.register_user("researcher@example.com", "AnotherPass!99")

    # 2. Authenticate valid vs invalid password
    auth_ok = store.authenticate_user("researcher@example.com", "StrongPass!2026")
    assert auth_ok["user"]["id"] == uid
    with pytest.raises(PermissionError):
        store.authenticate_user("researcher@example.com", "WrongPass!")

    # 3. Create VietQR/PayOS order & verify HMAC webhook strictly rejects forged signatures
    cfg = PaymentConfig(
        vietqr_bank_bin="970436",
        vietqr_account_no="1234567890",
        vietqr_account_name="MAVEQ DEMO",
        payos_checksum_key="test_payos_secret_key_2026",
        stripe_webhook_secret="",
        sandbox_mode=False,
    )
    order = store.create_payment_order(uid, "pro_signals_monthly", provider="vietqr", cfg=cfg)
    assert order["status"] == "PENDING"
    assert order["amount_vnd"] == 499_000
    assert "img.vietqr.io/image/970436-1234567890" in order["qr_url"]

    # When sandbox_mode=False, sandbox confirmation MUST fail
    with pytest.raises(PermissionError):
        store.confirm_sandbox_order(order["order_code"], uid, cfg=cfg)

    webhook_payload = {"order_code": order["order_code"], "amount_vnd": 499_000, "status": "PAID", "tx_ref": "FT261129"}
    with pytest.raises(PermissionError, match="Invalid payment webhook HMAC"):
        store.verify_and_apply_webhook(webhook_payload, signature="bad_forged_sig", provider="payos", cfg=cfg)

    valid_sig = compute_hmac_sha256_hex("test_payos_secret_key_2026", webhook_payload)
    paid = store.verify_and_apply_webhook(webhook_payload, signature=valid_sig, provider="payos", cfg=cfg)
    assert paid["status"] == "PAID"
    user_after = store.get_user_by_id(uid)
    assert user_after is not None and user_after["tier"] == "pro_signals_monthly"

    # 4. Sandbox mode works cleanly for local testing
    sb_cfg = PaymentConfig(
        vietqr_bank_bin="970436",
        vietqr_account_no="0000000000",
        vietqr_account_name="SANDBOX",
        payos_checksum_key="",
        stripe_webhook_secret="",
        sandbox_mode=True,
    )
    ord2 = store.create_payment_order(uid, "quant_lab_annual", provider="vietqr", cfg=sb_cfg)
    paid2 = store.confirm_sandbox_order(ord2["order_code"], uid, cfg=sb_cfg)
    assert paid2["status"] == "PAID"
    assert store.get_user_by_id(uid)["tier"] == "quant_lab_annual"  # type: ignore[index]

    # 5. External broker MUST refuse live routing unless LIVE_BROKER_ENABLED=true & key set
    monkeypatch.delenv("LIVE_BROKER_ENABLED", raising=False)
    monkeypatch.delenv("BROKER_API_KEY", raising=False)
    paper_res = VirtualPaperBrokerAdapter().submit_bracket_ticket({"symbol": "FPT", "action": "BUY_BRACKET"})
    assert paper_res["mode"] == "VIRTUAL_PAPER_TRADING_VND"
    with pytest.raises(PermissionError, match="LOCKED"):
        ExternalBrokerAdapterBlueprint().submit_bracket_ticket({"symbol": "FPT", "action": "BUY_BRACKET"})
