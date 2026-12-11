"""Local Control Server & Static Smoke Tester for MAVE-Q v7 TradingView Dashboard (`site/`)."""

from __future__ import annotations

import argparse
import functools
import json
import subprocess
import sys
import threading
import time
import urllib.request
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from vn_rsi.v7_production.billing_and_auth import (
    AuthAndBillingStore,
    safe_config_status,
    summary_plans,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
_RUN_LOCK = threading.Lock()
_STORE: AuthAndBillingStore | None = None


def _get_store() -> AuthAndBillingStore:
    global _STORE
    if _STORE is None:
        _STORE = AuthAndBillingStore(REPO_ROOT / "artifacts/v7_state/users_billing.db")
    return _STORE


class V7DashboardHandler(SimpleHTTPRequestHandler):
    """Serves static `site/` (at `/` and `/VN_Trading_Agents/`) + local circadian control endpoints."""

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean == "/VN_Trading_Agents":
            clean = "/"
        elif clean.startswith("/VN_Trading_Agents/"):
            clean = clean[len("/VN_Trading_Agents") :]
        if clean == "/":
            clean = "/index.html"
        rel = clean.lstrip("/")
        return str((SITE_DIR / rel).resolve())

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > 1_048_576:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        return dict(data) if isinstance(data, dict) else {}

    def _bearer_user(self) -> dict[str, Any] | None:
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return None
        return _get_store().verify_token(auth[len("Bearer ") :].strip())

    def do_GET(self) -> None:
        clean = self.path.split("?", 1)[0]
        if clean.startswith("/VN_Trading_Agents/"):
            clean_api = clean[len("/VN_Trading_Agents") :]
        else:
            clean_api = clean
        if clean_api == "/api/status":
            meta_p = SITE_DIR / "data/meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
            self._send_json(
                HTTPStatus.OK,
                {"ok": True, "mode": "LOCAL_CONTROL_SERVER", "meta": meta, "billing": safe_config_status()},
            )
            return
        if clean_api == "/api/billing/plans":
            self._send_json(HTTPStatus.OK, {"ok": True, "plans": summary_plans(), "config": safe_config_status()})
            return
        if clean_api == "/api/auth/me":
            user = self._bearer_user()
            if user is None:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Unauthorized"})
                return
            self._send_json(HTTPStatus.OK, {"ok": True, "user": user, "orders": _get_store().list_user_orders(user["id"])})
            return
        if clean_api == "/api/billing/orders":
            user = self._bearer_user()
            if user is None:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Unauthorized"})
                return
            self._send_json(HTTPStatus.OK, {"ok": True, "orders": _get_store().list_user_orders(user["id"])})
            return
        super().do_GET()

    def do_POST(self) -> None:
        clean = self.path.split("?", 1)[0]
        clean_api = clean[len("/VN_Trading_Agents") :] if clean.startswith("/VN_Trading_Agents/") else clean

        if clean_api == "/api/auth/register":
            try:
                body = self._read_json_body()
                res = _get_store().register_user(
                    str(body.get("email", "")), str(body.get("password", "")), str(body.get("full_name", ""))
                )
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return

        if clean_api == "/api/auth/login":
            try:
                body = self._read_json_body()
                res = _get_store().authenticate_user(str(body.get("email", "")), str(body.get("password", "")))
                self._send_json(HTTPStatus.OK, {"ok": True, **res})
            except PermissionError as exc:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": str(exc)})
            return

        if clean_api == "/api/billing/create-order":
            user = self._bearer_user()
            if user is None:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Login required."})
                return
            try:
                body = self._read_json_body()
                ord_rec = _get_store().create_payment_order(
                    int(user["id"]), str(body.get("plan_id", "pro_signals_monthly")), str(body.get("provider", "vietqr"))
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "order": ord_rec})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return

        if clean_api == "/api/billing/sandbox-confirm":
            user = self._bearer_user()
            if user is None:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Login required."})
                return
            try:
                body = self._read_json_body()
                ord_rec = _get_store().confirm_sandbox_order(str(body.get("order_code", "")), int(user["id"]))
                self._send_json(HTTPStatus.OK, {"ok": True, "order": ord_rec, "user": _get_store().get_user_by_id(user["id"])})
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return

        if clean_api == "/api/billing/webhook":
            try:
                body = self._read_json_body()
                sig = str(self.headers.get("X-Webhook-Signature", body.get("signature", "")))
                prov = str(body.get("provider", "payos"))
                ord_rec = _get_store().verify_and_apply_webhook(body, sig, provider=prov)
                self._send_json(HTTPStatus.OK, {"ok": True, "order": ord_rec})
            except PermissionError as exc:
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
            return

        if clean_api == "/api/run-daily":
            flag = "--force-daily-trade"
        elif clean_api == "/api/run-weekend":
            flag = "--force-weekend-improve"
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown POST path {clean}"})
            return

        if not _RUN_LOCK.acquire(blocking=False):
            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": "Another circadian job is running."})
            return
        try:
            py = sys.executable
            p1 = subprocess.run(
                [py, str(REPO_ROOT / "scripts/run_v7_daily_or_weekend.py"), flag],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            p2 = subprocess.run(
                [py, str(REPO_ROOT / "scripts/export_v7_site_data.py")],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            ok = p1.returncode == 0 and p2.returncode == 0
            self._send_json(
                HTTPStatus.OK if ok else HTTPStatus.INTERNAL_SERVER_ERROR,
                {"ok": ok, "flag": flag, "stdout": p1.stdout[-1500:], "stderr": p1.stderr[-800:]},
            )
        finally:
            _RUN_LOCK.release()


def run_smoke_check() -> None:
    """Verify HTTP 200 on `/` & `/VN_Trading_Agents/` mounts, static JS/CSS/JSON assets, and relative paths."""
    required_files = [
        "index.html",
        "styles.css",
        "js/v7_bracket_backtester.js",
        "js/v7_app.js",
        "data/meta.json",
        "data/market_candles.json",
        "data/accounts_arena.json",
        "data/signals_tickets.json",
        "data/weekly_evolution.json",
        "data/v81_multimarket.json",
        "js/v82_v10_panel.js",
        "data/v82_production.json",
        "data/v10_research.json",
    ]
    missing = [f for f in required_files if not (SITE_DIR / f).exists()]
    if missing:
        raise SystemExit(f"Smoke check FAILED! Missing site files: {missing}")

    html_txt = (SITE_DIR / "index.html").read_text(encoding="utf-8")
    js_txt = (SITE_DIR / "js/v7_app.js").read_text(encoding="utf-8")
    for bad in ('"/site/', "'/site/", '"/data/', "'/data/"):
        if bad in html_txt or bad in js_txt:
            raise SystemExit(f"Smoke check FAILED! Non-relative asset path {bad} breaks github.io/VN_Trading_Agents/")

    handler = functools.partial(V7DashboardHandler, directory=str(SITE_DIR))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        time.sleep(0.1)
        urls = [
            f"http://127.0.0.1:{port}/",
            f"http://127.0.0.1:{port}/VN_Trading_Agents/",
            f"http://127.0.0.1:{port}/VN_Trading_Agents/styles.css",
            f"http://127.0.0.1:{port}/VN_Trading_Agents/js/v7_bracket_backtester.js",
            f"http://127.0.0.1:{port}/VN_Trading_Agents/js/v7_app.js",
            f"http://127.0.0.1:{port}/VN_Trading_Agents/data/meta.json",
            f"http://127.0.0.1:{port}/VN_Trading_Agents/data/signals_tickets.json",
            f"http://127.0.0.1:{port}/VN_Trading_Agents/js/v82_v10_panel.js",
            f"http://127.0.0.1:{port}/VN_Trading_Agents/data/v82_production.json",
            f"http://127.0.0.1:{port}/VN_Trading_Agents/data/v10_research.json",
            f"http://127.0.0.1:{port}/api/status",
        ]
        for u in urls:
            with urllib.request.urlopen(u, timeout=5) as resp:
                if resp.status != 200:
                    raise SystemExit(f"HTTP check FAILED for {u}: status={resp.status}")
        print(json.dumps({"status": "SITE_SMOKE_CHECK_OK", "checked_urls": len(urls)}, indent=2))
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="MAVE-Q v7 Local Dashboard & Smoke Checker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--check", action="store_true", help="Run non-blocking smoke test and exit")
    args = parser.parse_args()

    if args.check:
        run_smoke_check()
        return

    handler = functools.partial(V7DashboardHandler, directory=str(SITE_DIR))
    srv = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"MAVE-Q v7 Dashboard serving at http://{args.host}:{args.port}/ (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
