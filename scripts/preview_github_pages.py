"""Task 07 (v6): Local Preview Server for GitHub Pages `site/` (`/VN_Trading_Agents/` subpath + `--check`)."""

from __future__ import annotations

import argparse
import functools
import json
import threading
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
SUBPATH_PREFIX = "/VN_Trading_Agents"


class _GitHubPagesHandler(SimpleHTTPRequestHandler):
    """Serve static `site/` identically under both `/` and `/VN_Trading_Agents/`."""

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean == SUBPATH_PREFIX:
            clean = "/"
        elif clean.startswith(SUBPATH_PREFIX + "/"):
            clean = clean[len(SUBPATH_PREFIX) :]
        return super().translate_path(clean)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def _run_smoke_check(port: int) -> None:
    handler = functools.partial(_GitHubPagesHandler, directory=str(SITE_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        urls = [
            f"http://127.0.0.1:{server.server_address[1]}{SUBPATH_PREFIX}/index.html",
            f"http://127.0.0.1:{server.server_address[1]}{SUBPATH_PREFIX}/styles.css",
            f"http://127.0.0.1:{server.server_address[1]}{SUBPATH_PREFIX}/js/v7_app.js",
            f"http://127.0.0.1:{server.server_address[1]}{SUBPATH_PREFIX}/js/v7_bracket_backtester.js",
            f"http://127.0.0.1:{server.server_address[1]}{SUBPATH_PREFIX}/data/meta.json",
            f"http://127.0.0.1:{server.server_address[1]}{SUBPATH_PREFIX}/data/accounts_arena.json",
            f"http://127.0.0.1:{server.server_address[1]}{SUBPATH_PREFIX}/data/signals_tickets.json",
            f"http://127.0.0.1:{server.server_address[1]}{SUBPATH_PREFIX}/data/weekly_evolution.json",
            f"http://127.0.0.1:{server.server_address[1]}{SUBPATH_PREFIX}/data/market_candles.json",
        ]
        results: list[dict[str, object]] = []
        for u in urls:
            with urllib.request.urlopen(u, timeout=5) as resp:  # noqa: S310
                body = resp.read()
                results.append({"url": u, "status": resp.status, "bytes": len(body)})
                if resp.status != 200 or len(body) == 0:
                    raise SystemExit(f"Preview check failed for {u}: status={resp.status}, bytes={len(body)}")
        print(json.dumps({"status": "GITHUB_PAGES_PREVIEW_OK", "checked": len(results), "results": results}, indent=2))
    finally:
        server.shutdown()
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview GitHub Pages `site/` locally under /VN_Trading_Agents/")
    parser.add_argument("--port", type=int, default=8096)
    parser.add_argument("--check", action="store_true", help="Run HTTP 200 smoke test across static & JSON assets")
    args = parser.parse_args()

    if args.check:
        _run_smoke_check(0)
        return

    handler = functools.partial(_GitHubPagesHandler, directory=str(SITE_DIR))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"Serving {SITE_DIR} at http://127.0.0.1:{args.port}{SUBPATH_PREFIX}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
