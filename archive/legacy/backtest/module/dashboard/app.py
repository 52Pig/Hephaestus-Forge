from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from backtest_dashboard.data import DashboardCatalog


ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path(__file__).resolve().parent / "static"
DEFAULT_OUTPUT_ROOT = ROOT / "outputs"


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, output_root: Path):
        super().__init__(address, handler)
        self.output_root = output_root.resolve()
        self.catalog = DashboardCatalog(self.output_root)
        self.catalog_lock = threading.RLock()

    def refresh_catalog(self) -> None:
        refreshed = DashboardCatalog(self.output_root)
        with self.catalog_lock:
            self.catalog = refreshed


class Handler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format: str, *args) -> None:
        logging.info("%s - %s", self.address_string(), format % args)

    def _send_bytes(self, status: int, content: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, status: int, value) -> None:
        content = json.dumps(value, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, content, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/health":
            with self.server.catalog_lock:
                count = len(self.server.catalog.records)
            self._json(200, {"status": "ok", "strategies": count})
            return
        if path == "/api/overview":
            with self.server.catalog_lock:
                result = self.server.catalog.overview()
            self._json(200, result)
            return
        if path == "/api/strategies":
            query = parse_qs(parsed.query)
            try:
                page = int(query.get("page", ["1"])[0])
                page_size = int(query.get("page_size", ["50"])[0])
            except ValueError:
                self._json(400, {"error": "页码必须是整数"})
                return
            with self.server.catalog_lock:
                result = self.server.catalog.list(
                    search=query.get("q", [""])[0],
                    family=query.get("family", ["all"])[0],
                    sort=query.get("sort", ["sharpe"])[0],
                    direction=query.get("direction", ["desc"])[0],
                    page=page, page_size=page_size)
            self._json(200, result)
            return
        if path.startswith("/api/strategy/"):
            strategy_id = path.rsplit("/", 1)[-1]
            with self.server.catalog_lock:
                try:
                    result = self.server.catalog.detail(strategy_id)
                except RuntimeError as error:
                    self._json(422, {"error": str(error)})
                    return
            if result is None:
                self._json(404, {"error": "找不到该策略，可能结果目录已更新，请刷新看板。"})
            else:
                self._json(200, result)
            return
        file_name = "index.html" if path in {"/", "/index.html"} else path.lstrip("/")
        if file_name == "favicon.ico":
            file_name = "favicon.svg"
        allowed = {"index.html", "styles.css", "app.js", "favicon.svg"}
        if file_name not in allowed:
            self._json(404, {"error": "页面不存在"})
            return
        file_path = STATIC_ROOT / file_name
        try:
            content = file_path.read_bytes()
        except OSError:
            self._json(404, {"error": "看板静态资源未找到"})
            return
        mime = mimetypes.guess_type(file_name)[0] or "application/octet-stream"
        charset = "; charset=utf-8" if mime.startswith(("text/", "application/javascript")) else ""
        self._send_bytes(200, content, mime + charset)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/refresh":
            self._json(404, {"error": "接口不存在"})
            return
        self.server.refresh_catalog()
        self._json(200, {"status": "ok", "strategies": len(self.server.catalog.records),
                         "excluded": self.server.catalog.excluded})


def main() -> None:
    parser = argparse.ArgumentParser(description="启动本地回测策略看板")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args()
    if not args.output_root.is_dir():
        parser.error(f"回测结果目录不存在：{args.output_root}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = DashboardServer((args.host, args.port), Handler, args.output_root)
    print(f"回测看板已就绪：http://{args.host}:{args.port}")
    print(f"已识别 {len(server.catalog.records)} 个可查看策略；结果目录：{server.output_root}")
    try:
        server.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("正在关闭回测看板…")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
