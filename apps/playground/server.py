"""Serve the local SpeechIO example on loopback only."""

import argparse
import json
import socket
import webbrowser
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Any

from speechio import SpeechIOError

from .library import FormError
from .service import MAX_REQUEST, ROUTES, Playground, message

ASSETS = Path(__file__).resolve().parent / "static"
FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/audio.js": ("audio.js", "text/javascript"),
    "/shared.js": ("shared.js", "text/javascript"),
    "/examples.js": ("examples.js", "text/javascript"),
    "/library.js": ("library.js", "text/javascript"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = False
    # HTTPServer enables SO_REUSEADDR, which allows competing listeners on Windows.
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, app: Playground, port: int):
        self.app = app
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"

    def service_actions(self) -> None:
        self.app.expire()

    def server_close(self) -> None:
        super().server_close()
        self.app.close()


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    @property
    def local(self) -> Server:
        if not isinstance(self.server, Server):
            raise TypeError("Expected a Playground server")
        return self.server

    def log_message(self, format: str, *args: Any) -> None:
        # Never put uploads, query strings or model errors in logs.
        pass

    def _reply(self, status: int, body: bytes, mime: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; media-src blob:; frame-ancestors 'none'; "
            "base-uri 'none'; object-src 'none'; form-action 'none'",
        )
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data: dict[str, Any]) -> None:
        self._reply(status, json.dumps(data, allow_nan=False).encode(), "application/json")

    def do_GET(self) -> None:
        if self.headers.get("Host") != self.local.host:
            self.send_error(403)
        elif self.path == "/config":
            self._json(200, self.local.app.configuration())
        elif self.path in FILES:
            name, mime = FILES[self.path]
            self._reply(200, (ASSETS / name).read_bytes(), mime)
        else:
            self.send_error(404)

    def _reject(self, status: int) -> None:
        # A close with unread upload data can reset the connection on Windows
        # before the browser receives the rejection. Never parse rejected data.
        self.send_error(status)
        with suppress(OSError):
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(0.1)
            self.rfile.read(64 * 1024)

    def do_POST(self) -> None:
        if self.headers.get_all("Host") != [self.local.host] or self.headers.get_all("Origin") != [
            "http://" + self.local.host
        ]:
            self._reject(403)
            return
        if self.path not in {"/" + route for route in ROUTES}:
            self._reject(404)
            return
        if self.headers.get_content_type() != "application/json":
            self._reject(415)
            return
        length = self.headers.get("Content-Length", "")
        if (
            "Transfer-Encoding" in self.headers
            or len(self.headers.get_all("Content-Length", [])) != 1
            or not length.isascii()
            or not length.isdigit()
            or len(length) > 8
            or not 0 < int(length) <= MAX_REQUEST
        ):
            self._reject(413)
            return
        try:
            body = self.rfile.read(int(length))
            if len(body) != int(length):
                raise ValueError
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, RecursionError, OSError):
            self._json(400, {"error": "请求不完整。请重新提交。"})
            return
        try:
            response = self.local.app.run(self.path[1:], data)
        except FormError as exc:
            self._json(422, {"error": str(exc)})
        except SpeechIOError as exc:
            status, reason = message(exc)
            self._json(status, {"error": reason})
        except Exception:
            self._json(500, {"error": "本机处理异常。请检查环境后重试。"})
        else:
            self._json(200, response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path(".runtime/models"))
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[2] / ".data" / "playground",
        help="Private directory for saved voices (default: .data/playground in the repository)",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--open-browser", action=argparse.BooleanOptionalAction, help="Open the local page on start"
    )
    args = parser.parse_args()
    try:
        server = Server(Playground(args.models, args.device, args.data), args.port)
    except (OSError, OverflowError) as exc:
        parser.error(f"Cannot listen on 127.0.0.1:{args.port}: {exc}. Try another --port.")
    with server:
        url = f"http://{server.host}/"
        print(f"SpeechIO Playground: {url}  (Ctrl+C to stop)", flush=True)
        if args.open_browser and not webbrowser.open(url):
            print("Open the address above in your browser.", flush=True)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
