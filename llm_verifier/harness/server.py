"""Zero-build local UI: stdlib HTTP server, one HTML file."""

from __future__ import annotations

import json
import os
import posixpath
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from llm_verifier.harness.config import config_from_dict, echo_demo_config
from llm_verifier.harness.engine import RunManager
from llm_verifier.harness.store import SessionStore

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def _json_bytes(obj, code=200):
    body = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    return code, "application/json; charset=utf-8", body


def make_handler(manager: RunManager):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            # Keep stdout clean; UI polls frequently.
            if args and str(args[0]).startswith("GET /api/"):
                return
            super().log_message(fmt, *args)

        def _send(self, code, content_type, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > 2_000_000:
                return None, _json_bytes({"error": "payload too large"}, 413)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                return json.loads(raw.decode("utf-8") or "{}"), None
            except json.JSONDecodeError as e:
                return None, _json_bytes({"error": f"invalid json: {e}"}, 400)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = posixpath.normpath(parsed.path)
            qs = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                return self._send_file(
                    os.path.join(STATIC_DIR, "index.html"),
                    "text/html; charset=utf-8")
            if path.startswith("/api/"):
                code, ctype, body = self._api_get(path, qs)
                return self._send(code, ctype, body)
            if path.startswith("/static/"):
                name = path[len("/static/"):]
                if ".." in name or name.startswith("/"):
                    return self._send(*_json_bytes({"error": "bad path"}, 400))
                return self._send_file(
                    os.path.join(STATIC_DIR, name),
                    "text/html; charset=utf-8" if name.endswith(".html")
                    else "text/plain; charset=utf-8")
            self._send(*_json_bytes({"error": "not found"}, 404))

        def do_POST(self):
            parsed = urlparse(self.path)
            path = posixpath.normpath(parsed.path)
            data, err = self._read_json()
            if err:
                return self._send(*err)
            code, ctype, body = self._api_post(path, data or {})
            self._send(code, ctype, body)

        def _send_file(self, fs_path, content_type):
            if not os.path.isfile(fs_path):
                return self._send(*_json_bytes({"error": "not found"}, 404))
            with open(fs_path, "rb") as f:
                body = f.read()
            self._send(200, content_type, body)

        def _session(self, sid):
            try:
                store = manager.store(sid)
            except ValueError:
                return None, _json_bytes({"error": "bad session id"}, 400)
            if not os.path.isdir(store.dir):
                return None, _json_bytes({"error": "unknown session"}, 404)
            return store, None

        def _api_get(self, path, qs):
            if path == "/api/health":
                return _json_bytes({"ok": True, "root": manager.root})
            if path == "/api/sessions":
                return _json_bytes({"sessions": SessionStore.list_sessions(manager.root)})
            parts = path.strip("/").split("/")
            # /api/sessions/<id>
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "sessions":
                store, err = self._session(parts[2])
                if err:
                    return err
                return _json_bytes(store.snapshot())
            # /api/sessions/<id>/events
            if (len(parts) == 4 and parts[0] == "api" and parts[1] == "sessions"
                    and parts[3] == "events"):
                store, err = self._session(parts[2])
                if err:
                    return err
                after = int((qs.get("after") or ["0"])[0] or 0)
                return _json_bytes(store.events(after=after))
            # /api/sessions/<id>/candidates/<i>/trace|log|stderr
            if (len(parts) == 6 and parts[0] == "api" and parts[1] == "sessions"
                    and parts[3] == "candidates"):
                store, err = self._session(parts[2])
                if err:
                    return err
                try:
                    idx = int(parts[4])
                except ValueError:
                    return _json_bytes({"error": "bad index"}, 400)
                name = parts[5]
                cand = store.candidate_dir(idx, create=False)
                filename = {"trace": "trace.txt", "log": "stdout.log",
                            "stderr": "stderr.log"}.get(name)
                if not filename:
                    return _json_bytes({"error": "unknown artifact"}, 404)
                path = os.path.join(cand, filename)
                if name == "log" and not os.path.isfile(path):
                    path = os.path.join(cand, "stderr.log")
                if not os.path.isfile(path):
                    return 200, "text/plain; charset=utf-8", b""
                with open(path, "rb") as f:
                    return 200, "text/plain; charset=utf-8", f.read()
            return _json_bytes({"error": "not found"}, 404)

        def _api_post(self, path, data):
            if path == "/api/run":
                try:
                    cfg = config_from_dict(data)
                except (ValueError, TypeError) as e:
                    return _json_bytes({"error": str(e)}, 400)
                store = manager.start(cfg)
                return _json_bytes({"id": store.id, "ok": True}, 202)
            if path == "/api/demo":
                n = int(data.get("n") or 3)
                skip = data.get("skip", True)
                cfg = echo_demo_config(n=n, skip_verify=bool(skip))
                store = manager.start(cfg)
                return _json_bytes({"id": store.id, "ok": True}, 202)
            parts = path.strip("/").split("/")
            if (len(parts) == 4 and parts[0] == "api" and parts[1] == "sessions"
                    and parts[3] == "stop"):
                try:
                    ok = manager.stop(parts[2])
                except ValueError:
                    return _json_bytes({"error": "bad session id"}, 400)
                return _json_bytes({"ok": ok})
            return _json_bytes({"error": "not found"}, 404)

    return Handler


def serve(root: str, host: str = "127.0.0.1", port: int = 8765,
          open_browser: bool = False) -> ThreadingHTTPServer:
    manager = RunManager(root)
    httpd = ThreadingHTTPServer((host, port), make_handler(manager))
    url = f"http://{host}:{port}/"
    print(f"Harness UI: {url}")
    print(f"Sessions:   {os.path.abspath(root)}")
    if open_browser:
        import webbrowser
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    return httpd
