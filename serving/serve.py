from __future__ import annotations

import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from inference import input_fn, model_fn, output_fn, predict_fn

MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/model")
PORT = int(os.environ.get("AIP_HTTP_PORT") or os.environ.get("PORT") or "8080")
PREDICT_ROUTES = {"/invoke", "/invocations", "/predict", "/score", "/"}
HEALTH_ROUTES = {"/ping", "/health", "/healthz"}
for var in ("AIP_PREDICT_ROUTE", "PREDICT_ROUTE"):
    if os.environ.get(var):
        PREDICT_ROUTES.add(os.environ[var])
for var in ("AIP_HEALTH_ROUTE", "HEALTH_ROUTE"):
    if os.environ.get(var):
        HEALTH_ROUTES.add(os.environ[var])

_t0 = time.perf_counter()
MODEL = model_fn(MODEL_DIR)
INIT_MS = (time.perf_counter() - _t0) * 1000.0


def normalise(payload: dict) -> tuple[list, bool]:
    if "sessions" in payload:
        return payload["sessions"], False
    if "instances" in payload:
        items = payload["instances"]
        return [i["session"] if isinstance(i, dict) else i for i in items], True
    if "body" in payload:
        body = payload["body"]
        return normalise(json.loads(body) if isinstance(body, str) else body)
    raise ValueError("expected 'sessions', 'instances' or 'body'")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *_args):
        return

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in HEALTH_ROUTES or path == "/":
            self._send(200, b'{"status":"ok"}')
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path not in PREDICT_ROUTES:
            self._send(404, b'{"error":"not found"}')
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        t0 = time.perf_counter()
        try:
            sessions, vertex = normalise(json.loads(raw.decode("utf-8")))
            pred = predict_fn(input_fn(json.dumps({"sessions": sessions})), MODEL)
            pred["wall_ms"] = (time.perf_counter() - t0) * 1000.0
            if vertex:
                pred = {"predictions": [{"top_k": t, "elapsed_ms": pred["elapsed_ms"],
                                         "wall_ms": pred["wall_ms"]} for t in pred["top_k"]]}
            self._send(200, output_fn(pred).encode("utf-8"))
        except Exception as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024


def main() -> None:
    srv = Server(("0.0.0.0", PORT), Handler)
    print(f"serving on :{PORT} routes={sorted(PREDICT_ROUTES)} model_load_ms={INIT_MS:.1f}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
