"""Lightweight local HTTP decision server with dynamic request batching.

Allows multiple parallel environment rollout workers (e.g. Crafter episodes)
to share a single GPU model instance via ``POST /decide``.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from PIL import Image

from .modeling_jev import load_decision_model

MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000


@dataclass
class _PendingCall:
    request: dict[str, Any]
    event: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None
    error: str | None = None
    status_code: int = 200


class BatchingDecisionEngine:
    """Coalesce concurrent single-step HTTP requests into batched GPU forward passes."""

    def __init__(self, model, *, max_batch_size: int = 8, batch_window_ms: float = 8.0) -> None:
        self.model = model
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_window_s = max(0.0, float(batch_window_ms) / 1000.0)
        self._queue: queue.Queue[_PendingCall | None] = queue.Queue()
        self._closed = False
        self.completed_requests = 0
        self.completed_batches = 0
        self.failed_requests = 0
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._loop, name="jev-batcher", daemon=True)
        self._worker.start()

    def submit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req = {"state": payload["state"]}
        if "question" in payload:
            req["question"] = payload["question"]
        else:
            req["options"] = payload["options"]
            if "instructions" in payload:
                req["instructions"] = payload["instructions"]
            if "option_keys" in payload:
                req["option_keys"] = payload["option_keys"]

        images: list[Image.Image] = []
        try:
            pixels = 0
            for b64 in payload.get("images_base64") or []:
                raw = base64.b64decode(b64, validate=True)
                with Image.open(io.BytesIO(raw)) as im:
                    pixels += im.width * im.height
                    if pixels > MAX_IMAGE_PIXELS:
                        return 413, {"error": "image_too_large"}
                    images.append(im.convert("RGB"))
            req["images"] = images
            item = _PendingCall(request=req)
            with self._lock:
                if self._closed or self._queue.qsize() >= 4 * self.max_batch_size:
                    return 503, {"error": "unavailable"}
                self._queue.put_nowait(item)
            item.event.wait()
            if item.error is not None:
                return item.status_code, {"error": item.error}
            if item.result is None:
                return 500, {"error": "decision_failed"}
            return 200, item.result
        finally:
            for image in images:
                image.close()

    def _loop(self) -> None:
        while True:
            first = self._queue.get()
            if first is None:
                break
            batch = [first]
            deadline = time.monotonic() + self.batch_window_s
            while len(batch) < self.max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    nxt = self._queue.get(timeout=remaining)
                except queue.Empty:
                    break
                if nxt is None:
                    self._queue.put(None)
                    break
                batch.append(nxt)
            self._execute_batch(batch)

    def _execute_batch(self, batch: list[_PendingCall]) -> None:
        try:
            outputs = self.model.decide_batch(
                [item.request for item in batch],
                batch_size=len(batch),
            )
            if len(outputs) != len(batch):
                raise RuntimeError("Unexpected decision count.")
            with self._lock:
                self.completed_batches += 1
                self.completed_requests += len(batch)
            for item, out in zip(batch, outputs):
                item.result = out
                item.event.set()
        except Exception as exc:
            if len(batch) > 1:
                for item in batch:
                    self._execute_batch([item])
                return
            msg = f"{type(exc).__name__}: {exc}"
            code = 422 if "exceeds max_length" in msg else 500
            with self._lock:
                self.failed_requests += 1
            batch[0].error = "input_too_long" if code == 422 else "decision_failed"
            batch[0].status_code = code
            batch[0].event.set()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._queue.put(None)
        self._worker.join(timeout=5.0)


def serve(
    model_name_or_path: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8786,
    max_batch_size: int = 8,
    batch_window_ms: float = 8.0,
    dtype: str = "auto",
    use_fla_kernels: bool = True,
) -> None:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("This unauthenticated service only supports loopback.")
    model = load_decision_model(
        model_name_or_path,
        dtype=dtype,
        use_fla_kernels=use_fla_kernels,
    )
    engine = BatchingDecisionEngine(model, max_batch_size=max_batch_size, batch_window_ms=batch_window_ms)

    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path not in ("/health", "/"):
                self._send_json(404, {"error": "not_found"})
                return
            self._send_json(
                200,
                {
                    "ready": True,
                    "max_length": model.max_length,
                    "temperature": model.temperature,
                    "completed_requests": engine.completed_requests,
                    "completed_batches": engine.completed_batches,
                    "failed_requests": engine.failed_requests,
                },
            )

        def do_POST(self) -> None:
            if self.path != "/decide":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY_BYTES:
                    self._send_json(413 if length > MAX_BODY_BYTES else 400, {"error": "invalid_length"})
                    return
                payload = json.loads(self.rfile.read(length))
                code, out = engine.submit(payload)
                self._send_json(code, out)
            except Exception:
                self._send_json(400, {"error": "invalid_request"})

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(
        json.dumps(
            {
                "event": "jev_decision_server_ready",
                "endpoint": f"http://{host}:{port}/decide",
                "max_length": model.max_length,
                "max_batch_size": max_batch_size,
            }
        ),
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a JevAgent decision checkpoint over HTTP (/decide).")
    parser.add_argument("--model", required=True, help="Local path or Hugging Face repo ID")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8786)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--batch-window-ms", type=float, default=8.0)
    parser.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    parser.add_argument("--no-fla", action="store_true", help="Disable optional flash-linear-attention kernels")
    args = parser.parse_args()
    serve(
        args.model,
        host=args.host,
        port=args.port,
        max_batch_size=args.max_batch_size,
        batch_window_ms=args.batch_window_ms,
        dtype=args.dtype,
        use_fla_kernels=not args.no_fla,
    )


if __name__ == "__main__":
    main()
