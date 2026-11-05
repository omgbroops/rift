"""Loopback JSON and NDJSON serving for the bounded Rift engine."""

import argparse
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter
import tomllib
from urllib.parse import unquote

from transformers import AutoTokenizer

from ..llama_native import CONTEXT
from ..phase5_analysis import load_model
from ..reuse_experiment import REVISION, _tokenize
from .engine import BACKENDS, BusyError, RiftEngine


class LocalServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, port, engine, tokenizer, *, connections=32, startup=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.startup = startup or {}
        self._connections = BoundedSemaphore(connections)
        super().__init__(("127.0.0.1", port), Handler)

    def process_request(self, request, address):
        request.settimeout(10)
        if not self._connections.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self._connections.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self._connections.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, error):
        self._json(status, {"error": str(error)})

    def do_GET(self):
        if self.path != "/health":
            self._error(HTTPStatus.NOT_FOUND, "unknown route")
            return
        status = self.server.engine.health()
        self._json(HTTPStatus.OK if status["ready"] else HTTPStatus.SERVICE_UNAVAILABLE,
                   {**status, **self.server.startup})

    def do_DELETE(self):
        prefix = "/requests/"
        if not self.path.startswith(prefix) or not self.server.engine.cancel(unquote(self.path[len(prefix):])):
            self._error(HTTPStatus.NOT_FOUND, "request is not active")
            return
        self._json(HTTPStatus.ACCEPTED, {"cancellation_requested": True})

    def _request(self):
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 1024 * 1024:
            raise ValueError("provide a JSON body up to 1 MiB")
        payload = json.loads(self.rfile.read(size))
        keys = {"prompt", "input_ids", "max_new_tokens", "temperature", "stream", "request_id"}
        if not isinstance(payload, dict) or payload.keys() - keys or ("prompt" in payload) == ("input_ids" in payload):
            raise ValueError("provide exactly one of prompt or input_ids")
        stream = payload.get("stream", False)
        if type(stream) is not bool:
            raise ValueError("stream must be a boolean")
        ids = payload.get("input_ids")
        if "prompt" in payload:
            prompt = payload["prompt"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("prompt must be nonempty text")
            ids = _tokenize(self.server.tokenizer, prompt, "cpu")[0].tolist()
        request = self.server.engine.create_request(input_ids=ids, max_new_tokens=payload.get("max_new_tokens", 128),
            temperature=payload.get("temperature", 0), request_id=payload.get("request_id"))
        return request, stream

    def _response(self, handle):
        result = handle.future.result()
        return {**asdict(result), "text": self.server.tokenizer.decode(result.tokens, skip_special_tokens=True)}

    def _line(self, value):
        self.wfile.write((json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n").encode())
        self.wfile.flush()

    def do_POST(self):
        if self.path != "/generate":
            self._error(HTTPStatus.NOT_FOUND, "unknown route")
            return
        handle = None
        try:
            request, stream = self._request()
            handle = self.server.engine.submit(request, stream=stream)
        except BusyError as exc:
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, exc)
            return
        except (ValueError, RecursionError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, exc)
            return
        except (RuntimeError, OSError) as exc:
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, exc)
            return
        try:
            if not stream:
                try:
                    result = self._response(handle)
                except Exception as exc:
                    self._error(HTTPStatus.INTERNAL_SERVER_ERROR, exc)
                    return
                self._json(HTTPStatus.OK, result)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            self._line({"event": "accepted", "request_id": request.id})
            for token in handle.tokens():
                self._line({"event": "token", "id": token})
            try:
                result = self._response(handle)
            except Exception as exc:
                self._line({"event": "error", "error": str(exc)})
                return
            self._line({"event": "done", **result})
        except OSError:
            handle.cancel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=BACKENDS, default="native")
    parser.add_argument("--fallback", choices=("native",))
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--workspaces", type=int, default=1)
    parser.add_argument("--pending", type=int, default=16)
    parser.add_argument("--port", type=int, default=8091)
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path)
    location, _ = config_parser.parse_known_args()
    if location.config:
        with location.config.open("rb") as stream:
            config = tomllib.load(stream).get("serving", {})
        allowed = {"backend", "fallback", "context", "workspaces", "pending", "port"}
        if config.keys() - allowed:
            parser.error("unknown [serving] settings")
        parser.set_defaults(**config)
    args = parser.parse_args()
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=REVISION, local_files_only=True)
    model = load_model(args.model)
    load_ms = (perf_counter() - started) * 1000
    with RiftEngine(model, backend=args.backend, context=args.context, workspaces=args.workspaces,
                    pending=args.pending, fallback=args.fallback) as engine:
        with LocalServer(args.port, engine, tokenizer, connections=args.pending + args.workspaces + 4,
                         startup={"load_ms": load_ms, "workspace_setup": engine.setup}) as server:
            print(f"Rift listening on http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                engine.close(cancel=True)


if __name__ == "__main__":
    main()
