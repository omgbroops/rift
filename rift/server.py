"""A single-tenant, loopback-only endpoint for persistent inference experiments."""

from __future__ import annotations

from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
import json

from .runtime import Engine


def serve(engine: Engine, port: int, owner: str | None) -> None:
    if engine.plan.reuse == "exact" and not owner:
        raise ValueError("exact prefix reuse requires a fixed --owner namespace")
    if engine.plan.runtime == "ollama" and owner is not None:
        raise ValueError("Ollama does not support owner namespaces")

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: HTTPStatus, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/plan":
                self.respond(HTTPStatus.OK, asdict(engine.plan))
            else:
                self.respond(HTTPStatus.NOT_FOUND, {"error": "unknown route"})

        def do_POST(self) -> None:
            if self.path != "/generate":
                self.respond(HTTPStatus.NOT_FOUND, {"error": "unknown route"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4 * 1024 * 1024:
                    raise ValueError("provide a JSON body up to 4 MiB")
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict) or request.keys() - {"prompt", "max_tokens"}:
                    raise ValueError("expected a JSON object with prompt and optional max_tokens")
                result = engine.generate(request.get("prompt"), request.get("max_tokens", 128), owner)
            except ValueError as error:
                self.respond(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            except RuntimeError as error:
                self.respond(HTTPStatus.BAD_GATEWAY, {"error": str(error)})
            else:
                self.respond(HTTPStatus.OK, asdict(result))

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Rift listening on http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
