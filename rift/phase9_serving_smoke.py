"""Exercise full-checkpoint text requests, streaming, cancellation, and reuse."""

import argparse
from http import HTTPStatus
import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from transformers import AutoTokenizer

from .phase5_analysis import load_model
from .phase6_dense import save
from .reuse_experiment import REVISION
from .serving.engine import RiftEngine
from .serving.server import LocalServer


def run(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=REVISION, local_files_only=True)
    model = load_model(args.model)
    report = {"scope": "Functional HTTP checks, outside performance measurements", "backends": {}}
    for backend in ("native", "graph"):
        options = {} if backend == "native" else {"backend": "graph", "debug_poison": True}
        with RiftEngine(model, context=9216, **options) as engine:
            with LocalServer(0, engine, tokenizer) as server:
                thread = Thread(target=server.serve_forever)
                thread.start()
                base = f"http://127.0.0.1:{server.server_port}"

                def post(payload):
                    request = Request(base + "/generate", data=json.dumps(payload).encode(),
                                      headers={"Content-Type": "application/json"})
                    return urlopen(request, timeout=60)

                try:
                    with urlopen(base + "/health", timeout=10) as response:
                        health = json.load(response)
                    assert health["ready"] and health["backend"] == backend
                    prompt = {"prompt": "Give only the capital city of France.", "max_new_tokens": 16}
                    with post(prompt) as response:
                        regular = json.load(response)
                    with post({**prompt, "stream": True}) as response:
                        events = [json.loads(line) for line in response]
                    streamed = events[-1]
                    assert events[0]["event"] == "accepted" and streamed["event"] == "done"
                    assert regular["finish_reason"] == streamed["finish_reason"] == "eos"
                    assert regular["tokens"] == streamed["tokens"] == [e["id"] for e in events if e["event"] == "token"]
                    assert regular["text"].strip().casefold().startswith("paris")
                    try:
                        with post({**prompt, "max_new_tokens": 0}):
                            raise AssertionError("invalid output budget was accepted")
                    except HTTPError as error:
                        assert error.code == HTTPStatus.BAD_REQUEST
                        invalid_status = error.code
                        error.close()
                    with post({"prompt": "Explain in detail how a CPU executes instructions.",
                               "max_new_tokens": 128, "stream": True, "request_id": "cancel-text"}) as response:
                        tokens = []
                        for line in response:
                            event = json.loads(line)
                            if event["event"] == "token":
                                tokens.append(event["id"])
                                if len(tokens) == 1:
                                    with urlopen(Request(base + "/requests/cancel-text", method="DELETE"), timeout=10) as accepted:
                                        assert accepted.status == HTTPStatus.ACCEPTED
                            elif event["event"] == "done":
                                cancelled = event
                        assert cancelled["finish_reason"] == "cancelled" and cancelled["tokens"] == tokens
                    with post(prompt) as response:
                        reused = json.load(response)
                    assert reused["tokens"] == regular["tokens"]
                    report["backends"][backend] = {"health": health, "regular": regular, "stream": streamed,
                        "invalid_status": invalid_status, "cancelled": cancelled, "reused": reused,
                        "poison_inactive_cache": backend == "graph"}
                finally:
                    server.shutdown()
                    thread.join()
    report["native_graph_tokens_equal"] = report["backends"]["native"]["regular"]["tokens"] == report["backends"]["graph"]["regular"]["tokens"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
