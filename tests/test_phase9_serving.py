from concurrent.futures import ThreadPoolExecutor
import json
import random
from threading import Barrier, Event, Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request as HTTPRequest, urlopen

import pytest
import torch

from rift.serving.engine import BusyError, RiftEngine


@pytest.fixture(scope="module")
def model():
    if not torch.cuda.is_available():
        pytest.skip("graph serving tests require CUDA")
    pytest.importorskip("triton")
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=128, hidden_size=256, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=1024)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(672)
    return Qwen2ForCausalLM(cfg).eval().to("cuda", torch.bfloat16)


def submit(engine, ids, cap=8, *, fixed=True, stream=False):
    request = engine.create_request(input_ids=ids, max_new_tokens=cap)
    return engine.submit_fixed(request) if fixed else engine.submit(request, stream=stream)


@pytest.mark.parametrize("backend", ["graph", "graph-compensated"])
def test_simultaneous_and_alternating_requests_match_serial_graph(model, backend):
    a, b, long = [12, 20, 15, 9], [12, 20, 15, 8], [12, 20, 15] + [9] * 300
    inputs = [a, b, long]
    with RiftEngine(model, backend=backend, context=512) as serial:
        references = {tuple(ids): submit(serial, ids).future.result(timeout=25).tokens for ids in inputs}
    rng = random.Random(731)
    with RiftEngine(model, backend=backend, context=512, workspaces=2, debug_poison=True) as engine:
        touched = set()
        with ThreadPoolExecutor(2) as pool:
            for pair in ((a, a), (a, b), (long, a), (a, long), *(rng.choices(inputs, k=2) for _ in range(6))):
                gate = Barrier(2)

                def request(ids):
                    gate.wait(timeout=10)
                    return submit(engine, ids).future.result(timeout=25)

                for ids, result in zip(pair, pool.map(request, pair), strict=True):
                    touched.add(result.workspace)
                    assert result.tokens == references[tuple(ids)]
        assert touched == {0, 1}


@pytest.mark.parametrize("midstep", [False, True])
def test_cancel_before_or_during_replay_drains_workspace(model, monkeypatch, midstep):
    started, unblock = Event(), Event()
    short = [3, 6, 8, 10]
    with RiftEngine(model, backend="graph", context=512, pending=1) as engine:
        expected = submit(engine, short).future.result(timeout=25).tokens
        decoder = engine._slots[0][1]
        name = "advance" if midstep else "_continue"
        owner = decoder if midstep else engine
        original = getattr(owner, name)
        calls = []

        def delayed(*args, **kwargs):
            if calls:
                return original(*args, **kwargs)
            calls.append(True)
            result = original(*args, **kwargs) if midstep else None
            started.set()
            assert unblock.wait(20)
            return result if midstep else original(*args, **kwargs)

        monkeypatch.setattr(owner, name, delayed)
        handle = submit(engine, [20]*299, fixed=False, stream=True)
        try:
            assert started.wait(20)
            pending = submit(engine, short)
            with pytest.raises(BusyError):
                submit(engine, short)
            assert engine.cancel(handle.request.id)
        finally:
            unblock.set()
        cancelled = handle.future.result(timeout=25)
        assert cancelled.finish_reason == "cancelled"
        assert list(handle.tokens()) == list(cancelled.tokens)
        assert cancelled.cancellation_cleanup_ms >= 0
        assert pending.future.result(timeout=25).tokens == expected


def test_context_eos_and_recovery_after_request_failure(model, monkeypatch):
    ids = [15, 8, 9, 1]
    with RiftEngine(model, backend="graph", context=512) as engine:
        expected = submit(engine, ids).future.result(timeout=25).tokens
        for cap in (False, 0, -1, 509):
            with pytest.raises(ValueError):
                engine.create_request(input_ids=ids, max_new_tokens=cap)
        assert len(submit(engine, [15]*511, 1).future.result(timeout=25).tokens) == 1
        engine.eos = {expected[0]}
        assert submit(engine, ids, fixed=False).future.result(timeout=25).finish_reason == "eos"
        assert submit(engine, ids, fixed=False).future.result(timeout=25).tokens == expected[:1]
        assert submit(engine, ids).future.result(timeout=25).tokens == expected
        with monkeypatch.context() as scoped:
            def fail(*_):
                raise RuntimeError("injected request failure")
            scoped.setattr(engine, "_continue", fail)
            with pytest.raises(RuntimeError, match="injected"):
                submit(engine, ids).future.result(timeout=25)
        assert engine.health()["ready"]
        assert submit(engine, ids).future.result(timeout=25).tokens == expected


def test_graph_setup_failure_requires_explicit_fallback_and_releases_owner(model, monkeypatch):
    ids = [3, 7, 9, 11]
    with RiftEngine(model, backend="native", context=512) as engine:
        expected = submit(engine, ids).future.result(timeout=25).tokens

    def unsupported(*_args, **_kwargs):
        raise ValueError("injected unsupported graph geometry")

    monkeypatch.setattr("rift.phase8_graph.StaticDecoder", unsupported)
    with pytest.raises(ValueError, match="unsupported graph geometry"):
        RiftEngine(model, backend="graph", context=512)
    with RiftEngine(model, backend="graph", context=512, fallback="native") as engine:
        health = engine.health()
        assert health["backend"] == "native" and health["requested_backend"] == "graph"
        assert "unsupported graph geometry" in health["fallback_reason"]
        assert submit(engine, ids).future.result(timeout=25).tokens == expected


def test_loopback_json_ndjson_cancellation_and_errors(model, monkeypatch):
    from rift.serving.server import LocalServer
    tokenizer = SimpleNamespace(decode=lambda ids, **_: ":".join(map(str, ids)))
    with RiftEngine(model, backend="graph", context=512) as engine:
        with LocalServer(0, engine, tokenizer) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            base = f"http://127.0.0.1:{server.server_port}"
            ids = [14, 17, 22, 19]
            try:
                with urlopen(base + "/health", timeout=10) as response:
                    assert json.load(response)["ready"]
                for stream in (False, True):
                    data = json.dumps({"input_ids": ids, "max_new_tokens": 4, "stream": stream}).encode()
                    with urlopen(HTTPRequest(base + "/generate", data=data), timeout=25) as response:
                        if stream:
                            rows = [json.loads(line) for line in response]
                            assert rows[0]["event"] == "accepted"
                            assert [r["id"] for r in rows if r["event"] == "token"] == rows[-1]["tokens"] == regular
                        else:
                            regular = json.load(response)["tokens"]
                with pytest.raises(HTTPError) as invalid:
                    urlopen(HTTPRequest(base + "/generate", data=b'{"input_ids":[5],"max_new_tokens":-1}'), timeout=10)
                assert invalid.value.code == 400
                started, release = Event(), Event()
                original = engine._continue

                def pause(*args):
                    started.set()
                    assert release.wait(20)
                    return original(*args)

                monkeypatch.setattr(engine, "_continue", pause)
                data = json.dumps({"input_ids": ids, "max_new_tokens": 20, "stream": True,
                                   "request_id": "cancel-me"}).encode()
                with urlopen(HTTPRequest(base + "/generate", data=data), timeout=25) as response:
                    try:
                        assert json.loads(response.readline())["event"] == "accepted"
                        assert started.wait(10)
                        with urlopen(HTTPRequest(base + "/requests/cancel-me", method="DELETE"), timeout=10) as result:
                            assert result.status == 202
                    finally:
                        release.set()
                    finished = [json.loads(line) for line in response][-1]
                    assert finished["finish_reason"] == "cancelled"
            finally:
                server.shutdown()
                worker.join(timeout=10)


@torch.inference_mode()
def test_batched_slot_refill_matches_independent_batched_execution(model):
    from rift.phase8_graph import StaticDecoder
    from rift.phase9_batch_probe import execute
    decoder = StaticDecoder(model, 512, batch=2)
    jobs = [([3, 15, 4, 5], 8), ([3, 15, 4, 6] + [17]*275, 10), ([9, 7, 5, 1], 3)]
    reference = [execute(model, decoder, [job])["rows"][0]["tokens"] for job in jobs]
    actual = execute(model, decoder, jobs, poison=True)
    assert [r["tokens"] for r in actual["rows"]] == reference
    assert [r["slot"] for r in actual["rows"][:2]] == [0, 1]


@torch.inference_mode()
def test_serving_and_long_document_capacities_agree_on_valid_tokens(model):
    from rift.phase7_quant import prefill
    from rift.phase8_graph import StaticDecoder

    ids = torch.tensor([[3, 5, 9, 7]], device=model.device)
    first = prefill(model, ids)
    token = first.logits[:, -1].argmax(-1, keepdim=True)
    outputs = []
    for capacity in (9216, 16384):
        decoder = StaticDecoder(model, capacity)
        decoder.initialize(first.past_key_values, ids.size(1), token)
        outputs.append([decoder.advance()[0].clone() for _ in range(12)])
        del decoder
    assert all(torch.equal(a, b) for a, b in zip(*outputs, strict=True))
