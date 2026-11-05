"""Produce and verify same-source GGUF quantization controls with pinned tooling."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from time import perf_counter

from .phase6_dense import save


SOURCE_SHA = "3d16c70dbda04383c48a09c5fb8ee0b4862676ef401d501c7339e7012736ff49"
FORMATS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory(path):
    from gguf import GGUFReader

    reader = GGUFReader(path)
    rows = {t.name: {"type": t.tensor_type.name, "elements": t.n_elements, "bytes": t.n_bytes}
            for t in reader.tensors}
    elements = sum(r["elements"] for r in rows.values())
    tensor_bytes = sum(r["bytes"] for r in rows.values())
    return {"sha256": hash_file(path), "file_bytes": path.stat().st_size, "tensor_bytes": tensor_bytes,
            "elements": elements, "bits_per_weight": 8 * tensor_bytes / elements,
            "formats": dict(Counter(r["type"] for r in rows.values())), "tensors": rows}


def quantize(binary, source, output, fmt, *, imatrix=None, overrides=None, threads=8, extra_flags=()):
    flags = list(extra_flags)
    if imatrix is not None:
        flags += ["--imatrix", str(imatrix)]
    if overrides is not None:
        flags += ["--tensor-type-file", str(overrides)]
    if output.exists():
        raise FileExistsError(output)
    command = [str(binary), *flags, str(source), str(output), fmt, str(threads)]
    start = perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    elapsed = perf_counter() - start
    if result.returncode:
        raise RuntimeError((result.stdout + result.stderr)[-5000:])
    return {"flags": flags, "format": fmt, "threads": threads, "quantization_seconds": elapsed,
            **inventory(output)}


def run(args):
    source = inventory(args.source)
    if source["sha256"] != SOURCE_SHA:
        raise ValueError("expected the original pinned BF16 GGUF")
    report = {"source": source, "release": "b12119 / 6f1e65437", "models": {},
              "imatrix_sha256": hash_file(args.imatrix) if args.imatrix else None}
    args.directory.mkdir(parents=True, exist_ok=True)
    for fmt in args.formats:
        name = fmt.lower() + ("-imatrix" if args.imatrix else "")
        output = args.directory / f"{name}.gguf"
        report["models"][name] = quantize(args.binary, args.source, output, fmt, imatrix=args.imatrix,
                                         threads=args.threads)
        print(name, report["models"][name]["bits_per_weight"], flush=True)
        save(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--imatrix", type=Path)
    parser.add_argument("--formats", nargs="+", default=FORMATS, choices=FORMATS)
    parser.add_argument("--threads", type=int, default=8)
    run(parser.parse_args())
