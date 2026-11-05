"""Evaluate explicit Phase VIII arms against cached original-model references."""

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

from .llama_native import NativeWorker
from .phase8_data import SPLITS, arguments, frozen
from .phase8_quality import gguf_quality
from .phase8_quantize import hash_file


def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def save_gzip(path, value):
    data = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(gzip.compress(data, mtime=0))
    temporary.replace(path)


def run(args):
    tokenizer, cases, tokens = frozen(args)
    args.directory.mkdir(parents=True, exist_ok=True)
    args.llama_references.mkdir(parents=True, exist_ok=True)
    reservation = json.loads(args.reservation.read_text(encoding="utf-8")) if args.reservation else None
    if "heldout" in args.splits and not reservation:
        raise ValueError("held-out evaluation requires a frozen candidate reservation")
    for arm in args.arms:
        gguf = args.bf16 if arm == "llama-bf16" else args.models / f"{arm}.gguf"
        fingerprint = hash_file(gguf)
        if "heldout" in args.splits and fingerprint != reservation["decisions"][arm]["model_sha256"]:
            raise ValueError(f"held-out candidate differs from the frozen reservation: {arm}")
        pending = []
        for split in args.splits:
            path = args.directory / f"{arm}-{split}.json.gz"
            if path.exists():
                stored = read_gzip(path)
                if stored["model_sha256"] != fingerprint or stored["split"] != split:
                    raise ValueError(f"stale evaluation output: {path}")
            else:
                pending.append((split, path))
        if not pending:
            continue
        with NativeWorker(args.binary_dir, gguf, cuda_dir=args.cuda_dir) as engine:
            for split, path in pending:
                config = SimpleNamespace(**{**vars(args), "gguf": gguf, "split": split,
                    "teacher": args.teachers / f"teacher-{split}.json", "store_llama_reference": arm == "llama-bf16"})
                output = gguf_quality(config, tokenizer, cases[split], tokens, engine=engine)
                save_gzip(path, output)
                print(arm, split, len(output["strict"]["over_budget"]), output["practical_pass"], flush=True)


if __name__ == "__main__":
    parser = arguments(__doc__)
    for key in ("binary-dir", "bf16", "cuda-dir", "models", "teachers", "references", "llama-references", "directory"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--splits", nargs="+", required=True, choices=SPLITS)
    parser.add_argument("--reservation", type=Path)
    run(parser.parse_args())
