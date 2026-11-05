"""Measure pinned llama-server loopback separately from its native request times."""

import os
from pathlib import Path
from statistics import median

from .phase6_dense import save
from .phase7_llama import completion, server
from .phase8_data import arguments, frozen


def run(args):
    _, cases, tokens = frozen(args)
    targets = [case for case in cases["validation"] if case.kind in ("coding", "summary")]
    os.environ["PATH"] = os.pathsep.join((str(args.binary.parent), str(args.cuda_dir), os.environ["PATH"]))
    rows = []
    extra = ("-t", "8", "-tb", "8", "-b", "2048", "-ub", "512")
    with server(args.binary, args.gguf, "bf16", audit=True, extra_flags=extra) as (base, info):
        for case in targets:
            ids = tokens[case.case_id]["prompt"]
            cap = min(case.max_new_tokens, 64)
            trials = [completion(base, ids, cap, stop=True, streaming=True) for _ in range(4)]
            for row in trials:
                timing = row["final"]["timings"]
                if timing["prompt_n"] != len(ids):
                    raise RuntimeError("server reused or changed prompt tokens")
                row["wall_minus_server_eval_ms"] = row["wall_ms"] - timing["prompt_ms"] - timing["predicted_ms"]
            rows.append({"id": case.case_id, "cold": trials[0], "warm": trials[1:],
                         "median_wall_minus_server_eval_ms": median(t["wall_minus_server_eval_ms"] for t in trials[1:])})
    return {"server": info, "cache_dtype": "bf16", "rows": rows}


if __name__ == "__main__":
    parser = arguments(__doc__)
    for key in ("binary", "gguf", "cuda-dir", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    save(args.output, run(args))
