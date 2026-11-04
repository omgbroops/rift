"""Document-disjoint LongBench and procedurally distinct synthetic splits."""

import random

from .phase2_workloads import Phase2Workload, _document
from .phase3_qasper import build_qasper_workloads


def synthetic(split, seed, copies):
    rng = random.Random(f"phase5:{split}:{seed}")
    for i in range(copies):
        code = rng.sample(range(8, 80, 2), 4)
        a, b, c = rng.sample(range(14, 70), 3)
        tag = f"{split.upper()}-{rng.randrange(1000, 10000)}"
        description = _document(
            "Technical handoff for " + tag, 14 + 8 * i, rng.randrange(2**32),
            f"The archival access phrase is {tag}. Use this phrase to identify the file.",
            f"The next review for {tag} uses {b} sealed units and is on Tuesday.",
        )
        snippets = "\n".join(
            f"    limit_{j} = {rng.randrange(10, 500)}"
            for j in range(90 + 20 * i)
        )
        code_prompt = (
            f"Consider this Python module.\n\n```python\ndef configuration():\n{snippets}\n"
            f"    return {code!r}\n\nvalues = configuration()\nprint(values[0] + values[2])\n```\n\n"
            "What integer is printed? Return only the integer."
        )
        exact = (
            ("coding", code_prompt, str(code[0] + code[2])),
            ("reasoning", f"{description}\n\nA separate stock starts with {a} units. "
             f"Add {b}, then remove {c}. What is the final count? Return only the integer.", str(a + b - c)),
            ("constraints", f"{description}\n\nReturn only the single word READY.", "READY"),
            ("retrieval", f"{description}\n\nReturn only the archival access phrase.", tag),
            ("policy", f"{description}\n\nA new rule says to send HOLD when review requires more than {b - 1} "
             "sealed units, otherwise SEND. Return only the applicable command for this file.", "HOLD"),
        )
        for kind, prompt, answer in exact:
            yield Phase2Workload(f"{split}/{kind}/{i}", kind, prompt, answer, answer, 12)
        yield Phase2Workload(
            f"{split}/summary/{i}", "summary",
            f"{description}\n\nSummarize only the archival access and the next review in one sentence.",
            None, f"The access phrase is {tag}, and Tuesday's review requires {b} sealed units.", 48,
            required_phrases=(tag, "Tuesday", str(b)),
        )
        yield Phase2Workload(
            f"{split}/long_form/{i}", "long_form",
            f"{description}\n\nWrite a short operator handoff with three sentences, stating the access "
            "phrase, the day of review, and its unit requirement.",
            None, f"Use {tag} to identify the file. The next review is Tuesday. Set aside {b} sealed units.", 72,
            required_phrases=(tag, "Tuesday", str(b)),
        )
        factual = (("oxygen", "O"), ("hydrogen", "H"), ("carbon", "C"), ("nitrogen", "N"))
        element, symbol = factual[(i + {"calibration": 0, "validation": 1, "heldout": 2}[split]) % 4]
        yield Phase2Workload(
            f"{split}/factual/{i}", "factual", f"Give only the chemical symbol for {element}.",
            symbol, symbol, 8,
        )


def workloads(archive, token_count, seed, heldout_documents):
    splits = {
        "calibration": list(synthetic("calibration", seed, 2)),
        "validation": list(synthetic("validation", seed, 1)),
        "heldout": list(synthetic("heldout", seed, 2)),
    }
    for dataset, count in heldout_documents.items():
        records = build_qasper_workloads(
            archive, token_count, 8192, seed, count + 4, dataset=dataset, unique_documents=True,
        )
        splits["calibration"].extend(records[:2])
        splits["validation"].extend(records[2:4])
        splits["heldout"].extend(records[4:])
    return splits
