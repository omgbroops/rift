"""A deterministic length-bounded Qasper slice from the LongBench archive."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import re
import string
from zipfile import ZipFile

from .phase2_workloads import Phase2Workload


ARCHIVE_REVISION = "f72191f71cd6fcd0da8a54f0915078efda579449"
MEMBER = "data/qasper.jsonl"


def _normalize(answer):
    plain = answer.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", plain).split()


@dataclass(frozen=True)
class QasperWorkload(Phase2Workload):
    references: tuple[str, ...] = ()

    def score(self, output):
        prediction = _normalize(output)
        references = [_normalize(answer) for answer in self.references]
        overlaps = [sum((Counter(prediction) & Counter(answer)).values()) for answer in references]
        f1 = max(2 * shared / max(1, len(prediction) + len(answer))
                 for shared, answer in zip(overlaps, references, strict=True))
        return {"exact_match": prediction in references, "answer_f1": f1}


def build_qasper_workloads(path, token_count, maximum_tokens, seed, count=6, *, dataset="qasper",
                           unique_documents=False, excluded_documents=(), minimum_tokens=3200):
    if dataset not in {"qasper", "multifieldqa_en"}:
        raise ValueError("unsupported LongBench QA dataset")
    with ZipFile(path) as archive, archive.open(f"data/{dataset}.jsonl") as stream:
        rows = [json.loads(line) for line in stream]
    rows.sort(key=lambda row: sha256(f"{seed}:{row['_id']}".encode()).digest())
    workloads = []
    seen = set()
    excluded = set(excluded_documents)
    for row in rows:
        document = sha256(row["context"].encode()) if unique_documents or excluded else None
        if excluded and document.hexdigest() in excluded:
            continue
        source = "research article" if dataset == "qasper" else "document"
        reference = "article" if dataset == "qasper" else "document"
        prompt = (
            f"Read the {source} below. Answer from the {reference} in one short phrase or sentence. "
            f"For yes/no questions reply yes or no. If the {reference} does not provide the answer, "
            "reply unanswerable.\n\n"
            f"{row['context']}\n\nQuestion: {row['input']}"
        )
        if not minimum_tokens <= token_count(prompt) <= maximum_tokens:
            continue
        references = tuple(answer for answer in row["answers"] if answer.strip())
        if references:
            if unique_documents:
                key = document.digest()
                if key in seen:
                    continue
                seen.add(key)
            workloads.append(QasperWorkload(
                f"{dataset}/{row['_id']}", "retrieval", prompt, references[0], references[0], 48,
                references=references,
            ))
        if len(workloads) == count:
            return workloads
    raise ValueError(f"{dataset} archive did not supply {count} eligible cases")
