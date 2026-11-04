"""Separate calibration and evaluation prompts for matched sparse attention."""

import random

from .phase2_workloads import Phase2Workload, _document


def build_phase3_workloads(*, sections, seed, calibration=False):
    rng = random.Random(f"phase3:{calibration}:{seed}")
    records = (
        ("Juniper", "silver comet", "Orchid", "quiet harbor"),
        ("Cedar", "winter lantern", "Maple", "copper anchor"),
    ) if calibration else (
        ("Falcon", "blue lantern", "Kestrel", "amber river"),
        ("Badger", "green compass", "Otter", "white bridge"),
        ("Aster", "red umbrella", "Iris", "golden kite"),
        ("Coral", "purple garden", "Pearl", "orange cabin"),
    )
    workloads = []
    for index, (name, phrase, distractor, other_phrase) in enumerate(records):
        early = f"The {name} station's archive passphrase is {phrase}."
        late = f"The {distractor} station's archive passphrase is {other_phrase}."
        length = max(4, sections // 2) if index % 2 == 0 else sections
        document = _document(f"Station log {name}", length, rng.randrange(1 << 32), early, late)
        question = f"What is the archive passphrase for the {name} station? Give only the passphrase."
        workloads.append(Phase2Workload(
            f"distant/{name.lower()}", "retrieval", f"{document}\n\n{question}", phrase, phrase, 12,
        ))
    if calibration:
        return tuple(workloads)
    labeled = (
        ("factual/pacific", "factual", "Which ocean lies between California and Japan? Give just its name.",
         "Pacific Ocean", "text"),
        ("factual/oxygen", "factual", "Give only the chemical symbol for oxygen.", "O", "text"),
        ("coding/prefix", "coding", "In Python, what does \"rift\"[::-1] return? Give only the result, without quotes.",
         "tfir", "text"),
        ("reasoning/stock", "reasoning",
         "A library has 14 books. It lends out 5, then receives twice as many as it lent out. "
         "How many books are now in the library? Give only the number.", "19", "text"),
        ("constraints/json", "constraints",
         'Return a JSON object only, with exactly two fields. Set "status" to "ready" and "attempts" to 3.',
         '{"status":"ready","attempts":3}', "json"),
    )
    workloads.extend(Phase2Workload(case, kind, prompt, answer, answer, 24, fmt)
                     for case, kind, prompt, answer, fmt in labeled)
    workloads.append(Phase2Workload(
        "summary/transit", "summary",
        "Summarize this notice in one sentence. Blue Line trains skip Hill Street on Saturday because of "
        "track repairs. A free shuttle connects Hill Street to Oak Station. Sunday service is normal.",
        None, "On Saturday, a free shuttle to Oak Station replaces Blue Line service at Hill Street during "
        "track repairs, and regular service resumes Sunday.", 64,
        required_phrases=("Saturday", "Hill Street", "shuttle", "Oak Station"),
    ))
    return tuple(workloads)
