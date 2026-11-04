"""Deterministic, labeled retrieval prompts for model quality comparisons."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Literal


Split = Literal["calibration", "evaluation"]
Kind = Literal["prose", "registry"]


@dataclass(frozen=True)
class ReuseWorkload:
    case_id: str
    split: Split
    kind: Kind
    prefix: str
    document: str
    suffix: str
    expected: str
    target_row: int

    @property
    def prompt(self) -> str:
        return self.prefix + self.document + self.suffix


@dataclass(frozen=True)
class _Corpus:
    prose_prefix: str
    prose_lines: tuple[str, ...]
    prose_question: str
    site_names: tuple[str, ...]
    registry_prefix: str
    registry_subject: str
    registry_line: str
    registry_question: str
    labels: tuple[str, ...]
    details: tuple[str, ...]


_CORPORA = {
    "calibration": _Corpus(
        prose_prefix="Read the distribution office's dispatch notes. The notes identify each consignment by its routing label.\n\n",
        prose_lines=(
            "The keeper at {subject} finished the count {detail}. The dispatch clerk filed the consignment under routing label {label}.",
            "When the courier reached {subject} {detail}, the parcels were already tied. The manifest lists {label} as the routing label.",
            "The log for {subject} says the inspection took place {detail}. Its routing label was entered as {label} after the inspection.",
            "The {subject} supervisor marked the parcel ready {detail}. In the ledger, the routing label beside that parcel is {label}.",
            "A runner brought the receipt from {subject} {detail}. The office kept the same routing label, {label}, on the duplicate slip.",
        ),
        prose_question="What routing label did the distribution office record for {subject}? Give only the label.",
        site_names=("Birch Annex", "Orchard Depot", "Mason Hall", "Juniper Shed", "Copper Lodge", "Maple Yard"),
        registry_prefix="These are transfer records from the warehouse. Each row lists its own release handle.\n\n",
        registry_subject="TR-{row:04d}",
        registry_line="{subject} | pickup {detail} | release handle {label}",
        registry_question="Return the release handle for {subject}. Output only the handle.",
        labels=("amber", "cobalt", "flint", "moss", "pearl", "slate", "umber", "wheat"),
        details=("at dawn", "after lunch", "before closing", "during the evening shift", "near noon"),
    ),
    "evaluation": _Corpus(
        prose_prefix="The coastal survey team filed the following field notes. Use the filing label attached to the named inspection site.\n\n",
        prose_lines=(
            "The inspection at {subject} took place {detail}. Before leaving, the surveyor marked the report with filing label {label}.",
            "A surveyor visited {subject} {detail}. The filing label {label} appears next to this site in the completed inspection book.",
            "The team copied the gauge reading at {subject} {detail}. Back at the office they indexed the site report under {label}, its filing label.",
            "The boat waited while the team examined {subject} {detail}. Filing label {label} went on both copies of the report.",
            "An extra photograph was taken at {subject} {detail}. The surveyor stored it with the corresponding report, filing label {label}.",
        ),
        prose_question="In the coastal notes, which filing label identifies the report from {subject}? Respond with the label alone.",
        site_names=("Peregrine Pier", "Willow Quay", "Tern Jetty", "Otter Cove", "Kestrel Bank", "Silver Shoal"),
        registry_prefix="Read this transit handoff registry. A seal belongs to the packet listed on the same row.\n\n",
        registry_subject="PK-{row:04d}",
        registry_line="packet {subject}; logged {detail}; route seal = {label}",
        registry_question="Give the route seal assigned to packet {subject}. Respond with the seal alone.",
        labels=("azure", "cedar", "coral", "ivory", "jade", "ochre", "saffron", "violet"),
        details=("at low tide", "after the fog lifted", "just before sunset", "between rain showers", "before high tide"),
    ),
}


def build_reuse_workloads(
    *, split: Split, count: int = 8, rows: int = 48, seed: int = 42,
) -> tuple[ReuseWorkload, ...]:
    """Alternate prose and registry cases, rotating target rows within each kind.

    ``rows`` sets the length of the document. Measure ``case.prompt`` with the
    experiment's tokenizer when reporting token counts or choosing length bins.
    """
    if split not in _CORPORA:
        raise ValueError("split must be 'calibration' or 'evaluation'")
    if count < 1 or not 8 <= rows <= 10_000:
        raise ValueError("count must be positive and rows must be between 8 and 10000")

    corpus = _CORPORA[split]
    positions = (rows // 8, rows // 2, rows * 7 // 8)
    workloads = []
    for index in range(count):
        kind: Kind = "prose" if index % 2 == 0 else "registry"
        target_row = positions[(index // 2) % len(positions)]
        rng = random.Random(f"{seed}:{split}:{index}")
        numbers = rng.sample(range(len(corpus.labels) * 10_000), rows)
        is_prose = kind == "prose"
        subjects = [
            f"{rng.choice(corpus.site_names)} {row:04d}" if is_prose else corpus.registry_subject.format(row=row)
            for row in range(rows)
        ]
        labels = [f"{corpus.labels[number // 10_000]}-{number % 10_000:04d}" for number in numbers]
        lines = []
        for subject, label in zip(subjects, labels, strict=True):
            template = rng.choice(corpus.prose_lines) if is_prose else corpus.registry_line
            lines.append(template.format(subject=subject, label=label, detail=rng.choice(corpus.details)))
        separator = "\n\n" if is_prose else "\n"
        question = corpus.prose_question if is_prose else corpus.registry_question
        workloads.append(ReuseWorkload(
            case_id=f"{split}/{kind}/{index:03d}",
            split=split,
            kind=kind,
            prefix=corpus.prose_prefix if is_prose else corpus.registry_prefix,
            document=separator.join(lines),
            suffix="\n\n" + question.format(subject=subjects[target_row]),
            expected=labels[target_row],
            target_row=target_row,
        ))
    return tuple(workloads)
