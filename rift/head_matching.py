"""Offline matching of target heads to source heads from calibration summaries.

Keep tokenized documents or prompt families together when making a deterministic
calibration and held-out split. Aggregate scores over the calibration units and
fix candidate rules and validation thresholds before looking at held-out data.
Validate the frozen pairs on separate units. A failed pair stays rejected rather
than being replaced with a pair chosen using held-out evidence.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class HeadMatching:
    source_count: int
    global_sources: tuple[int | None, ...]
    rowwise_sources: tuple[int | None, ...]
    global_score: float
    rowwise_score: float


@dataclass(frozen=True)
class MatchValidation:
    global_accepted: tuple[int | None, ...]
    rowwise_accepted: tuple[int | None, ...]


def _minimum_cost_assignment(costs: list[list[int]]) -> tuple[int, ...]:
    """Rectangular Hungarian assignment for rows <= columns."""
    row_count, column_count = len(costs), len(costs[0])
    row_potentials = [0] * (row_count + 1)
    column_potentials = [0] * (column_count + 1)
    column_owners = [0] * (column_count + 1)
    predecessors = [0] * (column_count + 1)

    for row in range(1, row_count + 1):
        column_owners[0] = row
        column = 0
        visited = [False] * (column_count + 1)
        slacks: list[int | None] = [None] * (column_count + 1)
        while column_owners[column]:
            visited[column] = True
            current_row = column_owners[column]
            delta = None
            next_column = 0
            for candidate in range(1, column_count + 1):
                if visited[candidate]:
                    continue
                reduced_cost = (
                    costs[current_row - 1][candidate - 1]
                    - row_potentials[current_row]
                    - column_potentials[candidate]
                )
                slack = slacks[candidate]
                if slack is None or reduced_cost < slack:
                    slack = slacks[candidate] = reduced_cost
                    predecessors[candidate] = column
                if delta is None or slack < delta:
                    delta = slack
                    next_column = candidate

            # Each augmentation starts with at least one unowned column.
            assert delta is not None
            for candidate in range(column_count + 1):
                if visited[candidate]:
                    row_potentials[column_owners[candidate]] += delta
                    column_potentials[candidate] -= delta
                elif (slack := slacks[candidate]) is not None:
                    slacks[candidate] = slack - delta
            column = next_column

        while column:
            predecessor = predecessors[column]
            column_owners[column] = column_owners[predecessor]
            column = predecessor

    assignment = [0] * row_count
    for column, owner in enumerate(column_owners[1:]):
        if owner:
            assignment[owner - 1] = column
    return tuple(assignment)


def match_heads(calibration_scores: Iterable[Iterable[float | None]]) -> HeadMatching:
    """Match a nonempty matrix with target rows and source columns.

    Scores are finite similarities in [0, 1], where higher is better. Use None
    for absent evidence or calibration-ineligible edges. The global assignment
    maximizes eligible cardinality first and then total similarity, with a
    deterministic search order. The rowwise baseline can reuse a source and
    breaks ties by lowest source index. A missing match is represented by None.
    """
    scores = []
    for row in calibration_scores:
        converted: list[float | None] = []
        for value in row:
            if value is None:
                converted.append(None)
                continue
            try:
                score = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("calibration scores must be finite similarities in [0, 1]") from exc
            if isinstance(value, (bool, str, bytes)) or not 0.0 <= score <= 1.0:
                raise ValueError("calibration scores must be finite similarities in [0, 1]")
            converted.append(score)
        scores.append(converted)
    if not scores or not scores[0] or any(len(row) != len(scores[0]) for row in scores):
        raise ValueError("calibration scores must be a nonempty rectangular matrix")

    target_count, source_count = len(scores), len(scores[0])
    ratios = [
        [score.as_integer_ratio() if score is not None else None for score in row]
        for row in scores
    ]
    # Binary floats have power-of-two denominators. This scaling preserves
    # small differences that a float cardinality bonus could round away.
    scale = max((ratio[1] for row in ratios for ratio in row if ratio is not None), default=1)
    cardinality_bonus = min(target_count, source_count) * scale + 1
    costs = []
    for row in ratios:
        real_costs = [
            -cardinality_bonus - ratio[0] * (scale // ratio[1]) if ratio is not None else 1
            for ratio in row
        ]
        # Dummy columns permit every target to stay unmatched independently.
        costs.append(real_costs + [0] * target_count)

    global_sources = tuple(
        source if source < source_count else None for source in _minimum_cost_assignment(costs)
    )
    rowwise_sources = tuple(
        min(
            (source for source in range(source_count) if row[source] < 0),
            key=row.__getitem__,
            default=None,
        )
        for row in costs
    )

    def total(sources: tuple[int | None, ...]) -> float:
        return math.fsum(
            score for target, source in enumerate(sources)
            if source is not None and (score := scores[target][source]) is not None
        )

    return HeadMatching(
        source_count,
        global_sources,
        rowwise_sources,
        total(global_sources),
        total(rowwise_sources),
    )


def validate_matching(
    matching: HeadMatching,
    heldout_eligible: Iterable[Iterable[bool | None]],
) -> MatchValidation:
    """Filter frozen assignments using preregistered held-out pass flags.

    Use None for unmeasured edges and False for evaluated failures. Both are
    rejected. The output retains source indices only for evaluated passes.
    """
    flags = tuple(tuple(row) for row in heldout_eligible)
    if len(flags) != len(matching.global_sources) or any(
        len(row) != matching.source_count for row in flags
    ):
        raise ValueError("held-out eligibility must match the calibration matrix shape")
    if any(value is not None and type(value) is not bool for row in flags for value in row):
        raise ValueError("held-out eligibility must contain True, False, or None")

    def accepted(sources: tuple[int | None, ...]) -> tuple[int | None, ...]:
        return tuple(
            source if source is not None and flags[target][source] is True else None
            for target, source in enumerate(sources)
        )

    return MatchValidation(accepted(matching.global_sources), accepted(matching.rowwise_sources))
