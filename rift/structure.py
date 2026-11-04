"""Offline structural comparisons of causal softmax attention captures.

The candidate restriction is inspired by cuAlign
(https://doi.org/10.1145/3624062.3625129). The token vertices here already
have known identities, so a head pair is scored using fixed token positions.
The resulting evidence says nothing about the head's value projection or gate.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
from bisect import bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import InitVar, asdict, dataclass, field
from operator import index
from pathlib import Path


AttentionWeights = tuple[tuple[tuple[float, ...], ...], ...]
TokenGraph = tuple[dict[int, float], ...]


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _positions(values: Iterable[int], name: str) -> tuple[int, ...]:
    positions = tuple(_integer(value, name) for value in values)
    if not positions or positions[0] < 0 or any(
        left >= right for left, right in zip(positions, positions[1:])
    ):
        raise ValueError(f"{name} must be nonempty and strictly increasing")
    return positions


@dataclass(frozen=True)
class AttentionCapture:
    """One sample and one layer of post-softmax weights [heads, queries, keys].

    Positions are causal token slots, including any prefix or decode offset.
    The caller supplies a context ID that identifies the tokenized sample and
    any segment or mask semantics. Use unpadded CPU weights from an eval pass.
    For tensor libraries, converting the selected sample with tolist() avoids
    creating a separate scalar tensor for every weight during export.
    """

    captured_weights: InitVar[Iterable[Iterable[Iterable[float]]]]
    query_positions: tuple[int, ...]
    key_positions: tuple[int, ...]
    context_id: str
    weights: AttentionWeights = field(init=False, repr=False)

    @classmethod
    def from_weights(
        cls,
        weights: Iterable[Iterable[Iterable[float]]],
        *,
        query_positions: Iterable[int],
        key_positions: Iterable[int],
        context_id: str,
    ) -> AttentionCapture:
        return cls(weights, tuple(query_positions), tuple(key_positions), context_id)

    def __post_init__(self, captured_weights: Iterable[Iterable[Iterable[float]]]) -> None:
        if not isinstance(self.context_id, str) or not self.context_id.strip():
            raise ValueError("context_id must identify the tokenized sample")
        queries = _positions(self.query_positions, "query_positions")
        keys = _positions(self.key_positions, "key_positions")
        causal_widths = tuple(bisect_right(keys, query) for query in queries)
        heads = []
        for head in captured_weights:
            rows = []
            for query_index, row in enumerate(head):
                if query_index >= len(queries):
                    raise ValueError("each head must contain one row per query")
                weights = tuple(float(value) for value in row)
                if len(weights) != len(keys):
                    raise ValueError("each attention row must contain one weight per key")
                if any(not 0.0 <= value <= 1.0 for value in weights):
                    raise ValueError("attention weights must be finite probabilities in [0, 1]")
                if any(weights[causal_widths[query_index]:]):
                    raise ValueError("causal attention has nonzero weight on a future key")
                mass = math.fsum(weights)
                # Account for rounding of captured half-precision probabilities.
                if not math.isclose(mass, 1.0, rel_tol=0.0, abs_tol=0.005):
                    raise ValueError("each attention row must sum to one")
                rows.append(tuple(value / mass for value in weights))
            if len(rows) != len(queries):
                raise ValueError("each head must contain one row per query")
            heads.append(tuple(rows))
        if not heads:
            raise ValueError("an attention capture must contain at least one head")
        object.__setattr__(self, "weights", tuple(heads))
        object.__setattr__(self, "query_positions", queries)
        object.__setattr__(self, "key_positions", keys)


@dataclass(frozen=True)
class HeadAlignment:
    source_head: int
    target_head: int
    mean_total_variation: float
    max_total_variation: float
    weighted_edge_jaccard: float


def _token_graph(capture: AttentionCapture, head: int, top_k: int) -> TokenGraph:
    return tuple(
        dict(
            heapq.nlargest(
                top_k,
                ((key, weight) for key, weight in zip(capture.key_positions, row) if weight),
                key=lambda edge: (edge[1], -edge[0]),
            )
        )
        for row in capture.weights[head]
    )


def _edge_jaccard(source: TokenGraph, target: TokenGraph) -> float:
    intersection = []
    union = []
    for left, right in zip(source, target):
        keys = left.keys() | right.keys()
        weights = [(left.get(key, 0.0), right.get(key, 0.0)) for key in keys]
        intersection.append(math.fsum(min(pair) for pair in weights))
        union.append(math.fsum(max(pair) for pair in weights))
    return math.fsum(intersection) / math.fsum(union)


def rank_head_alignments(
    source: AttentionCapture,
    target: AttentionCapture,
    *,
    candidates: Mapping[int, Iterable[int]],
    top_k: int = 8,
) -> tuple[HeadAlignment, ...]:
    """Score allowed source heads per target head using aligned token positions.

    Dense total variation measures the probability mass difference per query.
    Weighted Jaccard compares graphs with the top-k positive edges per query.
    Results are grouped by target head and ordered by numerical error, edge
    agreement, then source index. A source may rank for multiple targets.
    """
    top_k = _integer(top_k, "top_k")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if (
        source.context_id != target.context_id
        or source.query_positions != target.query_positions
        or source.key_positions != target.key_positions
    ):
        raise ValueError("captures must use the same context and token positions")

    source_graphs: dict[int, TokenGraph] = {}
    alignments = []
    for target_head, sources in candidates.items():
        target_head = _integer(target_head, "target head index")
        if not 0 <= target_head < len(target.weights):
            raise ValueError(f"target head index {target_head} is out of range")
        source_heads = {_integer(head, "source head index") for head in sources}
        if not source_heads:
            continue
        target_graph = _token_graph(target, target_head, top_k)
        for source_head in source_heads:
            if not 0 <= source_head < len(source.weights):
                raise ValueError(f"source head index {source_head} is out of range")
            if source_head not in source_graphs:
                source_graphs[source_head] = _token_graph(source, source_head, top_k)
            query_distances = [
                math.fsum(abs(left - right) for left, right in zip(source_row, target_row)) / 2
                for source_row, target_row in zip(
                    source.weights[source_head], target.weights[target_head]
                )
            ]
            alignments.append(
                HeadAlignment(
                    source_head,
                    target_head,
                    math.fsum(query_distances) / len(query_distances),
                    max(query_distances),
                    _edge_jaccard(source_graphs[source_head], target_graph),
                )
            )
    alignments.sort(
        key=lambda pair: (
            pair.target_head,
            pair.mean_total_variation,
            pair.max_total_variation,
            -pair.weighted_edge_jaccard,
            pair.source_head,
        )
    )
    return tuple(alignments)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="JSON with source and target captures, candidates by target head, and optional top_k",
    )
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        candidates = data["candidates"]
        if not isinstance(candidates, dict):
            raise ValueError("candidates must be an object keyed by target head index")
        candidate_ids = {int(head): sources for head, sources in candidates.items()}
        if {str(head) for head in candidate_ids} != candidates.keys():
            raise ValueError("candidate keys must be canonical integer indices")
        results = rank_head_alignments(
            AttentionCapture.from_weights(**data["source"]),
            AttentionCapture.from_weights(**data["target"]),
            candidates=candidate_ids,
            top_k=data.get("top_k", 8),
        )
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps([asdict(result) for result in results], indent=2))


if __name__ == "__main__":
    main()
