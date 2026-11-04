"""Freeze a cross-layer reuse schedule from calibration statistics alone.

The work model counts causal QK tiles. It prices donor capture, lifetime,
calibration error, and optional fixed overhead in the same units. The estimates
rank candidates before measurement and are independent of held-out results.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from .head_matching import match_heads


@dataclass(frozen=True)
class SelectionConfig:
    context_lengths: tuple[int, ...]
    block_size: int = 64
    first_source: int = 0
    max_layer_distance: int = 1
    max_pairs: int = 2
    heads_per_pair: int = 4
    max_heads: int | None = None
    max_live_donors: int = 1
    max_live_donor_heads: int | None = None
    nmse_gate: float = 0.03
    min_jaccard: float = 0.0
    target_nmse_gates: Mapping[int, float] = field(default_factory=dict)
    assignment: Literal["one_to_one", "many_to_one"] = "one_to_one"
    donor_cost: float = 0.2
    retention_cost: float = 0.02
    error_cost: float = 1.0
    structure_cost: float = 0.05
    pair_overhead_blocks: float = 0.0
    replay_block_budget: int | None = None

    def __post_init__(self) -> None:
        lengths = tuple(self.context_lengths)
        integers = (
            *lengths, self.block_size, self.max_layer_distance, self.max_pairs,
            self.heads_per_pair, self.max_live_donors,
            *(limit for limit in (self.max_heads, self.max_live_donor_heads, self.replay_block_budget)
              if limit is not None),
        )
        if not lengths or any(type(value) is not int or value < 1 for value in integers):
            raise ValueError("context lengths and reuse budgets must be positive integers")
        if type(self.first_source) is not int or self.first_source < 0:
            raise ValueError("first source layer must be a nonnegative integer")
        gates = dict(self.target_nmse_gates)
        if any(type(layer) is not int or layer < 0 for layer in gates):
            raise ValueError("target NMSE gates must use nonnegative integer layer indices")
        weights = (
            self.nmse_gate, self.min_jaccard, *gates.values(), self.donor_cost,
            self.retention_cost, self.error_cost, self.structure_cost, self.pair_overhead_blocks,
        )
        if any(type(value) not in {int, float} or not math.isfinite(value) or value < 0 for value in weights):
            raise ValueError("cost weights and eligibility thresholds must be finite and nonnegative")
        if self.min_jaccard > 1 or self.assignment not in {"one_to_one", "many_to_one"}:
            raise ValueError("invalid minimum Jaccard or head assignment mode")
        object.__setattr__(self, "context_lengths", lengths)
        object.__setattr__(self, "target_nmse_gates", gates)


@dataclass(frozen=True, order=True)
class ReuseMapping:
    source_layer: int
    target_layer: int
    source_heads: tuple[int, ...]
    target_heads: tuple[int, ...]

    def __post_init__(self) -> None:
        if (
            type(self.source_layer) is not int or type(self.target_layer) is not int
            or not 0 <= self.source_layer < self.target_layer
        ):
            raise ValueError("reuse mapping requires an earlier source layer")
        if (
            type(self.source_heads) is not tuple or type(self.target_heads) is not tuple
            or not self.source_heads or len(self.source_heads) != len(self.target_heads)
            or any(type(head) is not int or head < 0 for head in self.source_heads + self.target_heads)
            or len(set(self.target_heads)) != len(self.target_heads)
        ):
            raise ValueError("reuse mapping needs paired head indices with distinct target heads")

    @property
    def unique_donor_heads(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.source_heads)))


@dataclass(frozen=True)
class PairEstimate:
    pair: ReuseMapping
    gross_causal_blocks_saved: float
    donor_capture_blocks: float
    retention_block_equivalents: float
    error_block_equivalents: float
    structure_block_equivalents: float
    pair_overhead_blocks: float
    head_output_nmse: tuple[float, ...]
    head_weighted_edge_jaccard: tuple[float, ...]
    replay_causal_blocks: float = 0.0

    @property
    def net_block_equivalents(self) -> float:
        return math.fsum((
            self.gross_causal_blocks_saved, -self.donor_capture_blocks, -self.replay_causal_blocks,
            -self.retention_block_equivalents, -self.error_block_equivalents,
            -self.structure_block_equivalents, -self.pair_overhead_blocks,
        ))


@dataclass(frozen=True)
class ReuseSelection:
    pairs: tuple[ReuseMapping, ...]
    estimates: tuple[PairEstimate, ...]
    peak_live_donors: int
    peak_live_donor_heads: int


def _peak_live(pairs: tuple[ReuseMapping, ...]) -> tuple[int, int]:
    events = []
    for pair in pairs:
        donors = len(pair.unique_donor_heads)
        events.extend(((pair.source_layer, 1, donors), (pair.target_layer, -1, -donors)))
    live = peak = heads = peak_heads = 0
    for _, change, head_change in sorted(events):
        live += change
        heads += head_change
        peak = max(peak, live)
        peak_heads = max(peak_heads, heads)
    return peak, peak_heads


def _pair_options(source: int, target: int, stats: Mapping, cfg: SelectionConfig, blocks: float, replay: float):
    try:
        nmse = tuple(tuple(float(value) for value in row) for row in stats["output_nmse"])
        jaccard = tuple(tuple(float(value) for value in row) for row in stats["weighted_edge_jaccard"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("pair statistics require numeric NMSE and Jaccard matrices") from exc
    source_count = len(nmse)
    target_count = len(nmse[0]) if nmse else 0
    if (
        not target_count or len(jaccard) != source_count
        or any(len(row) != target_count for row in (*nmse, *jaccard))
    ):
        raise ValueError("pair statistics must share a nonempty [source, target] shape")
    gate = cfg.target_nmse_gates.get(target, cfg.nmse_gate)
    edges = {
        (t, s): cfg.error_cost * nmse[s][t] + cfg.structure_cost * (1 - jaccard[s][t])
        for s in range(source_count) for t in range(target_count)
        if 0 <= nmse[s][t] <= gate and cfg.min_jaccard <= jaccard[s][t] <= 1
    }
    if not edges:
        return ()
    if not all(math.isfinite(penalty) for penalty in edges.values()):
        raise ValueError("calibration penalties exceed finite range")

    head_limit = min(cfg.heads_per_pair, target_count, cfg.max_heads or target_count)
    donor_limit = min(source_count, cfg.max_live_donor_heads or source_count)
    donor_penalty = cfg.donor_cost + (target - source) * cfg.retention_cost
    if cfg.assignment == "one_to_one":
        assignments = _one_to_one(edges, source_count, target_count, min(head_limit, donor_limit))
    else:
        assignments = _many_to_one(edges, head_limit, donor_limit, donor_penalty)

    options = []
    for assignment in assignments:
        target_heads, source_heads = map(tuple, zip(*assignment, strict=True))
        errors = tuple(nmse[s][t] for t, s in assignment)
        overlaps = tuple(jaccard[s][t] for t, s in assignment)
        mapping = ReuseMapping(source, target, source_heads, target_heads)
        donor_count = len(mapping.unique_donor_heads)
        estimate = PairEstimate(
            mapping, blocks * len(assignment),
            blocks * donor_count * cfg.donor_cost,
            blocks * donor_count * (target - source) * cfg.retention_cost,
            blocks * math.fsum(errors) * cfg.error_cost,
            blocks * math.fsum(1 - score for score in overlaps) * cfg.structure_cost,
            cfg.pair_overhead_blocks, errors, overlaps, replay * len(assignment),
        )
        if estimate.net_block_equivalents > 0:
            options.append(estimate)
    return tuple(options)


def _one_to_one(edges, sources: int, targets: int, head_limit: int):
    scale = max(1.0, max(edges.values()))
    scores = [[1 - edges[t, s] / scale if (t, s) in edges else None
               for s in range(sources)] for t in range(targets)]
    for count in range(1, head_limit + 1):
        # Spare rows claim unused sources. Spare columns absorb unused targets.
        # A perfect assignment therefore uses exactly count real head pairs.
        matrix = [row + [0.0] * (targets - count) for row in scores]
        matrix += [[0.0] * sources + [None] * (targets - count) for _ in range(sources - count)]
        matching = match_heads(matrix).global_sources
        if None in matching:
            break
        yield tuple((t, s) for t, s in enumerate(matching[:targets]) if s < sources)


def _many_to_one(edges, head_limit: int, donor_limit: int, donor_penalty: float):
    # Try every starting donor. Discount already retained heads on subsequent
    # choices so that several target heads can amortize one snapshot.
    for first_donor in sorted({s for _, s in edges}):
        donors: set[int] = set()
        chosen: dict[int, int] = {}
        for _ in range(head_limit):
            options = (
                (penalty + (donor_penalty if s not in donors else 0.0), t, s)
                for (t, s), penalty in edges.items()
                if t not in chosen and (s == first_donor if not chosen else s in donors or len(donors) < donor_limit)
            )
            option = min(options, default=None)
            if option is None:
                break
            _, target, source = option
            chosen[target] = source
            donors.add(source)
            yield tuple(sorted(chosen.items()))


def _best_schedule(options: tuple[PairEstimate, ...], cfg: SelectionConfig) -> tuple[PairEstimate, ...]:
    max_heads = cfg.max_heads or cfg.max_pairs * cfg.heads_per_pair
    if cfg.max_live_donors == 1:
        by_source: dict[int, list[PairEstimate]] = {}
        for option in options:
            by_source.setdefault(option.pair.source_layer, []).append(option)
        sources = sorted(by_source)

        @cache
        def best(index: int, pairs_left: int, heads_left: int):
            if index == len(sources) or not pairs_left or not heads_left:
                return 0.0, ()
            total, selected = best(index + 1, pairs_left, heads_left)
            for option in by_source[sources[index]]:
                head_count = len(option.pair.target_heads)
                if head_count > heads_left:
                    continue
                after = bisect_right(sources, option.pair.target_layer)
                rest, suffix = best(after, pairs_left - 1, heads_left - head_count)
                score = option.net_block_equivalents + rest
                if score > total or (
                    score == total and (not selected or option.pair < selected[0].pair)
                ):
                    total, selected = score, (option, *suffix)
            return total, selected

        return best(0, cfg.max_pairs, max_heads)[1]

    # Multiple live snapshots allow interleaving, so order by net benefit and
    # check endpoint and lifetime constraints before admitting each option.
    selected = []
    used_layers: set[int] = set()
    for option in options:
        pair = option.pair
        layers = {pair.source_layer, pair.target_layer}
        head_count = len(pair.target_heads)
        if head_count > max_heads or used_layers.intersection(layers):
            continue
        peak, peak_heads = _peak_live(tuple(item.pair for item in selected) + (pair,))
        if peak > cfg.max_live_donors or (
            cfg.max_live_donor_heads is not None and peak_heads > cfg.max_live_donor_heads
        ):
            continue
        selected.append(option)
        used_layers.update(layers)
        max_heads -= head_count
        if len(selected) == cfg.max_pairs or not max_heads:
            break
    return tuple(selected)


def select_reuse(
    candidate_stats: Mapping[tuple[int, int], Mapping], config: SelectionConfig,
) -> ReuseSelection:
    """Select eligible pairs from calibration matrices indexed [source, target].

    One-to-one assignment is optimized per head count. Many-to-one uses a
    deterministic seeded search. Nonoverlapping scheduling uses interval DP;
    interleaved scheduling uses greedy admission under hard lifetime budgets.
    """
    tiles = [(length + config.block_size - 1) // config.block_size for length in config.context_lengths]
    blocks = math.fsum(count * (count + 1) // 2 for count in tiles) / len(tiles)
    replay = 0.0
    if config.replay_block_budget is not None:
        capped = [(count, min(count, config.replay_block_budget)) for count in tiles]
        replay = math.fsum(cap * (cap + 1) // 2 + (count - cap) * cap for count, cap in capped) / len(tiles)
    options = []
    for layers, stats in candidate_stats.items():
        if (
            type(layers) is not tuple or len(layers) != 2
            or any(type(layer) is not int for layer in layers)
            or not 0 <= layers[0] < layers[1]
        ):
            raise ValueError("candidate keys must be (source layer, later target layer) integer tuples")
        source, target = layers
        if source >= config.first_source and target - source <= config.max_layer_distance:
            options.extend(_pair_options(source, target, stats, config, blocks, replay))

    # Equal plans can arise from different many-to-one seeds.
    ranked = tuple(sorted(set(options), key=lambda option: (-option.net_block_equivalents, option.pair)))
    selected = tuple(sorted(_best_schedule(ranked, config), key=lambda option: option.pair))
    pairs = tuple(option.pair for option in selected)
    return ReuseSelection(pairs, selected, *_peak_live(pairs))


@dataclass(frozen=True)
class FrozenReusePolicy:
    model: str
    revision: str
    calibration_id: str
    pairs: tuple[ReuseMapping, ...]

    def __post_init__(self) -> None:
        if any(not isinstance(value, str) or not value.strip() for value in (
            self.model, self.revision, self.calibration_id,
        )):
            raise ValueError("frozen policy requires model, revision, and calibration identifiers")
        if type(self.pairs) is not tuple or any(not isinstance(pair, ReuseMapping) for pair in self.pairs):
            raise ValueError("frozen policy requires validated reuse mappings")
        layers = [layer for pair in self.pairs for layer in (pair.source_layer, pair.target_layer)]
        if len(layers) != len(set(layers)):
            raise ValueError("frozen policy must use each layer in at most one pair")

    def to_dict(self) -> dict:
        pairs = []
        for pair in self.pairs:
            record = asdict(pair)
            record["source_heads"] = list(pair.source_heads)
            record["target_heads"] = list(pair.target_heads)
            pairs.append(record)
        return {"version": 1, "model": self.model, "revision": self.revision,
                "calibration_id": self.calibration_id, "pairs": pairs}

    @classmethod
    def from_dict(cls, record: Mapping) -> FrozenReusePolicy:
        if (
            not isinstance(record, Mapping)
            or record.keys() != {"version", "model", "revision", "calibration_id", "pairs"}
            or type(record["version"]) is not int or record["version"] != 1
            or type(record["pairs"]) is not list
        ):
            raise ValueError("invalid or unsupported frozen policy schema")
        pairs = []
        for pair in record["pairs"]:
            if (
                not isinstance(pair, Mapping)
                or pair.keys() != {"source_layer", "target_layer", "source_heads", "target_heads"}
                or type(pair["source_heads"]) is not list or type(pair["target_heads"]) is not list
            ):
                raise ValueError("invalid frozen policy mapping")
            pairs.append(ReuseMapping(pair["source_layer"], pair["target_layer"],
                                      tuple(pair["source_heads"]), tuple(pair["target_heads"])))
        return cls(record["model"], record["revision"], record["calibration_id"], tuple(pairs))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
        try:
            temporary.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> FrozenReusePolicy:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
