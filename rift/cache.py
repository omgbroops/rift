"""Runtime-neutral metadata and exact reuse for exported text-prefill state."""

from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from itertools import chain
from math import prod
from threading import Lock


class Representation(str, Enum):
    DENSE = "dense"
    QUANTIZED = "quantized"
    SPARSIFIED = "sparsified"
    MERGED = "merged"
    PROJECTED = "projected"


class LayerKind(str, Enum):
    ATTENTION = "full_attention"
    GATED_DELTA = "gated_delta"


_DTYPE_BYTES = {"u8": 1, "f16": 2, "bf16": 2, "f32": 4}
_LAYER_COMPONENTS = {
    LayerKind.ATTENTION: ("key", "value"),
    LayerKind.GATED_DELTA: ("conv", "recurrent"),
}


@dataclass(frozen=True)
class BufferSpec:
    """Physical contiguous storage, with None for the growing KV token axis."""

    component: str
    shape: tuple[int | None, ...]
    dtype: str

    def __post_init__(self) -> None:
        if self.dtype not in _DTYPE_BYTES:
            raise ValueError(f"unsupported cache dtype {self.dtype!r}")
        if type(self.shape) is not tuple or not self.shape:
            raise ValueError("buffer shape must be a nonempty tuple")
        if any(dim is not None and (type(dim) is not int or dim <= 0) for dim in self.shape):
            raise ValueError("buffer dimensions must be positive integers or None")

    def nbytes(self, prefix_length: int) -> int:
        return _DTYPE_BYTES[self.dtype] * prod(
            prefix_length if dim is None else dim for dim in self.shape
        )


@dataclass(frozen=True)
class LayerSpec:
    kind: LayerKind
    buffers: tuple[BufferSpec, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kind, LayerKind):
            raise ValueError("unsupported cache layer kind")
        if type(self.buffers) is not tuple or any(
            not isinstance(buffer, BufferSpec) for buffer in self.buffers
        ):
            raise ValueError("layer buffers must be a tuple of buffer specs")
        if tuple(buffer.component for buffer in self.buffers) != _LAYER_COMPONENTS[self.kind]:
            raise ValueError(f"{self.kind.value} layers require {_LAYER_COMPONENTS[self.kind]}")
        dynamic_axes = 1 if self.kind is LayerKind.ATTENTION else 0
        if any(buffer.shape.count(None) != dynamic_axes for buffer in self.buffers):
            raise ValueError("only full-attention buffers have one dynamic token axis")


@dataclass(frozen=True)
class CacheIdentity:
    model: str
    model_revision: str
    tokenizer_revision: str
    owner: str
    position_signature: str
    runtime_abi: str
    layers: tuple[LayerSpec, ...]
    representation: Representation = Representation.DENSE
    transforms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        fields = (
            self.model,
            self.model_revision,
            self.tokenizer_revision,
            self.owner,
            self.position_signature,
            self.runtime_abi,
        )
        if any(not isinstance(field, str) or not field.strip() for field in fields):
            raise ValueError("cache provenance fields must be nonempty strings")
        if type(self.layers) is not tuple or not self.layers or any(
            not isinstance(layer, LayerSpec) for layer in self.layers
        ):
            raise ValueError("cache layout must list the model's layers in order")
        if not isinstance(self.representation, Representation):
            raise ValueError("unsupported cache representation")
        if type(self.transforms) is not tuple or any(
            not isinstance(transform, str) or not transform.strip() for transform in self.transforms
        ):
            raise ValueError("transform history must be a tuple of nonempty strings")


@dataclass(frozen=True)
class StateBuffer:
    """Bytes exported by a trusted adapter at the declared token boundary."""

    layer: int
    component: str
    prefix_length: int
    data: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.layer) is not int or self.layer < 0:
            raise ValueError("state must identify a nonnegative layer index")
        if type(self.prefix_length) is not int or self.prefix_length <= 0:
            raise ValueError("state must name a positive prefix boundary")
        if type(self.data) is not bytes:
            raise ValueError("cache payloads must be immutable bytes")


def _validate_context(token_ids: tuple[int, ...], positions: tuple[int, ...]) -> None:
    if type(token_ids) is not tuple or type(positions) is not tuple:
        raise ValueError("token IDs and positions must be tuples")
    if not token_ids or len(token_ids) != len(positions):
        raise ValueError("context needs a position for each token")
    if any(type(value) is not int or value < 0 for value in chain(token_ids, positions)):
        raise ValueError("token IDs and positions must be nonnegative integers")


@dataclass(frozen=True)
class CacheRecord:
    identity: CacheIdentity
    generation: int
    token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    # Outer index is layer order, inner index follows LayerSpec.buffers.
    state: tuple[tuple[StateBuffer, ...], ...]
    nbytes: int = field(init=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.identity, CacheIdentity):
            raise ValueError("cache record requires a cache identity")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("generation must be a nonnegative integer")
        _validate_context(self.token_ids, self.positions)
        if type(self.state) is not tuple or len(self.state) != len(self.identity.layers):
            raise ValueError("state must include every layer in the cache layout")
        prefix_length = len(self.token_ids)
        nbytes = 0
        for index, (layer, buffers) in enumerate(zip(self.identity.layers, self.state)):
            if type(buffers) is not tuple or len(buffers) != len(layer.buffers):
                raise ValueError(f"incomplete checkpoint state for layer {index}")
            for spec, buffer in zip(layer.buffers, buffers):
                if not isinstance(buffer, StateBuffer) or (
                    buffer.layer != index or buffer.component != spec.component
                ):
                    raise ValueError(f"expected {spec.component} state for layer {index}")
                if buffer.prefix_length != prefix_length:
                    raise ValueError(f"{spec.component} in layer {index} has a different boundary")
                if len(buffer.data) != spec.nbytes(prefix_length):
                    raise ValueError(f"{spec.component} in layer {index} has the wrong byte length")
                nbytes += len(buffer.data)
        object.__setattr__(self, "nbytes", nbytes)


class PrefixCache:
    """Byte-bounded LRU for exact, untransformed checkpoints of the current generation.

    The budget covers retained payload bytes. Readers may hold immutable records
    after eviction, so a runtime must also budget its own imports and references.
    The adapter supplies authenticated ownership and complete state; the cache
    checks compatibility and structure, but cannot validate the exported numbers.
    """

    def __init__(self, max_bytes: int) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("cache budget must be a nonnegative byte count")
        self._max_bytes = max_bytes
        self._used_bytes = 0
        self._generation = 0
        self._records: OrderedDict[
            tuple[CacheIdentity, tuple[int, ...], tuple[int, ...]], CacheRecord
        ] = OrderedDict()
        self._lock = Lock()

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def invalidate(self) -> int:
        """Drop all retained records and reject late exports from the old generation."""
        with self._lock:
            self._generation += 1
            self._records.clear()
            self._used_bytes = 0
            return self._generation

    def publish(self, record: CacheRecord) -> bool:
        """Return whether this complete record was admitted to the current generation."""
        identity = record.identity
        if identity.representation is not Representation.DENSE or identity.transforms:
            return False
        record_bytes = record.nbytes
        if record_bytes > self._max_bytes:
            return False
        key = (identity, record.token_ids, record.positions)
        with self._lock:
            if record.generation != self._generation:
                return False
            previous = self._records.pop(key, None)
            if previous is not None:
                self._used_bytes -= previous.nbytes
            while self._used_bytes + record_bytes > self._max_bytes:
                _, evicted = self._records.popitem(last=False)
                self._used_bytes -= evicted.nbytes
            self._records[key] = record
            self._used_bytes += record_bytes
            return True

    def lookup(
        self,
        identity: CacheIdentity,
        token_ids: tuple[int, ...],
        positions: tuple[int, ...],
        *,
        generation: int,
    ) -> CacheRecord | None:
        """Find the longest exact prefix, leaving at least one token for logits."""
        _validate_context(token_ids, positions)
        if identity.representation is not Representation.DENSE or identity.transforms:
            return None
        with self._lock:
            if type(generation) is not int or generation != self._generation:
                return None
            best_key = None
            best_length = 0
            for key in self._records:
                scope, saved_tokens, saved_positions = key
                length = len(saved_tokens)
                if scope != identity or not best_length < length < len(token_ids):
                    continue
                if token_ids[:length] == saved_tokens and positions[:length] == saved_positions:
                    best_key = key
                    best_length = length
            if best_key is None:
                return None
            self._records.move_to_end(best_key)
            return self._records[best_key]
