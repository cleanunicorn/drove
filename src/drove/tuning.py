"""Plan llama-server settings for a large context on a given amount of memory.

Everything here is derived from the GGUF header and the numbers the caller
passes in: no model is special-cased, and nothing reads the machine. The
planner answers two questions for one model at one context size:

- Does it fit? Weights and the KV cache must stay inside the memory the GPU
  may use, or the backend pages and slows to a crawl.
- Will a returning conversation be re-processed? llama-server keeps the prompt
  state of idle conversations in RAM only up to ``cache_ram`` MiB (8192 by
  default); a state larger than that is dropped, and the whole prompt is
  evaluated again the next time that conversation continues.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from drove.gguf import ModelMetadata

MIB = 1024**2
GIB = 1024**3

#: Share of unified memory macOS lets the GPU wire by default on large machines
#: (raised with ``sysctl iogpu.wired_limit_mb``). An assumption, hence overridable.
DEFAULT_USABLE_FRACTION = 0.75

#: Compute buffers and backend overhead beside the weights and KV cache.
RUNTIME_RESERVE_BYTES = 2 * GIB
#: Left to the OS and other applications when sizing the RAM prompt cache.
SYSTEM_RESERVE_BYTES = 8 * GIB

#: llama-server's own ``--cache-ram`` default, in MiB.
LLAMA_DEFAULT_CACHE_RAM_MIB = 8192
#: Idle conversations the RAM prompt cache is sized to hold at full context.
CACHED_CONVERSATIONS = 2
#: A parked conversation is its KV cache plus context checkpoints and, for
#: hybrid models, recurrent state. Measured on qwen35: a 27,853-token state was
#: 1,891 MiB against 1,741 MiB of KV cache, plus 150 MiB per checkpoint (up to
#: 32 of them, at least 8,192 tokens apart) — 1.31× the KV cache at 256k tokens.
STATE_OVERHEAD = 1.5

#: Bytes per cached element, as llama-server allocates them. Measured against
#: llama-server's ``llama_kv_cache: size = …`` log line: f16 is 2 bytes, and
#: q8_0 stores 32 elements in 34 bytes.
KV_BYTES_PER_ELEMENT = {"f16": 2.0, "q8_0": 34 / 32}
#: Tried in this order: full precision first, the smaller cache only to fit.
KV_TYPES = ("f16", "q8_0")

_TOKENS_RE = re.compile(r"(\d+(?:\.\d+)?)([km])?", re.IGNORECASE)


def parse_tokens(value: str) -> int:
    """Parse a token count: ``262144``, ``256k`` (×1024) or ``1m`` (×1024²)."""
    match = _TOKENS_RE.fullmatch(value.strip().replace("_", "").replace(",", ""))
    if match is None:
        raise ValueError(
            f"Invalid context size '{value}'. Use a token count such as 262144 or 256k."
        )
    number, unit = match.groups()
    tokens = int(float(number) * {"": 1, "k": 1024, "m": 1024**2}[(unit or "").lower()])
    if tokens <= 0:
        raise ValueError("The context size must be greater than zero.")
    return tokens


def attention_layers(meta: ModelMetadata) -> int | None:
    """Blocks that keep a KV cache of their own, or None when the header does not say.

    Hybrid models (``full_attention_interval``) attend in one block of every N
    and carry ``nextn_predict_layers`` trailing blocks llama-server does not
    load: qwen35 declares 65 blocks, interval 4 and one prediction block, and
    llama-server allocates a 16-layer KV cache for it. ``shared_kv_layers``
    blocks reuse another block's cache: gemma4 declares 42 blocks, 18 of them
    shared, and llama-server allocates 24 layers.
    """
    if not meta.block_count:
        return None
    blocks = meta.block_count
    if meta.full_attention_interval and meta.full_attention_interval > 1:
        blocks -= meta.nextn_predict_layers or 0
        blocks = -(-blocks // meta.full_attention_interval)
    blocks -= meta.shared_kv_layers or 0
    return blocks if blocks > 0 else None


def _windowed(meta: ModelMetadata, layers: int) -> tuple[bool, ...] | None:
    """Per layer, whether it attends over the sliding window only; None if unknown."""
    if not meta.sliding_window:
        return (False,) * layers
    pattern = meta.sliding_window_pattern
    if pattern is None or len(pattern) < layers:
        return None
    return pattern[:layers]


def is_upper_bound(meta: ModelMetadata) -> bool:
    """Whether the KV size counts windowed layers as full ones for want of a layout.

    True for a sliding-window model that does not list its windowed layers
    (``sliding_window_pattern``).
    """
    layers = attention_layers(meta)
    return layers is not None and _windowed(meta, layers) is None


def kv_elements_per_token(meta: ModelMetadata) -> int | None:
    """K plus V elements one token occupies across all layers, or None if unknown.

    Windowed layers are counted over the whole context, not the window: drove
    starts sliding-window models with ``--swa-full`` so their prompt cache can
    be restored, and llama-server then allocates every layer at full length
    (without it, a windowed layer holds only the window). They have their own,
    usually narrower, head width, and a model may give each layer its own
    number of KV heads.
    """
    layers = attention_layers(meta)
    if layers is None:
        return None
    if meta.head_count_kv:
        heads: tuple[int, ...] = (meta.head_count_kv,) * layers
    elif meta.head_count_kv_layers and len(meta.head_count_kv_layers) >= layers:
        heads = meta.head_count_kv_layers[:layers]
    else:
        return None
    # Like llama.cpp: a head is embedding_length / head_count wide unless the
    # file overrides the key or value length.
    head_dim = (
        meta.embedding_length // meta.head_count
        if (meta.embedding_length and meta.head_count)
        else None
    )
    key = meta.key_length or head_dim
    value = meta.value_length or head_dim
    if not key or not value:
        return None
    full = key + value
    narrow = (meta.key_length_swa or key) + (meta.value_length_swa or value)
    windowed = _windowed(meta, layers) or (False,) * layers
    return sum(h * (narrow if w else full) for h, w in zip(heads, windowed, strict=True))


def kv_cache_bytes(meta: ModelMetadata, ctx: int, kv_type: str = "f16") -> int | None:
    """Size of the KV cache for *ctx* tokens, or None when the shape is unknown."""
    elements = kv_elements_per_token(meta)
    if elements is None:
        return None
    return int(elements * ctx * KV_BYTES_PER_ELEMENT[kv_type])


class TuneError(ValueError):
    """The plan cannot be made; the message says what is missing."""


@dataclass(frozen=True)
class TunePlan:
    """Settings for one model at one context size, and the memory they need."""

    ctx: int
    kv_type: str
    weights_bytes: int
    kv_bytes: int
    usable_bytes: int
    memory_bytes: int
    cache_ram_mib: int
    #: Sidecar keys to set.
    settings: dict[str, int | str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    @property
    def needed_bytes(self) -> int:
        """What the GPU must hold: weights, KV cache and runtime buffers."""
        return self.weights_bytes + self.kv_bytes + RUNTIME_RESERVE_BYTES

    @property
    def fits(self) -> bool:
        return self.needed_bytes <= self.usable_bytes

    @property
    def state_bytes(self) -> int:
        """Allowance for one parked full-context conversation."""
        return int(self.kv_bytes * STATE_OVERHEAD)

    @property
    def cached_conversations(self) -> float:
        """Full-context conversations the RAM prompt cache can hold."""
        return self.cache_ram_mib * MIB / self.state_bytes if self.state_bytes else 0.0


def max_context(meta: ModelMetadata, weights_bytes: int, usable_bytes: int, kv_type: str) -> int:
    """Largest context whose KV cache still fits beside the weights (0 = none)."""
    elements = kv_elements_per_token(meta)
    room = usable_bytes - weights_bytes - RUNTIME_RESERVE_BYTES
    if not elements or room <= 0:
        return 0
    return int(room / (elements * KV_BYTES_PER_ELEMENT[kv_type]))


def plan_model(
    meta: ModelMetadata,
    *,
    weights_bytes: int,
    memory_bytes: int,
    ctx: int | None = None,
    usable_fraction: float = DEFAULT_USABLE_FRACTION,
) -> TunePlan:
    """Plan the context, KV cache type and prompt-cache size for one model.

    *ctx* defaults to the model's training context and is capped at it, since
    llama-server never gives a request more. The KV cache stays f16 when that
    fits and drops to q8_0 only to fit. A plan that still does not fit is
    returned with ``fits`` false and a note naming the largest context that
    would — never a suggestion to use smaller weights.
    """
    if not 0 < usable_fraction <= 1:
        raise TuneError("The usable memory fraction must be greater than 0 and at most 1.")
    if kv_elements_per_token(meta) is None:
        raise TuneError(
            "This model's GGUF header does not describe its attention layers, "
            "so its KV cache cannot be sized."
        )
    notes: list[str] = []
    training = meta.context_length
    if ctx is None:
        if not training:
            raise TuneError("This model does not declare a training context; pass --ctx.")
        ctx = training
    elif training and ctx > training:
        notes.append(
            f"Requested {ctx:,} tokens, but the model was trained for {training:,}; "
            "llama-server caps a request there, so the plan uses the training context."
        )
        ctx = training

    usable = int(memory_bytes * usable_fraction)
    for kv_type in KV_TYPES:
        kv = kv_cache_bytes(meta, ctx, kv_type) or 0
        if weights_bytes + kv + RUNTIME_RESERVE_BYTES <= usable:
            break
    if is_upper_bound(meta):
        notes.append(
            "This sliding-window model does not list which layers are windowed, so "
            "every layer is counted at full width: the KV cache size is an upper bound."
        )
    if kv_type != KV_TYPES[0]:
        notes.append(
            "The KV cache is quantized to q8_0 to fit: about half the cache memory, "
            "at some cost in speed and fidelity. The weights are left as they are."
        )

    needed = weights_bytes + kv + RUNTIME_RESERVE_BYTES
    if needed > usable:
        largest = max_context(meta, weights_bytes, usable, kv_type)
        notes.append(
            f"This does not fit: it needs {needed / GIB:.1f} GiB and "
            f"{usable / GIB:.1f} GiB is usable. "
            + (
                f"The largest context that fits is about {largest:,} tokens."
                if largest
                else "The weights alone leave no room for a context."
            )
        )

    # The RAM prompt cache holds states of conversations that are not in a
    # slot. It shares system memory with everything else.
    spare = memory_bytes - needed - SYSTEM_RESERVE_BYTES
    state = int(kv * STATE_OVERHEAD)
    cache_ram = max(0, min(CACHED_CONVERSATIONS * state, spare)) // MIB
    settings: dict[str, int | str] = {
        "ctx_size": ctx,
        "cache_type_k": kv_type,
        "cache_type_v": kv_type,
    }
    if cache_ram > LLAMA_DEFAULT_CACHE_RAM_MIB:
        settings["cache_ram"] = cache_ram
    else:
        # llama-server's default is at least as large; never shrink it.
        cache_ram = LLAMA_DEFAULT_CACHE_RAM_MIB
    if cache_ram * MIB < state:
        notes.append(
            "The RAM prompt cache cannot hold one full-context conversation, so "
            "switching between two long conversations re-processes the prompt."
        )
    return TunePlan(
        ctx=ctx,
        kv_type=kv_type,
        weights_bytes=weights_bytes,
        kv_bytes=kv,
        usable_bytes=usable,
        memory_bytes=memory_bytes,
        cache_ram_mib=cache_ram,
        settings=settings,
        notes=tuple(notes),
    )
