"""Whether a model's weights can fit in host RAM, checked before it starts.

A start that cannot fit runs for a minute or more, then the kernel's OOM killer ends it,
often together with other programs. Refusing a model that would have started is worse than
missing one that would not, so every number here leans that way: the weights are a lower
bound, free swap counts as available, and anything unknown skips the check.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from drove.gguf import GGUFModelProfile
from drove.startup_errors import MODEL, StartupDiagnosis

_GIB = 1024**3
_PROC = Path("/proc")
#: Room for the KV cache, buffers and other programs, on top of the weights.
MARGIN_BYTES = 2 * _GIB
_USERS_SHOWN = 4
_USER_MIN_BYTES = _GIB // 2

# llama-server reads the weights into its own memory in these modes. In the others
# (auto, mmap, or none given) it maps the file, and the kernel can drop those pages.
_COPYING_LOAD_MODES = frozenset({"none", "mlock", "dio"})
# drove's own override: it keeps the PLE table, which is not counted, off the GPU.
_PLE_OVERRIDE = "per_layer_token_embd=CPU"


def holds_weights(settings: Mapping[str, Any]) -> bool:
    """Whether llama-server keeps its host weights in memory that cannot be reclaimed."""
    mode = settings.get("load_mode")
    if mode in _COPYING_LOAD_MODES:
        return True
    # Mapped and locked. Without the right to lock that much, llama-server only warns
    # and the pages stay reclaimable.
    return (mode == "mmap+mlock" or settings.get("mlock") is True) and _unlimited_memlock()


def _unlimited_memlock() -> bool:
    try:
        import resource
    except ImportError:  # not a Unix system
        return False
    return resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] == resource.RLIM_INFINITY


def held_weight_bytes(profile: GGUFModelProfile, settings: Mapping[str, Any], vram: int) -> int:
    """The least host RAM the weights can take, given *vram* bytes of GPU memory.

    ``_host_weight_bytes`` in hardware.py estimates the same split to size a cache, where
    guessing high is harmless. This one assumes the GPUs are filled to the last byte, unless
    the settings say which expert tensors stay behind.
    """
    # A PLE table is read from disk on demand, whatever the load mode, unless turned off.
    weights = (
        profile.total_bytes if settings.get("lazy_mode") == "off" else profile.active_weight_bytes
    )
    experts = profile.expert_block_bytes
    mtp = profile.metadata.nextn_predict_layers
    if mtp and "draft-mtp" not in str(settings.get("spec_type")):
        # llama-server skips the MTP layers, the last blocks, when it does not use them.
        blocks = profile.metadata.block_count or mtp
        weights = weights * (blocks - mtp) // blocks
        experts = tuple(item for item in experts if item[0] < blocks - mtp)
    if settings.get("n_gpu_layers") == 0 or settings.get("device") == "none":
        vram = 0
    held = weights - vram
    overrides = settings.get("override_tensor") or ()
    # Other overrides could move experts back to a GPU; unscanned experts are a guess.
    if profile.expert_bytes and all(item == _PLE_OVERRIDE for item in overrides):
        cutoff = settings.get("n_cpu_moe")
        if settings.get("cpu_moe"):
            held = max(held, sum(size for _, size in experts))
        elif isinstance(cutoff, int):
            held = max(held, sum(size for i, size in experts if i < cutoff))
    return max(0, held)


def available_bytes() -> int | None:
    """Memory a new process can get on Linux, including free swap; None when unknown."""
    try:
        text = (_PROC / "meminfo").read_text()
    except OSError:
        return None
    sizes = {name: int(kib) * 1024 for name, kib in re.findall(r"^(\w+):\s+(\d+) kB$", text, re.M)}
    if "MemAvailable" not in sizes:
        return None
    return sizes["MemAvailable"] + sizes.get("SwapFree", 0) + _zfs_cache_bytes()


def _zfs_cache_bytes() -> int:
    """ZFS gives its cache back under pressure, but the kernel does not count it as available."""
    try:
        text = (_PROC / "spl/kstat/zfs/arcstats").read_text()
    except OSError:
        return 0
    stats = {name: int(value) for name, value in re.findall(r"^(\w+)\s+\d+\s+(\d+)$", text, re.M)}
    return max(0, stats.get("size", 0) - stats.get("c_min", 0))


def largest_users() -> list[tuple[str, int, int]]:
    """The programs holding the most memory: (name, processes, bytes), largest first.

    Only the kernel's short process name is read, never the arguments.
    """
    totals: dict[str, tuple[int, int, int]] = {}
    for path in _PROC.glob("[0-9]*/status"):
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue  # it ended meanwhile
        name = re.search(r"^Name:\s*(.+)$", text, re.M)
        private = re.search(r"^RssAnon:\s*(\d+)", text, re.M)
        shared = re.search(r"^RssShmem:\s*(\d+)", text, re.M)
        if name is None or private is None or shared is None:
            continue  # a kernel thread
        # Clients see this name, and any program can choose its own.
        key = re.sub(r"[^\w .:+@()-]", "?", name[1])
        count, own, common = totals.get(key, (0, 0, 0))
        # Workers of one program usually share a segment, so it counts once.
        totals[key] = (count + 1, own + int(private[1]), max(common, int(shared[1])))
    users = [(name, n, (own + common) * 1024) for name, (n, own, common) in totals.items()]
    users = [user for user in users if user[2] >= _USER_MIN_BYTES]
    return sorted(users, key=lambda user: user[2], reverse=True)[:_USERS_SHOWN]


def shortage(held: int, available: int) -> StartupDiagnosis:
    """Explain a refused start: what it needs, what there is, and who has the rest."""
    users = ", ".join(
        f"{name}{f' ({count} processes)' if count > 1 else ''} {size / _GIB:.1f} GiB"
        for name, count, size in largest_users()
    )
    return StartupDiagnosis(
        f"it needs about {(held + MARGIN_BYTES) / _GIB:.1f} GiB of memory "
        f"({held / _GIB:.1f} GiB of weights plus a margin), but only "
        f"{available / _GIB:.1f} GiB is available, including free swap"
        + (f". Largest memory users: {users}" if users else ""),
        "Stop other models or programs, use a smaller quantization, or set load_mode to mmap "
        f"('drove models config {MODEL} load_mode mmap'). To start it anyway, run "
        "'drove config memory_check false'.",
    )
