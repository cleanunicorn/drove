"""Turn a backend's startup failure into a safe, actionable client message.

The proxy is LAN-exposed, so backend stderr never reaches clients verbatim.
Instead, :func:`diagnose_startup_failure` matches stderr against known failure
signatures and returns fixed text: a short reason plus the next step to take.
Any value lifted from stderr (a model type, an architecture, a flag) must match
:data:`_SAFE_TOKEN` before it is quoted back; otherwise the generic reason is
used. The full stderr stays on the exception's notes for the server log.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass

# What a value quoted from stderr may look like: identifiers and flag names only.
_SAFE_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}|--?[A-Za-z0-9][A-Za-z0-9_.\-]{0,62}")

# Stands in for the model name in a hint.
MODEL = "<model>"

# Next step when drove cannot say more than "it failed": doctor, then the log.
LOG_HINT = "Run 'drove doctor', and check the server log for the backend's own output."


@dataclass(frozen=True)
class StartupDiagnosis:
    """Why a backend failed to start, and what to do about it. Safe for clients.

    *hint* is fixed text; each :data:`MODEL` in it becomes the model name.
    """

    reason: str
    hint: str

    def for_model(self, model_name: str, *, drove_command: str = "drove") -> StartupDiagnosis:
        """Fill in the model and keep suggested commands on the caller's configuration."""
        # Substitute in one pass so paths and model names are never reinterpreted.
        values = {MODEL: model_name, "drove ": f"{drove_command} "}
        hint = re.sub(r"<model>|\bdrove ", lambda m: values[m[0]], self.hint)
        return StartupDiagnosis(self.reason, hint)

    def message(self, model_name: str) -> str:
        hint = self.for_model(model_name).hint
        return f"Model {model_name!r} failed to start: {self.reason}. {hint}"


OUT_OF_MEMORY = StartupDiagnosis(
    "the system ran out of memory and killed it",
    "Stop other models or programs, lower cache_ram or ctx_size "
    f"('drove models config {MODEL}'), or use a smaller quantization.",
)


class BackendStartupError(RuntimeError):
    """A backend could not be launched or did not become healthy.

    ``diagnosis`` carries the client-safe explanation; the exception message
    and notes (which may hold backend stderr) are for the server log only.
    """

    def __init__(self, message: str, *, diagnosis: StartupDiagnosis | None = None) -> None:
        super().__init__(message)
        self.diagnosis = diagnosis


class BackendStartupTimeout(BackendStartupError, TimeoutError):
    """The backend kept running but never answered its health check in time."""


def _token(match: re.Match[str]) -> str | None:
    value = match.group(1)
    return value if _SAFE_TOKEN.fullmatch(value) else None


def _mlx_model_type(match: re.Match[str]) -> StartupDiagnosis:
    token = _token(match)
    subject = f"model type {token!r}" if token else "this model's type"
    return StartupDiagnosis(
        f"the installed mlx-lm does not support {subject}",
        "Rerun 'make install' to pick up the newest mlx-lm. If the newest release still "
        "lacks it, download a GGUF build of this model and serve it with llama-server.",
    )


def _llama_architecture(match: re.Match[str]) -> StartupDiagnosis:
    token = _token(match)
    subject = f"architecture {token!r}" if token else "this model's architecture"
    return StartupDiagnosis(
        f"this llama-server build does not support {subject}",
        "Update llama.cpp in the runtime selected for this model to support this architecture.",
    )


def _llama_projector(match: re.Match[str], *, local: bool) -> StartupDiagnosis:
    token = _token(match)
    subject = f"projector type {token!r}" if token else "this model's projector type"
    if local:
        hint = (
            "Update llama.cpp or select a compatible managed build for this model.\n"
            f"  drove models config {MODEL} runtime managed\n"
            "For text-only use, disable mmproj where configured. For a model sidecar, run\n"
            f"  drove models config {MODEL} --unset mmproj"
        )
    else:
        hint = (
            "Update llama.cpp on the server or select a runtime that supports this projector. "
            "For text-only use, disable mmproj in the server's model configuration."
        )
    return StartupDiagnosis(f"this llama-server build does not support {subject}", hint)


def _llama_argument(match: re.Match[str]) -> StartupDiagnosis:
    # llama-server also reports a stray *value* (say, from extra_args) this way;
    # quote only flag-shaped tokens so a config value never reaches a client.
    token = _token(match)
    if token and not token.startswith("-"):
        token = None
    subject = f"the argument {token!r}" if token else "one of its arguments"
    return StartupDiagnosis(
        f"llama-server rejected {subject}",
        f"Remove it from the model's settings ('drove models config {MODEL}', including "
        "extra_args) or update llama.cpp to a build that knows it.",
    )


def _fixed(reason: str, hint: str) -> Callable[[re.Match[str]], StartupDiagnosis]:
    diagnosis = StartupDiagnosis(reason, hint)
    return lambda _match: diagnosis


# Checked in order; the first signature found anywhere in stderr wins, so more
# specific causes come before broad ones such as memory or file errors.
_SIGNATURES: list[tuple[re.Pattern[str], Callable[[re.Match[str]], StartupDiagnosis]]] = [
    (re.compile(r"Model type (\S+?) not supported"), _mlx_model_type),
    (re.compile(r"error: (?:invalid|unknown) argument: (\S+)"), _llama_argument),
    (
        re.compile(r"The 'mlx-lm' package is required|No module named '?mlx(?:_lm)?(?![\w.])"),
        _fixed(
            "mlx-lm is not installed in drove's environment",
            "Rerun 'make install' (its default extras include mlx; on Apple Silicon only).",
        ),
    ),
    (
        re.compile(r"No module named '?(?:onnx_asr|onnxruntime)(?![\w.])"),
        _fixed(
            "the speech-to-text extra is not installed",
            "Rerun 'make install' (its default extras include asr).",
        ),
    ),
    (
        re.compile(r"needs the sox system package"),
        _fixed(
            "the Qwen3-TTS engine needs sox",
            "Install the sox system package and retry.",
        ),
    ),
    (
        re.compile(
            r"out of memory|insufficient memory|failed to allocate|unable to allocate"
            r"|cudaMalloc failed|MemoryError",
            re.IGNORECASE,
        ),
        _fixed(
            "it ran out of memory while loading",
            f"Stop other loaded models, lower ctx_size ('drove models config {MODEL}'), "
            "or use a smaller quantization.",
        ),
    ),
    (
        re.compile(
            # Not bare gguf_init_from_file: it also prefixes open and permission
            # failures, where deleting the model would be the wrong advice.
            r"invalid magic|failed to read magic"
            r"|data is not within the file bounds|safetensors_rust\.SafetensorError"
        ),
        _fixed(
            "the model files could not be read; they may be corrupt or truncated",
            f"Check the model and companion files ('drove models config {MODEL}'). "
            "Move damaged files out of the model directory, then download the model again.",
        ),
    ),
]


def match_startup_failure(stderr: str, *, local: bool = False) -> StartupDiagnosis | None:
    """Return a safe diagnosis only when the backend logged a known failure."""
    # Disabling the projector cannot help when even text-only loading fails.
    if match := re.search(r"unknown model architecture: '([^'\n]*)'", stderr):
        return _llama_architecture(match)
    # Only the local benchmark knows which store a model-changing command should target.
    if match := re.search(r"unknown projector type:[ \t]*([^\r\n]*)", stderr):
        return _llama_projector(match, local=local)
    for pattern, build in _SIGNATURES:
        if match := pattern.search(stderr):
            return build(match)
    return None


def diagnose_startup_failure(stderr: str, *, timeout: float | None = None) -> StartupDiagnosis:
    """Explain a failed start from the backend's *stderr*.

    *timeout* is set when the backend was still running at the health deadline;
    a recognized stderr signature still takes precedence, since a backend can
    stall after logging the real cause.
    """
    if diagnosis := match_startup_failure(stderr):
        return diagnosis
    if timeout is not None:
        # Never suggest a limit at or below the one that just ran out.
        suggested = max(1800, math.ceil(timeout * 2))
        return StartupDiagnosis(
            f"it did not become ready within {timeout:g}s",
            "Large models and first-run text-to-speech can be slow: raise the limit with "
            f"'drove config startup_timeout_seconds {suggested}'. " + LOG_HINT,
        )
    return StartupDiagnosis("the backend exited during startup", LOG_HINT)


def lost_backend_message(model_name: str, diagnosis: StartupDiagnosis | None) -> str:
    """Explain to a client why a running model stopped answering its request."""
    if diagnosis is None:
        return (
            f"Lost the connection to model {model_name!r} before it finished replying. {LOG_HINT}"
        )
    hint = diagnosis.for_model(model_name).hint
    return f"Model {model_name!r} stopped before it finished replying: {diagnosis.reason}. {hint}"
