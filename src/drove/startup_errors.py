"""Turn a backend's startup failure into a safe, actionable client message.

The proxy is LAN-exposed, so backend stderr never reaches clients verbatim.
Instead, :func:`diagnose_startup_failure` matches stderr against known failure
signatures for the backend that failed and returns fixed text: a short reason
plus the next step to take. Any value lifted from stderr (a model type, an
architecture, a flag) must match :data:`_SAFE_TOKEN` before it is quoted back;
otherwise the generic reason is used. The full stderr stays on the exception's
notes for the server log.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from drove.backend import BACKEND_ASR, BACKEND_LLAMA, BACKEND_MLX, BACKEND_TTS

# What a value quoted from stderr may look like: identifiers and flag names only.
_SAFE_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,63}|--?[A-Za-z0-9][A-Za-z0-9_.\-]{0,62}")

# Stands for the model name in a hint; StartupDiagnosis.message() fills it in.
MODEL = "{model}"

# Next step when drove cannot say more than "it failed": doctor, then the log.
LOG_HINT = "Run 'drove doctor', and check the server log for the backend's own output."


@dataclass(frozen=True)
class StartupDiagnosis:
    """Why a backend failed to start, and what to do about it. Safe for clients.

    ``hint`` may contain :data:`MODEL`, replaced by the model name in
    :meth:`message` so suggested commands can be run as written.
    """

    reason: str
    hint: str

    def message(self, model_name: str) -> str:
        hint = self.hint.replace(MODEL, model_name)
        return f"Model {model_name!r} failed to start: {self.reason}. {hint}"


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
        "Upgrade mlx-lm with 'uv tool upgrade drove' (or 'uv cache clean mlx-lm' when drove "
        "provides mlx-lm through uv). If the newest release still lacks it, download a GGUF "
        "build of this model and serve it with llama-server.",
    )


def _llama_architecture(match: re.Match[str]) -> StartupDiagnosis:
    token = _token(match)
    subject = f"architecture {token!r}" if token else "this model's architecture"
    return StartupDiagnosis(
        f"this llama-server build does not support {subject}",
        "Update llama.cpp to a newer build, or point 'llama_server_bin' at one that "
        "supports it ('drove config llama_server_bin /path/to/llama-server').",
    )


def _llama_argument(match: re.Match[str]) -> StartupDiagnosis:
    token = _token(match)
    subject = f"the argument {token!r}" if token else "one of its arguments"
    return StartupDiagnosis(
        f"llama-server rejected {subject}",
        f"If you set it, remove it from 'drove models config {MODEL}' (including extra_args) "
        "or the [llama_server] section of drove's config. Otherwise drove added it for a "
        "newer llama.cpp: update llama.cpp.",
    )


def _fixed(reason: str, hint: str) -> Callable[[re.Match[str]], StartupDiagnosis]:
    diagnosis = StartupDiagnosis(reason, hint)
    return lambda _match: diagnosis


_ALL = frozenset({BACKEND_LLAMA, BACKEND_MLX, BACKEND_ASR, BACKEND_TTS})

# (backends it applies to, pattern, diagnosis). Checked in order; the first
# signature found anywhere in stderr wins, so specific causes come before broad
# ones. Memory patterns match only fatal allocation failures: backends log
# recoverable ones (such as pinned host memory) and carry on.
_SIGNATURES: list[
    tuple[frozenset[str], re.Pattern[str], Callable[[re.Match[str]], StartupDiagnosis]]
] = [
    (
        frozenset({BACKEND_MLX}),
        re.compile(r"Model type (\S+?) not supported"),
        _mlx_model_type,
    ),
    (
        frozenset({BACKEND_MLX}),
        # The chained import error mlx-lm raises for an unknown model type.
        re.compile(r"No module named 'mlx_lm\.models\.([^'\n]*)'"),
        _mlx_model_type,
    ),
    (
        frozenset({BACKEND_LLAMA}),
        re.compile(r"unknown model architecture: '([^'\n]*)'"),
        _llama_architecture,
    ),
    (
        frozenset({BACKEND_LLAMA}),
        re.compile(r"error: (?:invalid|unknown) argument: (\S+)"),
        _llama_argument,
    ),
    (
        frozenset({BACKEND_MLX}),
        re.compile(r"The 'mlx-lm' package is required|No module named '(?:mlx|mlx_lm)'"),
        _fixed(
            "mlx-lm is not installed in drove's environment",
            "Rerun 'make install' (its default extras include mlx; on Apple Silicon only).",
        ),
    ),
    (
        frozenset({BACKEND_ASR}),
        re.compile(r"No module named '(?:onnx_asr|onnxruntime)'"),
        _fixed(
            "the speech-to-text extra is not installed",
            "Rerun 'make install' (its default extras include asr).",
        ),
    ),
    (
        frozenset({BACKEND_TTS}),
        re.compile(r"needs the sox system package"),
        _fixed(
            "the Qwen3-TTS engine needs sox",
            "Install the sox system package and retry.",
        ),
    ),
    (
        frozenset({BACKEND_TTS}),
        re.compile(r"No module named '|not installed in the drove TTS runtime"),
        _fixed(
            "the text-to-speech engine's environment is missing a package",
            "drove builds it with uv on first use: check the server log for the install "
            "error, run 'uv cache clean' if a download was interrupted, and retry.",
        ),
    ),
    (
        _ALL,
        re.compile(
            r"out of memory|insufficient memory|cudaMalloc failed|MemoryError"
            r"|(?:failed|unable) to allocate (?:[\w.]+ )*?buffer"
            r"|failed to create context with model",
            re.IGNORECASE,
        ),
        _fixed(
            "it ran out of memory while loading",
            f"Stop other loaded models, lower ctx_size ('drove models config {MODEL} ctx_size "
            "8192'), or use a smaller quantization.",
        ),
    ),
    (
        frozenset({BACKEND_LLAMA}),
        re.compile(r"failed to open GGUF file|No such file or directory"),
        _fixed(
            "a model file it needs could not be opened",
            f"Check the file paths 'drove models config {MODEL}' shows, such as mmproj and "
            "model_draft, and download any file that is missing.",
        ),
    ),
    (
        _ALL,
        re.compile(
            r"invalid magic|failed to read magic|data is not within the file bounds"
            r"|SafetensorError"
        ),
        _fixed(
            "a model file is corrupt or truncated",
            f"Check the server log for which file. For the main weights, run 'drove models "
            f"delete {MODEL}' and download it again; for a draft model or projector, "
            "download that file again.",
        ),
    ),
]


def diagnose_startup_failure(
    stderr: str, *, backend: str, timeout: float | None = None
) -> StartupDiagnosis:
    """Explain a failed start of a *backend* from its *stderr*.

    *timeout* is set when the backend was still running at the health deadline;
    a recognized stderr signature still takes precedence, since a backend can
    stall after logging the real cause.
    """
    for backends, pattern, build in _SIGNATURES:
        if backend in backends and (match := pattern.search(stderr)):
            return build(match)
    if timeout is not None:
        return StartupDiagnosis(
            f"it did not become ready within {timeout:g}s",
            "Large models and first-run text-to-speech can be slow: raise the limit, for "
            f"example 'drove config startup_timeout_seconds {timeout * 2:g}' (a "
            "DROVE_STARTUP_TIMEOUT_SECONDS environment variable overrides it). " + LOG_HINT,
        )
    return StartupDiagnosis("the backend exited during startup", LOG_HINT)
