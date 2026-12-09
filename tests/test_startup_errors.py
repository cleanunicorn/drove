"""Backend startup failures become safe, actionable client messages."""

from __future__ import annotations

import pytest

from drove.backend import BACKEND_ASR, BACKEND_LLAMA, BACKEND_MLX, BACKEND_TTS
from drove.startup_errors import (
    LOG_HINT,
    BackendStartupError,
    BackendStartupTimeout,
    StartupDiagnosis,
    diagnose_startup_failure,
)

_MLX_TYPE = "the installed mlx-lm does not support model type 'qwen4_moe'"

_CASES = [
    pytest.param(
        BACKEND_MLX,
        "ModuleNotFoundError: No module named 'mlx_lm.models.qwen4_moe'\n"
        "ValueError: Model type qwen4_moe not supported.",
        _MLX_TYPE,
        "uv tool upgrade drove",
        id="mlx-model-type",
    ),
    pytest.param(
        BACKEND_MLX,
        # The chained import error alone: stderr cut short, or other wording.
        "ModuleNotFoundError: No module named 'mlx_lm.models.qwen4_moe'",
        _MLX_TYPE,
        "GGUF",
        id="mlx-model-type-import-only",
    ),
    pytest.param(
        BACKEND_LLAMA,
        "llama_model_load: error loading model: error loading model architecture: "
        "unknown model architecture: 'qwen4exp'\nllama_load_model_from_file: failed to load",
        "this llama-server build does not support architecture 'qwen4exp'",
        "Update llama.cpp",
        id="llama-architecture",
    ),
    pytest.param(
        BACKEND_LLAMA,
        "error: invalid argument: --n-parallel",
        "llama-server rejected the argument '--n-parallel'",
        "[llama_server]",
        id="llama-flag",
    ),
    pytest.param(
        BACKEND_MLX,
        "RuntimeError: The 'mlx-lm' package is required for MLX models on Apple Silicon.",
        "mlx-lm is not installed",
        "make install",
        id="mlx-missing",
    ),
    pytest.param(
        BACKEND_MLX,
        "ModuleNotFoundError: No module named 'mlx_lm'",
        "mlx-lm is not installed",
        "make install",
        id="mlx-module-missing",
    ),
    pytest.param(
        BACKEND_ASR,
        "ModuleNotFoundError: No module named 'onnx_asr'",
        "the speech-to-text extra is not installed",
        "make install",
        id="asr-missing",
    ),
    pytest.param(
        BACKEND_TTS,
        "error: the qwen engine needs the sox system package (e.g. sudo apt install sox)",
        "needs sox",
        "Install the sox",
        id="sox",
    ),
    pytest.param(
        BACKEND_TTS,
        "ModuleNotFoundError: No module named 'onnxruntime'",
        "the text-to-speech engine's environment is missing a package",
        "uv cache clean",
        id="tts-engine-package",
    ),
    pytest.param(
        BACKEND_LLAMA,
        "ggml_metal_buffer_init: error: failed to allocate buffer, size = 20480.00 MiB",
        "ran out of memory",
        "ctx_size",
        id="llama-oom",
    ),
    pytest.param(
        BACKEND_LLAMA,
        "llama_kv_cache: failed to allocate CUDA0 buffer for kv cache",
        "ran out of memory",
        "smaller quantization",
        id="llama-kv-oom",
    ),
    pytest.param(
        BACKEND_MLX,
        "[METAL] Command buffer execution failed: Insufficient Memory",
        "ran out of memory",
        "smaller quantization",
        id="mlx-oom",
    ),
    pytest.param(
        BACKEND_LLAMA,
        "gguf_init_from_file_impl: failed to open GGUF file '/x/mmproj.gguf' "
        "(No such file or directory)",
        "a model file it needs could not be opened",
        "mmproj",
        id="missing-projector",
    ),
    pytest.param(
        BACKEND_LLAMA,
        "gguf_init_from_file_impl: invalid magic characters: 'abcd', expected 'GGUF'",
        "corrupt or truncated",
        "drove models delete",
        id="corrupt-gguf",
    ),
]


@pytest.mark.parametrize(("backend", "stderr", "reason", "hint"), _CASES)
def test_known_failures_name_the_cause_and_next_step(
    backend: str, stderr: str, reason: str, hint: str
) -> None:
    diagnosis = diagnose_startup_failure(stderr, backend=backend)
    assert reason in diagnosis.reason
    assert hint in diagnosis.hint


@pytest.mark.parametrize(
    ("backend", "stderr"),
    [
        # Another backend's signature says nothing about this one.
        (BACKEND_ASR, "error: the qwen engine needs the sox system package"),
        (BACKEND_LLAMA, "ValueError: Model type qwen4_moe not supported."),
        (BACKEND_MLX, "unknown model architecture: 'qwen4exp'"),
        # Recoverable allocation warnings are not out-of-memory failures.
        (BACKEND_LLAMA, "warning: failed to allocate 512.00 MiB of pinned memory\nSegfault"),
    ],
)
def test_signatures_that_do_not_apply_fall_back_to_doctor_and_log(
    backend: str, stderr: str
) -> None:
    diagnosis = diagnose_startup_failure(stderr, backend=backend)
    assert diagnosis == StartupDiagnosis("the backend exited during startup", LOG_HINT)


def test_unrecognized_exit_points_to_doctor_and_log() -> None:
    diagnosis = diagnose_startup_failure("Segmentation fault: 11", backend=BACKEND_LLAMA)
    assert diagnosis == StartupDiagnosis("the backend exited during startup", LOG_HINT)
    assert "Segmentation" not in diagnosis.message("m")


@pytest.mark.parametrize(("timeout", "suggested"), [(120.0, "240"), (3600.0, "7200")])
def test_timeout_suggests_a_higher_limit_than_the_current_one(
    timeout: float, suggested: str
) -> None:
    diagnosis = diagnose_startup_failure(
        "loading tensors...", backend=BACKEND_LLAMA, timeout=timeout
    )
    assert diagnosis.reason == f"it did not become ready within {timeout:g}s"
    assert f"drove config startup_timeout_seconds {suggested}'" in diagnosis.hint


def test_a_known_cause_wins_over_a_timeout() -> None:
    diagnosis = diagnose_startup_failure(
        "cudaMalloc failed: out of memory", backend=BACKEND_LLAMA, timeout=30.0
    )
    assert "ran out of memory" in diagnosis.reason


@pytest.mark.parametrize(
    "token",
    ["/Users/someone/secret", "a b", "x" * 80, "<script>", ""],
)
def test_unsafe_values_from_stderr_are_never_quoted(token: str) -> None:
    diagnosis = diagnose_startup_failure(
        f"unknown model architecture: '{token}'", backend=BACKEND_LLAMA
    )
    assert diagnosis.reason == "this llama-server build does not support this model's architecture"
    if token:
        assert token not in diagnosis.message("m")


def test_message_names_model_reason_and_hint() -> None:
    diagnosis = StartupDiagnosis("a reason", "Do this.")
    assert diagnosis.message("qwen") == "Model 'qwen' failed to start: a reason. Do this."


def test_hints_name_the_model_instead_of_a_placeholder() -> None:
    diagnosis = diagnose_startup_failure("out of memory", backend=BACKEND_LLAMA)
    message = diagnosis.message("unsloth/qwen:Q4_K_M")
    assert "drove models config unsloth/qwen:Q4_K_M ctx_size" in message
    assert "{model}" not in message and "<model>" not in message


def test_errors_keep_their_builtin_types_and_diagnosis() -> None:
    diagnosis = StartupDiagnosis("r", "h")
    timeout = BackendStartupTimeout("slow", diagnosis=diagnosis)
    assert isinstance(timeout, TimeoutError) and isinstance(timeout, RuntimeError)
    assert timeout.diagnosis is diagnosis and str(timeout) == "slow"
    assert BackendStartupError("exited").diagnosis is None
