"""Backend startup failures become safe, actionable client messages."""

from __future__ import annotations

import pytest

from drove.startup_errors import (
    LOG_HINT,
    BackendStartupError,
    BackendStartupTimeout,
    StartupDiagnosis,
    diagnose_startup_failure,
)

_CASES = [
    pytest.param(
        "ModuleNotFoundError: No module named 'mlx_lm.models.qwen4_moe'\n"
        "ValueError: Model type qwen4_moe not supported.",
        "the installed mlx-lm does not support model type 'qwen4_moe'",
        "make install",
        id="mlx-model-type",
    ),
    pytest.param(
        "llama_model_load: error loading model: error loading model architecture: "
        "unknown model architecture: 'qwen4exp'\nllama_load_model_from_file: failed to load",
        "this llama-server build does not support architecture 'qwen4exp'",
        "Update llama.cpp",
        id="llama-architecture",
    ),
    pytest.param(
        "error: invalid argument: --n-parallel",
        "llama-server rejected the argument '--n-parallel'",
        "extra_args",
        id="llama-flag",
    ),
    pytest.param(
        "RuntimeError: The 'mlx-lm' package is required for MLX models on Apple Silicon.",
        "mlx-lm is not installed",
        "make install",
        id="mlx-missing",
    ),
    pytest.param(
        "ModuleNotFoundError: No module named 'onnx_asr'",
        "the speech-to-text extra is not installed",
        "make install",
        id="asr-missing",
    ),
    pytest.param(
        "error: the qwen engine needs the sox system package (e.g. sudo apt install sox)",
        "needs sox",
        "Install the sox",
        id="sox",
    ),
    pytest.param(
        "ggml_metal_buffer_init: error: failed to allocate buffer, size = 20480.00 MiB",
        "ran out of memory",
        "ctx_size",
        id="llama-oom",
    ),
    pytest.param(
        "[METAL] Command buffer execution failed: Insufficient Memory",
        "ran out of memory",
        "smaller quantization",
        id="mlx-oom",
    ),
    pytest.param(
        "gguf_init_from_file_impl: invalid magic characters: 'abcd', expected 'GGUF'",
        "could not be read",
        "drove models delete",
        id="corrupt-gguf",
    ),
]


@pytest.mark.parametrize(("stderr", "reason", "hint"), _CASES)
def test_known_failures_name_the_cause_and_next_step(stderr: str, reason: str, hint: str) -> None:
    diagnosis = diagnose_startup_failure(stderr)
    assert reason in diagnosis.reason
    assert hint in diagnosis.hint


def test_unrecognized_exit_points_to_doctor_and_log() -> None:
    diagnosis = diagnose_startup_failure("Segmentation fault: 11")
    assert diagnosis == StartupDiagnosis("the backend exited during startup", LOG_HINT)
    assert "Segmentation" not in diagnosis.message("m")


def test_timeout_suggests_raising_the_limit() -> None:
    diagnosis = diagnose_startup_failure("loading tensors...", timeout=120.0)
    assert diagnosis.reason == "it did not become ready within 120s"
    assert "drove config startup_timeout_seconds" in diagnosis.hint


def test_a_known_cause_wins_over_a_timeout() -> None:
    diagnosis = diagnose_startup_failure("cudaMalloc failed: out of memory", timeout=30.0)
    assert "ran out of memory" in diagnosis.reason


@pytest.mark.parametrize(
    "token",
    ["/Users/someone/secret", "a b", "x" * 80, "<script>", ""],
)
def test_unsafe_values_from_stderr_are_never_quoted(token: str) -> None:
    diagnosis = diagnose_startup_failure(f"unknown model architecture: '{token}'")
    assert diagnosis.reason == "this llama-server build does not support this model's architecture"
    if token:
        assert token not in diagnosis.message("m")


def test_message_names_model_reason_and_hint() -> None:
    diagnosis = StartupDiagnosis("a reason", "Do this.")
    assert diagnosis.message("qwen") == "Model 'qwen' failed to start: a reason. Do this."


def test_errors_keep_their_builtin_types_and_diagnosis() -> None:
    diagnosis = StartupDiagnosis("r", "h")
    timeout = BackendStartupTimeout("slow", diagnosis=diagnosis)
    assert isinstance(timeout, TimeoutError) and isinstance(timeout, RuntimeError)
    assert timeout.diagnosis is diagnosis and str(timeout) == "slow"
    assert BackendStartupError("exited").diagnosis is None
