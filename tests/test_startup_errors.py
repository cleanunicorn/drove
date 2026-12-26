"""Backend startup failures become safe, actionable client messages."""

from __future__ import annotations

import pytest

from drove.startup_errors import (
    LOG_HINT,
    BackendStartupError,
    BackendStartupTimeout,
    StartupDiagnosis,
    diagnose_startup_failure,
    lost_backend_message,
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
        "unknown projector type: new-projector\nunknown model architecture: 'new_arch'",
        "does not support architecture 'new_arch'",
        "Update llama.cpp",
        id="llama-architecture-and-projector",
    ),
    pytest.param(
        "mtmd_get_memory_usage: error: load_hparams: unknown projector type: muse-glimmer-1.5\n"
        "srv load_model: [mtmd] failed to get memory usage of mmproj\n"
        "srv load_model: failed to load multimodal model, '/private/mmproj.gguf'",
        "this llama-server build does not support projector type 'muse-glimmer-1.5'",
        "Update llama.cpp",
        id="llama-projector",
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
        "Move damaged files out of the model directory, then download the model again",
        id="corrupt-gguf",
    ),
    pytest.param(
        "safetensors_rust.SafetensorError: Error while deserializing header: HeaderTooLarge",
        "could not be read",
        "Move damaged files out of the model directory, then download the model again",
        id="corrupt-safetensors",
    ),
    pytest.param(
        "Traceback (most recent call last):\nMemoryError",
        "ran out of memory",
        "ctx_size",
        id="python-memoryerror",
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
    assert "'drove config startup_timeout_seconds 1800'" in diagnosis.hint


@pytest.mark.parametrize(("timeout", "suggested"), [(1800.0, 3600), (2500.5, 5001)])
def test_timeout_suggestion_is_always_above_the_current_limit(
    timeout: float, suggested: int
) -> None:
    diagnosis = diagnose_startup_failure("", timeout=timeout)
    assert f"'drove config startup_timeout_seconds {suggested}'" in diagnosis.hint


def test_unreadable_gguf_path_is_not_called_corrupt() -> None:
    """An open or permission failure must not advise deleting the model."""
    stderr = "gguf_init_from_file: failed to open GGUF file 'model.gguf' (Permission denied)"
    diagnosis = diagnose_startup_failure(stderr)
    assert diagnosis.reason == "the backend exited during startup"
    assert "delete" not in diagnosis.message("m")


def test_corrupt_companion_does_not_prompt_deleting_primary_model() -> None:
    stderr = (
        "gguf_init_from_file_impl: invalid magic characters\n"
        "srv load_model: failed to load multimodal model, '/private/another/mmproj.gguf'"
    )
    message = diagnose_startup_failure(stderr).message("primary")
    assert "companion files" in message
    assert "delete" not in message.lower()
    assert "/private" not in message


def test_projector_client_messages_do_not_change_the_clients_model_store() -> None:
    failure = diagnose_startup_failure("unknown projector type: muse-glimmer-1.5")
    for message in (failure.message("org/vision"), lost_backend_message("org/vision", failure)):
        assert "org/vision" in message
        assert "muse-glimmer-1.5" in message
        assert "on the server" in message
        assert "mmproj" in message
        assert "drove models config" not in message


def test_unknown_architecture_hint_applies_to_managed_runtimes() -> None:
    failure = diagnose_startup_failure("unknown model architecture: 'new_arch'")
    assert "runtime selected for this model" in failure.hint
    assert "drove config llama_server_bin" not in failure.hint


@pytest.mark.parametrize(
    "stderr",
    [
        "error: invalid argument: --bogus",
        "cudaMalloc failed: out of memory",
        "invalid magic characters",
    ],
)
def test_hints_name_the_model_instead_of_a_placeholder(stderr: str) -> None:
    message = diagnose_startup_failure(stderr).message("org/qwen")
    assert "<model>" not in message
    assert "'drove models " in message and " org/qwen" in message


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
    projector = diagnose_startup_failure(f"unknown projector type: {token}\nprivate output")
    assert projector.reason.endswith("does not support this model's projector type")


def test_a_rejected_value_is_not_quoted_only_flags_are() -> None:
    diagnosis = diagnose_startup_failure("error: invalid argument: hf_SECRETTOKEN123")
    assert diagnosis.reason == "llama-server rejected one of its arguments"
    assert "hf_SECRETTOKEN123" not in diagnosis.message("m")


def test_a_missing_mlx_submodule_is_not_reported_as_missing_mlx_lm() -> None:
    stderr = "ModuleNotFoundError: No module named 'mlx_lm.models.qwen4_moe'"
    assert diagnose_startup_failure(stderr).reason == "the backend exited during startup"


def test_message_names_model_reason_and_hint() -> None:
    diagnosis = StartupDiagnosis("a reason", "Do this.")
    assert diagnosis.message("qwen") == "Model 'qwen' failed to start: a reason. Do this."


def test_recovery_commands_preserve_literal_model_and_config_names() -> None:
    diagnosis = StartupDiagnosis("a reason", "  drove models config <model> runtime managed")
    command = "drove --config '/tmp/<model> config'"
    assert diagnosis.for_model("drove", drove_command=command).hint == (
        f"  {command} models config drove runtime managed"
    )


def test_errors_keep_their_builtin_types_and_diagnosis() -> None:
    diagnosis = StartupDiagnosis("r", "h")
    timeout = BackendStartupTimeout("slow", diagnosis=diagnosis)
    assert isinstance(timeout, TimeoutError) and isinstance(timeout, RuntimeError)
    assert timeout.diagnosis is diagnosis and str(timeout) == "slow"
    assert BackendStartupError("exited").diagnosis is None
