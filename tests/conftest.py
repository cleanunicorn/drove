"""Shared test setup."""

import socket
from typing import Any

import pytest

from drove.agent_loop import AgentLoop


@pytest.fixture(autouse=True)
def _offline_context_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the chat's startup context-size lookup off the network; meter tests override it."""

    async def unknown(base_url: str, api_key: str | None, model: str) -> None:
        return None

    monkeypatch.setattr("drove.tui.fetch_context_length", unknown)
    monkeypatch.setattr("drove.headless.fetch_context_length", unknown)
    # AgentLoop (chat, headless and subagents) binds the lookup as a default at import.
    monkeypatch.setitem(AgentLoop.__init__.__kwdefaults__, "context_size", unknown)

    async def not_reported(base_url: str, api_key: str | None, model: str) -> None:
        return None

    # Turn start asks whether the model is loaded (cold start); a real drove may be on :8080.
    monkeypatch.setattr("drove.tui.fetch_model_loaded", not_reported)

    async def no_update(*args: object, **kwargs: object) -> None:
        return None

    # Keep chat startup off GitHub; update-check tests override this fixture.
    monkeypatch.setattr("drove.tui.check_for_update", no_update)


@pytest.fixture(autouse=True)
def _resend_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not wait before sending a request again, nor for a server that is not there."""
    monkeypatch.setattr("drove.resend.RESEND_DELAY_SECONDS", 0.0)
    monkeypatch.setattr("drove.resend.RECONNECT_SECONDS", 0.0)


@pytest.fixture(autouse=True)
def _no_real_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse drove's default port, where a developer's own server may be running a chat."""
    connect = socket.socket.connect

    def guarded(self: socket.socket, address: Any) -> None:
        if isinstance(address, tuple) and address[1] == 8080:
            raise ConnectionRefusedError("tests must not reach the real server on port 8080")
        connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)


@pytest.fixture(autouse=True)
def _config_in_tmp(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """No test reads the real config file: its saved tool approvals would leak into chat tests."""
    from drove.config import Config

    config = tmp_path_factory.mktemp("config") / "config.toml"
    # Tests that fake a terminal exercise the Textual screens unless they opt into Go.
    monkeypatch.setenv("DROVE_OBSERVE_IMPL", "python")
    monkeypatch.setenv("DROVE_PICKER_IMPL", "python")
    monkeypatch.setenv("DROVE_CONFIG", str(config))
    # Starting a server prunes this directory, and the default one holds real saved prompts.
    monkeypatch.setenv("DROVE_PROMPT_CACHE_DIR", str(config.parent / "prompt-cache"))
    monkeypatch.setitem(Config.model_config, "toml_file", str(config))


@pytest.fixture(autouse=True)
def _neutral_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests independent of the host: no nvidia-smi/sysctl probes, no auto-tuning.

    Tests that exercise detection or tuning pass a HardwareProfile explicitly or
    patch the call site they need.
    """
    from drove.hardware import HardwareProfile

    def neutral(llama_server_bin: str = "llama-server") -> HardwareProfile:
        return HardwareProfile(os_name="Unknown", arch="unknown", total_memory_bytes=0)

    for target in (
        "drove.hardware.detect_hardware",
        "drove.server_manager.detect_hardware",
        "drove.cli.main.detect_hardware",
        "drove.cli.doctor.detect_hardware",
        "drove.cli.models.detect_hardware",
    ):
        monkeypatch.setattr(target, neutral)


@pytest.fixture(autouse=True)
def _inline_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run Hub transfers in-process so tests can patch ``hf_hub_download``.

    Production transfers run in a supervised worker process
    (drove.transfer_supervisor); tests of that supervision use it directly.
    """
    from collections.abc import Callable, Iterator
    from contextlib import contextmanager

    from drove import downloader

    def fetch(
        repo_id: str,
        filename: str,
        local_dir: str,
        report: Callable[[float, float, bool], None],
        on_retry: Callable[[BaseException], None],
    ) -> str:
        adapter = downloader._progress_adapter(report)
        return downloader._hub_transfer(repo_id, filename, local_dir, adapter)

    @contextmanager
    def fetcher() -> Iterator[downloader.Fetch]:
        yield fetch

    monkeypatch.setattr(downloader, "_fetcher", fetcher)
