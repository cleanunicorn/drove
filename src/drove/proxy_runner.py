"""Run the opt-in Go streaming proxy in front of the Python control plane."""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import signal
import tempfile
from collections.abc import Callable
from pathlib import Path

import uvicorn

from drove.config import Config
from drove.proxy import create_app
from drove.proxy_binary import resolve_proxy_binary

logger = logging.getLogger(__name__)

CONTROL_TOKEN_ENV = "DROVE_PROXY_CONTROL_TOKEN"


class _NoSignalServer(uvicorn.Server):
    """Uvicorn server whose signal handling is owned by the Go proxy coordinator."""

    def install_signal_handlers(self) -> None:
        return


def format_listen_addr(host: str, port: int) -> str:
    """Format host:port for Go's net.Listen, bracketing bare IPv6 literals."""
    if ":" in host and not (host.startswith("[") and host.endswith("]")):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


async def serve_with_go_proxy(
    config: Config,
    *,
    config_path: Path | None = None,
    proxy_bin: Path | None = None,
    ready_event: asyncio.Event | None = None,
    bound_addr_out: list[str] | None = None,
    stop_event: asyncio.Event | None = None,
    on_ready: Callable[[str], None] | None = None,
) -> None:
    """Start Python's private UDS control plane and spawn Go's drove-proxy in front of it.

    Python keeps sole ownership of ServerManager, stats, config hot-reload, and
    observe writes. If drove-proxy exits unexpectedly, all active claims are
    released before uvicorn shuts down.
    """
    binary = proxy_bin or resolve_proxy_binary()
    token = secrets.token_hex(32)
    app = create_app(config, config_path=config_path, control_token=token)

    with tempfile.TemporaryDirectory(prefix="drove-ctrl-") as tmp_dir:
        os.chmod(tmp_dir, 0o700)
        sock_path = Path(tmp_dir) / "control.sock"

        uv_config = uvicorn.Config(
            app,
            uds=str(sock_path),
            log_level="warning",
        )
        uv_server = _NoSignalServer(uv_config)
        uv_task = asyncio.create_task(uv_server.serve(), name="drove-control-uvicorn")

        try:
            # Wait for the UDS control server to start listening.
            for _ in range(200):
                if uv_server.started:
                    break
                if uv_task.done():
                    await uv_task
                    raise RuntimeError("Python control plane exited before starting.")
                await asyncio.sleep(0.02)
            if not uv_server.started:
                raise RuntimeError("Timed out waiting for Python control plane to start.")

            if sock_path.exists():
                os.chmod(sock_path, 0o600)

            listen_addr = format_listen_addr(config.listen_host, config.listen_port)
            child_env = dict(os.environ, **{CONTROL_TOKEN_ENV: token})

            read_fd, write_fd = os.pipe()
            read_fd_owned = True
            proc: asyncio.subprocess.Process | None = None
            try:
                try:
                    proc = await asyncio.create_subprocess_exec(
                        str(binary),
                        "--listen",
                        listen_addr,
                        "--control-socket",
                        str(sock_path),
                        "--ready-fd",
                        str(write_fd),
                        env=child_env,
                        pass_fds=(write_fd,),
                    )
                finally:
                    os.close(write_fd)

                read_fd_owned = False
                bound = await _read_ready_addr(read_fd, proc)
            except BaseException:
                if read_fd_owned:
                    os.close(read_fd)
                if proc is not None and proc.returncode is None:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
                    except TimeoutError:
                        proc.kill()
                        await proc.wait()
                raise

            if bound_addr_out is not None:
                bound_addr_out.append(bound)
            if on_ready is not None:
                on_ready(bound)
            if ready_event is not None:
                ready_event.set()

            shutdown_ev = stop_event or asyncio.Event()
            loop = asyncio.get_running_loop()
            installed_signals: list[signal.Signals] = []
            if stop_event is None:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    try:
                        loop.add_signal_handler(sig, shutdown_ev.set)
                        installed_signals.append(sig)
                    except OSError, NotImplementedError:
                        pass

            wait_proc = asyncio.create_task(proc.wait(), name="drove-proxy-wait")
            wait_stop = asyncio.create_task(shutdown_ev.wait(), name="drove-proxy-stop")
            try:
                done, _pending = await asyncio.wait(
                    {wait_proc, wait_stop, uv_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if wait_proc in done and not shutdown_ev.is_set():
                    rc = wait_proc.result()
                    logger.error("drove-proxy exited unexpectedly (code=%s)", rc)
            finally:
                for sig in installed_signals:
                    loop.remove_signal_handler(sig)
                wait_stop.cancel()
                if proc.returncode is None:
                    proc.terminate()
                    try:
                        await asyncio.wait_for(asyncio.shield(wait_proc), timeout=15.0)
                    except TimeoutError:
                        proc.kill()
                        await wait_proc
                else:
                    wait_proc.cancel()
                await asyncio.gather(wait_stop, wait_proc, return_exceptions=True)
        finally:
            proxy_control = getattr(app.state, "proxy_control", None)
            if proxy_control is not None:
                proxy_control.release_all(app.state.manager, app.state.stats)
            uv_server.should_exit = True
            if not uv_task.done():
                await uv_task


async def _read_ready_addr(read_fd: int, proc: asyncio.subprocess.Process) -> str:
    """Read the bound address written by drove-proxy to --ready-fd."""
    loop = asyncio.get_running_loop()

    def _read_all() -> bytes:
        try:
            chunks: list[bytes] = []
            while True:
                data = os.read(read_fd, 256)
                if not data:
                    break
                chunks.append(data)
            return b"".join(chunks)
        finally:
            os.close(read_fd)

    raw = await loop.run_in_executor(None, _read_all)
    addr = raw.decode("utf-8", errors="replace").strip()
    if not addr:
        rc = await proc.wait()
        raise RuntimeError(f"drove-proxy failed to start (exit code {rc}).")
    return addr


def run_go_proxy_server(
    config: Config,
    *,
    config_path: Path | None = None,
    proxy_bin: Path | None = None,
    on_ready: Callable[[str], None] | None = None,
) -> None:
    """Synchronous entry point used by ``drove server`` when Go proxy is selected."""
    asyncio.run(
        serve_with_go_proxy(
            config,
            config_path=config_path,
            proxy_bin=proxy_bin,
            on_ready=on_ready,
        )
    )
