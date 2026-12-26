"""Manage immutable llama.cpp builds independently of Drove releases."""

from __future__ import annotations

import subprocess
import tarfile
from pathlib import Path
from typing import Annotated, Any

import click
import typer
from typer.core import TyperGroup

from drove.cli.output import console, error, table
from drove.hardware import detect_hardware
from drove.runtime_build import (
    UPSTREAM,
    auto_backend,
    install,
    recommended,
    resolve_ref,
    upgrade,
)
from drove.runtimes import Backend, Channel, Recipe, RuntimeStore, check_name, diagnostic_binary

RUNTIME_ERRORS = (
    ValueError,
    OSError,
    subprocess.SubprocessError,
    tarfile.TarError,
)


def _is_runtime_error(exc: BaseException) -> bool:
    if isinstance(exc, RUNTIME_ERRORS):
        return True
    # Avoid importing httpx at module load just to catch its error hierarchy.
    import httpx

    return isinstance(exc, httpx.HTTPError)


class RuntimeGroup(TyperGroup):
    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except Exception as exc:
            if not _is_runtime_error(exc):
                raise
            error(str(exc))
            raise typer.Exit(1) from None


runtime_app = typer.Typer(
    cls=RuntimeGroup,
    no_args_is_help=True,
    help="Install, build, update and roll back private llama.cpp runtimes.",
)


def store_for(ctx: typer.Context) -> RuntimeStore:
    return RuntimeStore(ctx.obj["config"].runtimes_dir)


@runtime_app.command("list")
def list_runtimes(ctx: typer.Context) -> None:
    """List installed builds, including rollback targets and inactive versions."""
    store = store_for(ctx)
    state = store.read()
    rows = table("PROFILE", "BUILD", "BACKEND", "COMMIT", "STATUS")
    for key in store.keys():
        try:
            manifest = store.manifest(key)
        except ValueError, OSError:
            rows.add_row("?", key, "-", "-", "invalid manifest")
            continue
        item = state.get(manifest.profile)
        status = "cached"
        if item and key == item.active:
            status = "active " + ("pinned" if item.pinned else item.channel)
        elif item and key == item.previous:
            status = "rollback"
        rows.add_row(
            manifest.profile, key, manifest.recipe.backend, manifest.recipe.commit[:12], status
        )
    console().print(rows)


@runtime_app.command()
def doctor(ctx: typer.Context) -> None:
    """Verify installed file hashes, platform, executable and GPU visibility."""
    store = store_for(ctx)
    keys = set(store.keys())
    for item in store.read().values():
        keys.add(item.active)
        if item.previous:
            keys.add(item.previous)
    if not keys:
        typer.echo("No managed builds installed.")
    failed = False
    for key in sorted(keys):
        try:
            entry = store.verify(key)
            typer.echo(f"{key} OK {entry.version}")
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            error(f"{key}: {exc}")
            failed = True
    if failed:
        raise typer.Exit(1)


@runtime_app.command("install")
@runtime_app.command("build")
def provision(
    ctx: typer.Context,
    profile: Annotated[str, typer.Argument()] = "default",
    backend: Annotated[
        Backend | None, typer.Option(help="Hardware backend (auto-detected if omitted).")
    ] = None,
    ref: Annotated[
        str | None, typer.Option(help="Full commit SHA, bNNNN, latest or nightly.")
    ] = None,
    define: Annotated[
        list[str] | None, typer.Option(help="Trusted CMake KEY=VALUE. Repeatable.")
    ] = None,
    source: Annotated[Path | None, typer.Option(help="Local llama.cpp git checkout.")] = None,
    recipe: Annotated[
        Path | None, typer.Option(help="Trusted JSON recipe with pinned commit.")
    ] = None,
    channel: Channel | None = None,
    with_head: Annotated[
        bool, typer.Option(help="Install pinned Clef Python code with uv.")
    ] = False,
    jobs: int = 4,
    offline: bool = False,
    dry_run: bool = False,
) -> None:
    """Install a verified archive or compile a pinned build. Use profile clef for Clef-2."""
    store = store_for(ctx)
    check_name(profile)
    if channel == "recommended" and (ref or define or recipe):
        raise ValueError("Put custom recommendations in recipes/<profile>.json or use manual")
    if channel in ("latest", "nightly"):
        if recipe or ref or profile == "clef":
            raise ValueError("Tracking latest/nightly requires an unpatched, unpinned source")
        ref = channel
    if recipe and (ref or define or backend):
        raise ValueError("Use either --recipe or build options")
    if recipe:
        plan = Recipe.model_validate_json(recipe.read_bytes())
    else:
        config = ctx.obj["config"]
        # A first managed install has no binary yet. A system server can still list devices.
        selected = backend or auto_backend(
            detect_hardware(diagnostic_binary(config) or config.llama_server_bin)
        )
        plan = recommended(store, profile, selected)
        if plan.archive and (ref or define or backend):
            raise ValueError("Cannot override compiler settings for a prebuilt archive")
        if backend and plan.from_catalog and backend != plan.backend:
            raise ValueError(
                "Backend differs from the catalog. Edit the recipe or use a new profile."
            )
        if ref:
            if offline and not source and len(ref) != 40:
                raise ValueError("Offline ref resolution requires a SHA or local --source")
            plan.commit = resolve_ref(ref, str(source.resolve()) if source else UPSTREAM)
        if define:
            plan.flags = define
    if (profile == "clef") != plan.clef and profile in ("default", "clef"):
        raise ValueError("Recipe incompatible with reserved profile")
    if channel is None:
        channel = "manual" if ref or define or recipe else "recommended"
    if channel in ("latest", "nightly") and (plan.archive or plan.clef):
        raise ValueError("Use manual or recommended for patched and prebuilt runtimes")
    if with_head and not plan.clef:
        raise ValueError("--with-head requires a Clef profile")
    typer.echo(f"{profile}: {plan.backend} {plan.commit} ({channel})")
    if dry_run:
        typer.echo(plan.model_dump_json(indent=2))
        return
    key = install(
        store,
        profile,
        plan,
        source=source,
        jobs=jobs,
        offline=offline,
        channel=channel,
        with_head=with_head,
    )
    if plan.clef and not with_head:
        typer.echo("Clef also requires clef2 on PATH or installation with --with-head.")
    typer.echo(f"Active {profile}: {key}")


def update_profiles(
    store: RuntimeStore,
    profile: str | None,
    dry_run: bool,
    offline: bool,
    jobs: int,
    source: Path | None,
    rebuild: bool = False,
) -> None:
    state = store.read()
    if profile and profile not in state:
        raise ValueError(f"Unknown profile: {profile}")
    if not state:
        typer.echo("No installed profiles.")
    failed = False
    for name, item in sorted(state.items()):
        if profile and profile != name:
            continue
        if item.pinned or (item.channel == "manual" and not rebuild):
            if rebuild:
                raise ValueError(f"Unpin {name} before rebuilding")
            typer.echo(f"{name}: skipped ({'pinned' if item.pinned else 'manual'})")
            continue
        try:
            current = store.manifest(item.active).recipe
            if not rebuild and offline and not source and item.channel in ("latest", "nightly"):
                raise ValueError(f"{name}: cannot check {item.channel} offline")
            if rebuild and current.archive:
                raise ValueError("Rebuilding requires a source recipe")
            plan = (
                current
                if rebuild
                else upgrade(
                    store,
                    name,
                    current,
                    item.channel,
                    str(source.resolve()) if source else UPSTREAM,
                )
            )
            if not rebuild and current == plan:
                typer.echo(f"{name}: current ({item.active})")
                continue
            action = "install archive" if plan.archive else "compile"
            typer.echo(
                f"{name}: {action} {plan.backend} {current.commit[:12]} -> {plan.commit[:12]}"
            )
            if not dry_run:
                key = install(
                    store,
                    name,
                    plan,
                    jobs=jobs,
                    offline=offline,
                    force=rebuild,
                    expected=item.active,
                    source=source,
                )
                typer.echo(f"Active {name}: {key}")
        except RUNTIME_ERRORS as exc:
            error(f"{name}: {exc}")
            failed = True
    if failed:
        raise typer.Exit(1)


@runtime_app.command()
def update(
    ctx: typer.Context,
    profile: Annotated[str | None, typer.Argument()] = None,
    dry_run: bool = False,
    offline: bool = False,
    source: Path | None = typer.Option(None, exists=True, file_okay=False),
    jobs: int = 4,
) -> None:
    """Update one or all profiles. Keep manual and pinned profiles unchanged."""
    update_profiles(store_for(ctx), profile, dry_run, offline, jobs, source)


@runtime_app.command()
def outdated(
    ctx: typer.Context,
    profile: Annotated[str | None, typer.Argument()] = None,
    offline: bool = False,
    source: Path | None = typer.Option(None, exists=True, file_okay=False),
) -> None:
    """Preview updates without downloading or installing builds."""
    update_profiles(store_for(ctx), profile, True, offline, 4, source)


@runtime_app.command()
def rebuild(
    ctx: typer.Context,
    profile: Annotated[str, typer.Argument()] = "default",
    jobs: int = 4,
    offline: bool = False,
    source: Path | None = typer.Option(None, exists=True, file_okay=False),
    dry_run: bool = False,
) -> None:
    """Recompile the active source recipe even on a cache hit."""
    update_profiles(store_for(ctx), profile, dry_run, offline, jobs, source, rebuild=True)


@runtime_app.command()
def rollback(ctx: typer.Context, profile: Annotated[str, typer.Argument()] = "default") -> None:
    """Swap the active and previous build after verifying the rollback target."""
    typer.echo(store_for(ctx).switch(profile, "rollback"))


@runtime_app.command()
def pin(
    ctx: typer.Context,
    profile: Annotated[str, typer.Argument()] = "default",
    build_id: Annotated[str | None, typer.Argument()] = None,
) -> None:
    """Freeze a profile at its current build or an installed build ID."""
    typer.echo(store_for(ctx).switch(profile, "pin", build_id))


@runtime_app.command()
def unpin(ctx: typer.Context, profile: Annotated[str, typer.Argument()] = "default") -> None:
    """Resume updates without changing the active build."""
    typer.echo(store_for(ctx).switch(profile, "unpin"))


@runtime_app.command()
def gc(ctx: typer.Context, apply: bool = False) -> None:
    """Preview unused builds. Pass --apply to delete them."""
    for key in store_for(ctx).collect(apply=apply):
        typer.echo(f"{'Removed' if apply else 'Would remove'} {key}")


@runtime_app.command()
def remove(ctx: typer.Context, build_id: str) -> None:
    """Delete an inactive build by ID, preserving rollback and live builds."""
    store_for(ctx).collect(apply=True, key=build_id)
    typer.echo(f"Removed {build_id}")
