#!/usr/bin/env bash
# install.sh — Install drove and run an interactive first-time setup wizard.
#
# Usage:
#   ./install.sh                     # from a checkout: install + run setup wizard
#   ./install.sh --no-wizard         # install drove only (non-interactive)
#   ./install.sh --wizard-only       # run the setup wizard using an existing install
#   curl -LsSf https://raw.githubusercontent.com/cleanunicorn/drove/main/install.sh | bash
#                                    # clone and install the latest release
#
# Everything runs from main(), called on the last line: with `curl ... | bash`
# the shell has then read the whole script before running any of it, so a
# truncated download runs nothing and no child process can read the rest of
# the script from stdin.

set -euo pipefail

REPO_URL="${DROVE_REPO_URL:-https://github.com/cleanunicorn/drove.git}"
REPO_DIR="${DROVE_REPO_DIR:-$HOME/.local/share/drove/repo}"
REPO_REF=""
MAKE_BIN="${MAKE_BIN:-make}"

RUN_INSTALL=1
RUN_WIZARD=1

usage() {
    cat <<'EOF'
drove installer & setup wizard

Usage:
  ./install.sh [options]

Options:
  --no-wizard, --non-interactive   Install drove and exit without interactive prompts
  --wizard-only                    Skip installation and run only the setup wizard
  --repo-dir <dir>                 Checkout path when run outside a git clone
                                   (default: ~/.local/share/drove/repo)
  --ref <ref>                      Branch, tag or commit to install when run outside
                                   a git clone (default: latest release). Stop if
                                   the requested revision cannot be installed.
  -h, --help                       Show this help message
EOF
}

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --no-wizard|--non-interactive)
                RUN_WIZARD=0
                shift
                ;;
            --wizard-only)
                RUN_INSTALL=0
                shift
                ;;
            --repo-dir)
                if [ $# -lt 2 ] || [ -z "$2" ]; then
                    echo "[drove] error: --repo-dir requires a directory argument" >&2
                    exit 1
                fi
                REPO_DIR="$2"
                shift 2
                ;;
            --ref)
                if [ $# -lt 2 ] || [ -z "$2" ]; then
                    echo "[drove] error: --ref requires a branch, tag or commit" >&2
                    exit 1
                fi
                REPO_REF="$2"
                shift 2
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                echo "[drove] error: unknown option '$1' (try --help)" >&2
                exit 1
                ;;
        esac
    done
    if [ "$RUN_INSTALL" -eq 0 ] && [ "$RUN_WIZARD" -eq 0 ]; then
        echo "[drove] error: --wizard-only and --no-wizard together leave nothing to do" >&2
        exit 1
    fi
}

# ── Formatting helpers ─────────────────────────────────────────────────────────

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    BOLD=$'\033[1m'
    DIM=$'\033[2m'
    GREEN=$'\033[32m'
    YELLOW=$'\033[33m'
    CYAN=$'\033[36m'
    RED=$'\033[31m'
    RESET=$'\033[0m'
else
    BOLD=""
    DIM=""
    GREEN=""
    YELLOW=""
    CYAN=""
    RED=""
    RESET=""
fi

info()    { printf "%s[drove]%s %s\n" "$CYAN" "$RESET" "$*"; }
ok()      { printf "%s  ✓%s %s\n" "$GREEN" "$RESET" "$*"; }
warn()    { printf "%s[drove] warning:%s %s\n" "$YELLOW" "$RESET" "$*" >&2; }
err()     { printf "%s[drove] error:%s %s\n" "$RED" "$RESET" "$*" >&2; }
step()    { printf "\n%s── %s ──%s\n" "$BOLD" "$*" "$RESET"; }

# ── OS & interactive input detection ───────────────────────────────────────────

OS_NAME=""
IS_APPLE_SILICON=0
TTY_IN=""

detect_environment() {
    OS_NAME="$(uname -s)"
    local arch_name
    arch_name="$(uname -m)"

    case "$OS_NAME" in
        Linux|Darwin) ;;
        *)
            err "unsupported OS '$OS_NAME' — only Linux and macOS are supported."
            exit 1
            ;;
    esac

    if [ "$OS_NAME" = "Darwin" ] && { [ "$arch_name" = "arm64" ] || [ "$arch_name" = "aarch64" ]; }; then
        IS_APPLE_SILICON=1
    fi

    # Where interactive answers come from: the terminal (also under `curl ... | bash`,
    # via /dev/tty), or a file of answers from a test harness via DROVE_TTY.
    if [ "${DROVE_TTY:-}" = "none" ]; then
        TTY_IN=""
    elif [ -n "${DROVE_TTY:-}" ]; then
        TTY_IN="$DROVE_TTY"
    elif [ -t 0 ]; then
        TTY_IN="/dev/stdin"
    elif ( exec < /dev/tty ) 2>/dev/null; then
        TTY_IN="/dev/tty"
    fi
}

prompt_line() {
    local prompt_text="$1"
    local default_val="${2:-}"
    local reply=""
    printf "%s" "$prompt_text" >&2
    if ! IFS= read -r -u 3 reply; then
        reply=""
    fi
    if [ -z "$reply" ]; then
        printf "%s" "$default_val"
    else
        printf "%s" "$reply"
    fi
}

prompt_yn() {
    local question="$1"
    local default_ans="${2:-Y}"
    local hint="[Y/n]"
    if [ "$default_ans" = "N" ] || [ "$default_ans" = "n" ]; then
        hint="[y/N]"
    fi
    while true; do
        local ans
        ans="$(prompt_line "  $question $hint " "$default_ans")"
        case "$ans" in
            [Yy]|[Yy][Ee][Ss]) return 0 ;;
            [Nn]|[Nn][Oo])     return 1 ;;
            *) warn "Please answer y or n." ;;
        esac
    done
}

# prompt_choice PROMPT MAX DEFAULT — ask until the answer is a number in 1..MAX.
prompt_choice() {
    local prompt_text="$1"
    local max="$2"
    local default_val="$3"
    while true; do
        local ans
        ans="$(prompt_line "$prompt_text" "$default_val")"
        case "$ans" in
            ''|*[!0-9]*) ;;
            *)
                if [ "${#ans}" -le 3 ] && [ "$((10#$ans))" -ge 1 ] && [ "$((10#$ans))" -le "$max" ]; then
                    printf "%d" "$((10#$ans))"
                    return 0
                fi
                ;;
        esac
        warn "Please enter a number from 1 to $max."
    done
}

# ── Locate or clone repository ─────────────────────────────────────────────────

WORK_REPO=""

# Print the latest published release tag of a GitHub repository URL, or nothing if
# it has no releases or is hosted elsewhere. Fails if GitHub cannot be reached.
# A tag alone is not enough: it exists before its prebuilt binaries do.
latest_release() {
    local slug="" page tag
    case "$1" in
        https://github.com/*) slug="${1#https://github.com/}" ;;
        ssh://git@github.com/*) slug="${1#ssh://git@github.com/}" ;;
        git@github.com:*) slug="${1#git@github.com:}" ;;
        *) return 0 ;;
    esac
    slug="${slug%/}"
    slug="${slug%.git}"
    # GitHub redirects this page to the release, without the API's rate limit.
    page="$(curl -LsSf --max-time 20 -o /dev/null -w '%{url_effective}' \
        "https://github.com/$slug/releases/latest")" || return 1
    case "$page" in
        */releases/tag/*) tag="${page##*/releases/tag/}" ;;
        */releases|*/releases/) return 0 ;;
        *) return 1 ;;
    esac
    case "$tag" in
        ''|-*|*[!A-Za-z0-9._-]*) return 1 ;;
    esac
    printf "%s" "$tag"
}

# Choose what to install from the repository at $1, unless --ref already did.
select_ref() {
    if [ -n "$REPO_REF" ]; then
        # A fetch option or refspec could select other commits or write local refs.
        if [[ "$REPO_REF" == +* ]] || ! git check-ref-format --allow-onelevel "$REPO_REF"; then
            err "Invalid --ref '$REPO_REF'. Provide a branch, tag or commit."
            exit 1
        fi
        return 0
    fi
    if ! REPO_REF="$(latest_release "$1")"; then
        err "Could not look up the latest drove release."
        err "Check your connection and re-run, or pass --ref main for unreleased code."
        exit 1
    fi
}

# Move the checkout to REPO_REF, or to origin/main without one. Leaves it alone if
# that would drop commits or changes that exist only here.
move_checkout() {
    local target="refs/remotes/origin/main" changes local_commit
    if [ -n "$REPO_REF" ]; then
        if ! git -C "$REPO_DIR" fetch --quiet origin "$REPO_REF"; then
            err "Could not fetch $REPO_REF from the drove repository."
            exit 1
        fi
        target="FETCH_HEAD"
    fi
    target="$(git -C "$REPO_DIR" rev-parse --verify --quiet "$target^{commit}")" || return 1
    # reset --keep still resets the index, even for files unchanged by the release.
    changes="$(git -C "$REPO_DIR" status --porcelain --untracked-files=normal)" || return 1
    [ -z "$changes" ] || return 1
    # A local tag does not mean a commit has been pushed.
    local_commit="$(git -C "$REPO_DIR" rev-list -n 1 HEAD --not "$target" --remotes)" || return 1
    [ -z "$local_commit" ] || return 1
    # Moving the branch, not detaching from it, keeps a later "git pull" working.
    git -C "$REPO_DIR" reset --keep --quiet "$target" 2>/dev/null
}

locate_repo() {
    local script_dir="" requested_ref="$REPO_REF"
    if [ -n "${BASH_SOURCE[0]:-}" ] && [ -e "${BASH_SOURCE[0]}" ]; then
        script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    fi

    if [ -n "$script_dir" ] && [ -f "$script_dir/Makefile" ] && [ -f "$script_dir/pyproject.toml" ]; then
        if [ -n "$requested_ref" ]; then
            err "This script installs its own checkout. Check out $requested_ref first and run without --ref."
            exit 1
        fi
        WORK_REPO="$script_dir"
        return 0
    fi

    if ! command -v git >/dev/null 2>&1; then
        err "git is required to download drove. Install git and re-run."
        exit 1
    fi
    if ! command -v "$MAKE_BIN" >/dev/null 2>&1; then
        err "make is required to install drove. Install make and re-run."
        exit 1
    fi
    if [ -d "$REPO_DIR/.git" ] && [ -f "$REPO_DIR/Makefile" ]; then
        info "Updating existing drove checkout in $REPO_DIR ..."
        if [ -z "$requested_ref" ] && ! git -C "$REPO_DIR" fetch --quiet origin main; then
            warn "git fetch failed; installing the existing checkout in $REPO_DIR."
        else
            select_ref "$(git -C "$REPO_DIR" config --get remote.origin.url || true)"
            if move_checkout; then
                info "Installing drove ${REPO_REF:-main}."
            elif [ -n "$requested_ref" ]; then
                err "Could not safely check out $requested_ref in $REPO_DIR."
                err "Check for local changes or commits, or choose another location with --repo-dir <dir>."
                exit 1
            else
                warn "$REPO_DIR has local changes or commits and could not be updated;"
                warn "installing it as-is. Remove the directory to start from a fresh clone."
            fi
        fi
    elif [ -e "$REPO_DIR" ] && [ -n "$(ls -A "$REPO_DIR" 2>/dev/null)" ]; then
        err "$REPO_DIR exists but is not a drove checkout."
        err "Remove it, or choose another location with --repo-dir <dir>."
        exit 1
    else
        select_ref "$REPO_URL"
        info "Cloning drove ${REPO_REF:+$REPO_REF }into $REPO_DIR ..."
        mkdir -p "$(dirname "$REPO_DIR")"
        git clone "$REPO_URL" "$REPO_DIR"
        if [ -n "$REPO_REF" ] && ! move_checkout; then
            err "Could not check out $REPO_REF in $REPO_DIR."
            exit 1
        fi
    fi
    WORK_REPO="$REPO_DIR"
}

# ── Install drove CLI ──────────────────────────────────────────────────────────

ORIGINAL_PATH="$PATH"
DROVE_BIN="${DROVE_BIN:-}"

install_cli() {
    step "Installing drove CLI"
    # uv's installer puts uv in ~/.local/bin, which a fresh shell may not have on
    # PATH yet: show it to make so a re-run reuses uv instead of reinstalling it.
    local make_path="$PATH"
    if ! command -v uv >/dev/null 2>&1 && [ -x "$HOME/.local/bin/uv" ]; then
        make_path="$HOME/.local/bin:$PATH"
    fi
    if [ "$RUN_WIZARD" -eq 0 ]; then
        DROVE_TTY="none" PATH="$make_path" "$MAKE_BIN" -C "$WORK_REPO" install
    elif [ -n "${DROVE_TTY:-}" ] && [ -f "$DROVE_TTY" ] && [ -z "${DROVE_INSTALL_GO:-}" ]; then
        # Avoid consuming a scripted wizard answer file for the Go prompt.
        DROVE_TTY="none" PATH="$make_path" "$MAKE_BIN" -C "$WORK_REPO" install
    else
        PATH="$make_path" "$MAKE_BIN" -C "$WORK_REPO" install
    fi
}

path_hint() {
    local bin_dir
    bin_dir="$(dirname "$DROVE_BIN")"
    case ":$ORIGINAL_PATH:" in
        *":$bin_dir:"*) ;;
        *)
            printf "\n"
            warn "$bin_dir is not in your shell's default PATH yet."
            printf "  Add it to your shell profile (~/.bashrc, ~/.zshrc, etc.):\n"
            printf "    export PATH=\"%s:\$PATH\"\n" "$bin_dir"
            ;;
    esac
}

find_drove() {
    # Ensure uv/drove bin directories are on PATH for the remainder of this script.
    export PATH="$HOME/.local/bin:$PATH"
    local uv_bin_dir="$HOME/.local/bin"
    if command -v uv >/dev/null 2>&1; then
        uv_bin_dir="$(uv tool dir --bin 2>/dev/null || printf "%s/.local/bin" "$HOME")"
        case ":$PATH:" in
            *":$uv_bin_dir:"*) ;;
            *) export PATH="$uv_bin_dir:$PATH" ;;
        esac
    fi

    if [ -n "$DROVE_BIN" ]; then
        return 0
    fi
    if command -v drove >/dev/null 2>&1; then
        DROVE_BIN="$(command -v drove)"
    elif [ -x "$uv_bin_dir/drove" ]; then
        DROVE_BIN="$uv_bin_dir/drove"
    elif [ -x "$HOME/.local/share/uv/tools/drove/bin/drove" ]; then
        DROVE_BIN="$HOME/.local/share/uv/tools/drove/bin/drove"
    elif [ "$RUN_INSTALL" -eq 0 ]; then
        err "drove is not installed yet. Run ./install.sh without --wizard-only first."
        exit 1
    else
        err "drove binary not found after installation."
        exit 1
    fi
}

# ── Interactive Setup Wizard ───────────────────────────────────────────────────

CONFIG_EXISTED=0
DOWNLOADED_CHAT_MODEL=""
SERVICE_STARTED=0

wizard_backend() {
    step "Step 1/6 · Local inference backend (llama.cpp)"
    if command -v llama-server >/dev/null 2>&1 && llama-server --version >/dev/null 2>&1; then
        ok "llama-server already installed: $(command -v llama-server)"
        return 0
    fi
    local question="llama-server was not found (or could not start). Install llama.cpp now?"
    if [ "$IS_APPLE_SILICON" -eq 1 ]; then
        info "Native MLX models run through mlx-lm, which drove installs on Apple Silicon."
        question="Also install llama-server (llama.cpp) for GGUF models?"
    fi
    if prompt_yn "$question" "Y"; then
        "$MAKE_BIN" -C "$WORK_REPO" install-llama LLAMA_FORCE=1 \
            || warn "llama.cpp setup needs attention (see hint above); continuing wizard."
    fi
}

wizard_config() {
    step "Step 2/6 · Configuration & hardware tuning"
    local config_path="${DROVE_CONFIG:-$HOME/.config/drove/config.toml}"
    if [ ! -f "$config_path" ]; then
        if prompt_yn "Create hardware-tuned config at $config_path (drove init --auto-tune)?" "Y"; then
            "$DROVE_BIN" init --auto-tune || warn "'drove init' did not create a new config."
        else
            "$DROVE_BIN" init || warn "'drove init' did not create a new config."
        fi
    else
        CONFIG_EXISTED=1
        ok "Existing config found: $config_path"
        if prompt_yn "Re-initialize config with hardware auto-tuning (--force --auto-tune)?" "N"; then
            "$DROVE_BIN" init --force --auto-tune || warn "'drove init --force' failed; keeping the existing config."
        fi
    fi

    local models_dir
    models_dir="$(prompt_line "  Models folder, e.g. one with your .gguf files (Enter keeps the current one): " "")"
    if [ -z "$models_dir" ]; then
        return 0
    fi
    case "$models_dir" in
        "~") models_dir="$HOME" ;;
        "~/"*) models_dir="$HOME/${models_dir#"~/"}" ;;
    esac
    # Store an absolute path: a relative one would resolve against whatever
    # directory drove (or its background service) is started from.
    if ! mkdir -p "$models_dir" || ! models_dir="$(cd "$models_dir" && pwd)"; then
        warn "Could not create '$models_dir'; keeping the current models folder."
        return 0
    fi
    if "$DROVE_BIN" config models_dir "$models_dir"; then
        ok "Set models_dir = $models_dir"
    else
        warn "Could not set models_dir; keeping the current models folder."
    fi
}

wizard_doctor() {
    step "Step 3/6 · Verify installation (drove doctor)"
    if prompt_yn "Run 'drove doctor' to check hardware and backend readiness?" "Y"; then
        "$DROVE_BIN" doctor || warn "'drove doctor' reported warnings — review the hints above."
    fi
}

# download_model REF NAME IS_CHAT [-y] — failures warn; the wizard carries on.
download_model() {
    local ref="$1" name="$2" is_chat="$3"
    shift 3
    local args=(models download "$@" "$ref")
    if [ -n "$name" ]; then
        args+=(--name "$name")
    fi
    if "$DROVE_BIN" "${args[@]}"; then
        # A cancelled quantization picker also exits 0: only a model drove now
        # has can become the default.
        if [ "$is_chat" -eq 1 ] && [ -n "$name" ] \
            && "$DROVE_BIN" models info "$name" >/dev/null 2>&1; then
            DOWNLOADED_CHAT_MODEL="$name"
        fi
    else
        warn "Download of $ref did not finish. Retry later with:"
        warn "  drove ${args[*]}"
    fi
}

wizard_model() {
    step "Step 4/6 · Download a starter model"
    # One row per starter: label|repo reference|local name|chat model (1) or not (0).
    local starters=(
        "Qwen3-8B GGUF        (unsloth/Qwen3-8B-GGUF:Q4_K_M, ~5 GB, 8+ GB RAM/VRAM, named 'qwen')|unsloth/Qwen3-8B-GGUF:Q4_K_M|qwen|1"
    )
    if [ "$IS_APPLE_SILICON" -eq 1 ]; then
        starters+=("Qwen3-8B Apple MLX   (mlx-community/Qwen3-8B-4bit, ~4.5 GB, named 'qwen-mlx')|mlx-community/Qwen3-8B-4bit|qwen-mlx|1")
    fi
    starters+=(
        "Qwen3-0.6B GGUF      (unsloth/Qwen3-0.6B-GGUF:Q4_K_M, ~0.5 GB quick test, named 'qwen-tiny')|unsloth/Qwen3-0.6B-GGUF:Q4_K_M|qwen-tiny|1"
        "Parakeet STT ONNX    (istupakov/parakeet-tdt-0.6b-v3-onnx, speech-to-text, named 'parakeet')|istupakov/parakeet-tdt-0.6b-v3-onnx|parakeet|0"
    )
    local count=${#starters[@]}
    local custom=$((count + 1))
    local skip=$((count + 2))

    printf "  Choose a starter model to download:\n"
    local i=1 row
    for row in "${starters[@]}"; do
        if [ "$i" -eq 1 ]; then
            printf "    %d) %s [default]\n" "$i" "${row%%|*}"
        else
            printf "    %d) %s\n" "$i" "${row%%|*}"
        fi
        i=$((i + 1))
    done
    printf "    %d) Custom Hugging Face repo (org/repo[:QUANT])\n" "$custom"
    printf "    %d) Skip model download for now\n" "$skip"

    local choice
    choice="$(prompt_choice "  Selection [1-$skip] (default: 1): " "$skip" "1")"
    if [ "$choice" -le "$count" ]; then
        local rest ref name is_chat
        rest="${starters[$((choice - 1))]#*|}"
        ref="${rest%%|*}"
        rest="${rest#*|}"
        name="${rest%%|*}"
        is_chat="${rest#*|}"
        download_model "$ref" "$name" "$is_chat" -y
    elif [ "$choice" -eq "$custom" ]; then
        local custom_ref custom_name
        custom_ref="$(prompt_line "  Hugging Face repo (e.g. unsloth/Qwen3-8B-GGUF:Q4_K_M): " "")"
        if [ -z "$custom_ref" ]; then
            info "No repo given; skipping model download."
        else
            custom_name="$(prompt_line "  Local alias (optional, Enter for default): " "")"
            # No -y: drove confirms the size and, without :QUANT, lets you pick one.
            download_model "$custom_ref" "$custom_name" 1
        fi
    else
        info "Skipping model download."
    fi

    if [ -n "$DOWNLOADED_CHAT_MODEL" ]; then
        if prompt_yn "Set '$DOWNLOADED_CHAT_MODEL' as your default_model?" "Y"; then
            if "$DROVE_BIN" config default_model "$DOWNLOADED_CHAT_MODEL"; then
                ok "Set default_model = $DOWNLOADED_CHAT_MODEL"
            else
                warn "Could not set default_model."
            fi
        fi
    fi
}

choose_listen_host() {
    # Offer to keep only a host the user chose themselves: `drove init` writes
    # 0.0.0.0, and Enter must not silently keep the server open to the network.
    local current=""
    if [ "$CONFIG_EXISTED" -eq 1 ]; then
        current="$("$DROVE_BIN" config listen_host 2>/dev/null || true)"
    fi
    case "$current" in
        127.0.0.1|0.0.0.0) current="" ;;
    esac
    printf "  Choose where the background server should listen:\n"
    printf "    1) 127.0.0.1 — this machine only (recommended)\n"
    printf "    2) 0.0.0.0   — all network interfaces (LAN access; drove has no API auth)\n"
    local choice
    if [ -n "$current" ]; then
        printf "    3) keep the current setting (%s)\n" "$current"
        choice="$(prompt_choice "  Selection [1-3] (default: 3): " 3 3)"
    else
        choice="$(prompt_choice "  Selection [1-2] (default: 1): " 2 1)"
    fi
    case "$choice" in
        1) "$DROVE_BIN" config listen_host "127.0.0.1" || warn "Could not set listen_host." ;;
        2) "$DROVE_BIN" config listen_host "0.0.0.0" || warn "Could not set listen_host." ;;
        *) ok "Keeping listen_host = $current" ;;
    esac
}

wizard_service() {
    step "Step 5/6 · Background service startup"
    local service_kind="systemd user service"
    local has_service_manager=0
    if [ "$OS_NAME" = "Darwin" ]; then
        service_kind="launchd user agent"
    fi

    if [ "${DROVE_HAS_SERVICE_MANAGER:-}" = "1" ]; then
        has_service_manager=1
    elif [ "${DROVE_HAS_SERVICE_MANAGER:-}" = "0" ]; then
        has_service_manager=0
    elif [ "$OS_NAME" = "Darwin" ]; then
        if command -v launchctl >/dev/null 2>&1; then
            has_service_manager=1
        fi
    elif command -v systemctl >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
        has_service_manager=1
    fi

    if [ "$has_service_manager" -eq 0 ]; then
        info "No $service_kind manager is available here (e.g. a container or a host without systemd)."
        info "Skipping background service setup — start drove in the foreground with 'drove serve --host 127.0.0.1'."
        return 0
    fi
    if ! prompt_yn "Start drove automatically in the background ($service_kind)?" "Y"; then
        return 0
    fi

    choose_listen_host

    if "$MAKE_BIN" -C "$WORK_REPO" -o install service-install DROVE_BIN="$DROVE_BIN"; then
        SERVICE_STARTED=1
        # Poll server status briefly to confirm startup.
        local i=0
        while [ "$i" -lt 10 ]; do
            if "$DROVE_BIN" server status >/dev/null 2>&1; then
                break
            fi
            sleep 0.5
            i=$((i + 1))
        done
        "$DROVE_BIN" server status || warn "Service installed, though status check did not respond yet."
    else
        warn "Background service setup failed; start drove manually with 'drove serve --host 127.0.0.1'."
    fi
}

wizard_integrations() {
    step "Step 6/6 · Shell completions & coding-agent integration"
    if prompt_yn "Install shell tab-completions for drove?" "Y"; then
        "$DROVE_BIN" completions install || warn "Could not install completions automatically for ${SHELL:-current shell}."
    fi

    if prompt_yn "Register drove models with a coding agent (opencode, pi, or kilo)?" "N"; then
        local agent_name
        agent_name="$(prompt_line "  Agent name [opencode/pi/kilo] (default: opencode): " "opencode")"
        case "$agent_name" in
            opencode|pi|kilo)
                "$DROVE_BIN" integrate "$agent_name" || warn "Integration with '$agent_name' failed."
                ;;
            *)
                warn "Unknown agent '$agent_name' (supported: opencode, pi, kilo). Skipping."
                ;;
        esac
    fi
}

wizard_summary() {
    step "Setup complete"
    "$DROVE_BIN" models list || true
    path_hint

    local port
    port="$("$DROVE_BIN" config listen_port 2>/dev/null || true)"
    case "$port" in
        ''|*[!0-9]*) port=8080 ;;
    esac

    printf "\n%sNext steps:%s\n" "$BOLD" "$RESET"
    if [ "$SERVICE_STARTED" -eq 1 ]; then
        printf "  • Background server is running — start chatting:  %sdrove chat%s\n" "$BOLD" "$RESET"
        printf "  • Check server health & loaded models:            %sdrove server status%s\n" "$BOLD" "$RESET"
    else
        printf "  • Start the proxy in one terminal:                %sdrove serve --host 127.0.0.1%s\n" "$BOLD" "$RESET"
        printf "  • Start chatting in another terminal:             %sdrove chat%s\n" "$BOLD" "$RESET"
    fi
    printf "  • OpenAI-compatible API endpoint:                 %shttp://127.0.0.1:%s/v1%s\n" "$BOLD" "$port" "$RESET"
}

run_wizard() {
    exec 3< "$TTY_IN"
    # Commands the wizard runs (download confirmations, the quantization picker)
    # read their answers from the same terminal as the prompts.
    exec 0<&3

    # Older installs may lack the banner. Suppress repeats in child commands only.
    if [ -t 1 ] && "$DROVE_BIN" logo --startup 2>/dev/null; then
        local -x DROVE_LOGO=off
    fi

    printf "\n%sWelcome to the drove setup wizard!%s\n" "$BOLD" "$RESET"
    printf "%sPress Enter at any prompt to accept the recommended default.%s\n" "$DIM" "$RESET"

    wizard_backend
    wizard_config
    wizard_doctor
    wizard_model
    wizard_service
    wizard_integrations
    wizard_summary
}

main() {
    parse_args "$@"
    detect_environment
    locate_repo

    if [ "$RUN_INSTALL" -eq 1 ]; then
        install_cli
    fi

    find_drove
    ok "CLI ready: $("$DROVE_BIN" --version 2>/dev/null || printf "%s" "$DROVE_BIN")"

    if [ "$RUN_WIZARD" -eq 0 ]; then
        info "Installation finished (--no-wizard)."
        path_hint
        return 0
    fi

    if [ -z "$TTY_IN" ]; then
        path_hint
        info "No interactive terminal detected; skipping setup wizard."
        info "Run './install.sh --wizard-only' from a terminal anytime to configure drove."
        return 0
    fi

    run_wizard
}

# Keep main and exit on one line: bash parses the whole line before running it,
# so it never reads past main from stdin, which the wizard points at the terminal.
main "$@"; exit $?
