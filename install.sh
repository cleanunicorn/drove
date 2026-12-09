#!/usr/bin/env bash
# install.sh — Install drove and run an interactive first-time setup wizard.
#
# Usage:
#   ./install.sh                     # from a checkout: install + run setup wizard
#   ./install.sh --no-wizard         # install drove only (non-interactive)
#   ./install.sh --wizard-only       # run the setup wizard using an existing install
#   curl -LsSf https://raw.githubusercontent.com/cleanunicorn/drove/main/install.sh | bash

set -euo pipefail

REPO_URL="${DROVE_REPO_URL:-https://github.com/cleanunicorn/drove.git}"
REPO_DIR="${DROVE_REPO_DIR:-$HOME/.local/share/drove/repo}"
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
  -h, --help                       Show this help message
EOF
}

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
            if [ $# -lt 2 ]; then
                echo "[drove] error: --repo-dir requires a directory argument" >&2
                exit 1
            fi
            REPO_DIR="$2"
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

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

case "$OS_NAME" in
    Linux|Darwin) ;;
    *)
        err "unsupported OS '$OS_NAME' — only Linux and macOS are supported."
        exit 1
        ;;
esac

IS_APPLE_SILICON=0
if [ "$OS_NAME" = "Darwin" ] && { [ "$ARCH_NAME" = "arm64" ] || [ "$ARCH_NAME" = "aarch64" ]; }; then
    IS_APPLE_SILICON=1
fi

# Resolve where interactive answers come from (supports `curl ... | bash` via /dev/tty,
# and test harnesses via DROVE_TTY).
TTY_IN=""
if [ "${DROVE_TTY:-}" = "none" ]; then
    TTY_IN=""
elif [ -n "${DROVE_TTY:-}" ]; then
    TTY_IN="$DROVE_TTY"
elif [ -t 0 ]; then
    TTY_IN="/dev/stdin"
elif ( exec < /dev/tty ) 2>/dev/null; then
    TTY_IN="/dev/tty"
fi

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

# ── Locate or clone repository ─────────────────────────────────────────────────

SCRIPT_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -e "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/Makefile" ] && [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
    WORK_REPO="$SCRIPT_DIR"
else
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
        git -C "$REPO_DIR" fetch --quiet origin main || warn "git fetch failed; continuing with local checkout."
        git -C "$REPO_DIR" merge --ff-only --quiet origin/main 2>/dev/null || true
    else
        info "Cloning drove into $REPO_DIR ..."
        mkdir -p "$(dirname "$REPO_DIR")"
        git clone "$REPO_URL" "$REPO_DIR"
    fi
    WORK_REPO="$REPO_DIR"
fi

# ── Install drove CLI ──────────────────────────────────────────────────────────

ORIGINAL_PATH="$PATH"

if [ "$RUN_INSTALL" -eq 1 ]; then
    step "Installing drove CLI"
    "$MAKE_BIN" -C "$WORK_REPO" install
fi

# Ensure uv/drove bin directories are on PATH for the remainder of this script.
export PATH="$HOME/.local/bin:$PATH"
if command -v uv >/dev/null 2>&1; then
    UV_BIN_DIR="$(uv tool dir --bin 2>/dev/null || printf "%s/.local/bin" "$HOME")"
    case ":$PATH:" in
        *":$UV_BIN_DIR:"*) ;;
        *) export PATH="$UV_BIN_DIR:$PATH" ;;
    esac
else
    UV_BIN_DIR="$HOME/.local/bin"
fi

if [ -z "${DROVE_BIN:-}" ]; then
    if command -v drove >/dev/null 2>&1; then
        DROVE_BIN="$(command -v drove)"
    elif [ -x "$UV_BIN_DIR/drove" ]; then
        DROVE_BIN="$UV_BIN_DIR/drove"
    elif [ -x "$HOME/.local/share/uv/tools/drove/bin/drove" ]; then
        DROVE_BIN="$HOME/.local/share/uv/tools/drove/bin/drove"
    else
        err "drove binary not found after installation."
        exit 1
    fi
fi

ok "CLI ready: $("$DROVE_BIN" --version 2>/dev/null || printf "%s" "$DROVE_BIN")"

if [ "$RUN_WIZARD" -eq 0 ]; then
    info "Installation finished (--no-wizard)."
    exit 0
fi

if [ -z "$TTY_IN" ]; then
    info "No interactive terminal detected; skipping setup wizard."
    info "Run './install.sh --wizard-only' from a terminal anytime to configure drove."
    exit 0
fi

exec 3< "$TTY_IN"

# ── Interactive Setup Wizard ───────────────────────────────────────────────────

printf "\n%sWelcome to the drove setup wizard!%s\n" "$BOLD" "$RESET"
printf "%sPress Enter at any prompt to accept the recommended default.%s\n" "$DIM" "$RESET"

# Step 1/6: llama.cpp backend
step "Step 1/6 · Local inference backend (llama.cpp)"
if command -v llama-server >/dev/null 2>&1 && llama-server --version >/dev/null 2>&1; then
    ok "llama-server already installed: $(command -v llama-server)"
else
    if [ "$IS_APPLE_SILICON" -eq 1 ]; then
        info "Apple Silicon MLX (mlx-lm) is already installed for native MLX models."
        if prompt_yn "Also install llama-server (llama.cpp) for GGUF models?" "Y"; then
            "$MAKE_BIN" -C "$WORK_REPO" install-llama LLAMA_FORCE=1 \
                || warn "llama.cpp setup needs attention (see hint above); continuing wizard."
        fi
    else
        if prompt_yn "llama-server was not found (or could not start). Install llama.cpp now?" "Y"; then
            "$MAKE_BIN" -C "$WORK_REPO" install-llama LLAMA_FORCE=1 \
                || warn "llama.cpp setup needs attention (see hint above); continuing wizard."
        fi
    fi
fi

# Step 2/6: Configuration & hardware auto-tuning
step "Step 2/6 · Configuration & hardware tuning"
CONFIG_PATH="${DROVE_CONFIG:-$HOME/.config/drove/config.toml}"
if [ ! -f "$CONFIG_PATH" ]; then
    if prompt_yn "Create hardware-tuned config at $CONFIG_PATH (drove init --auto-tune)?" "Y"; then
        "$DROVE_BIN" init --auto-tune
    else
        "$DROVE_BIN" init
    fi
else
    ok "Existing config found: $CONFIG_PATH"
    if prompt_yn "Re-initialize config with hardware auto-tuning (--force --auto-tune)?" "N"; then
        "$DROVE_BIN" init --force --auto-tune
    fi
fi

CUSTOM_MODELS_DIR="$(prompt_line "  Existing local .gguf models folder (leave blank to keep default): " "")"
if [ -n "$CUSTOM_MODELS_DIR" ]; then
    # Expand leading ~/
    CUSTOM_MODELS_DIR="${CUSTOM_MODELS_DIR/#\~/$HOME}"
    mkdir -p "$CUSTOM_MODELS_DIR"
    "$DROVE_BIN" config models_dir "$CUSTOM_MODELS_DIR"
    ok "Set models_dir = $CUSTOM_MODELS_DIR"
fi

# Step 3/6: Check installation with drove doctor
step "Step 3/6 · Verify installation (drove doctor)"
if prompt_yn "Run 'drove doctor' to check hardware and backend readiness?" "Y"; then
    "$DROVE_BIN" doctor || warn "'drove doctor' reported warnings — review the hints above."
fi

# Step 4/6: Download a starter model
step "Step 4/6 · Download a starter model"
DOWNLOADED_CHAT_MODEL=""

if [ "$IS_APPLE_SILICON" -eq 1 ]; then
    cat <<'EOF'
  Choose a starter model to download:
    1) Qwen3-8B GGUF        (unsloth/Qwen3-8B-GGUF:Q4_K_M, ~5 GB, named 'qwen') [default]
    2) Qwen3-8B Apple MLX   (mlx-community/Qwen3-8B-4bit, ~4.5 GB, named 'qwen-mlx')
    3) Qwen3-0.6B GGUF      (unsloth/Qwen3-0.6B-GGUF:Q4_K_M, ~0.5 GB quick test, named 'qwen-tiny')
    4) Parakeet STT ONNX    (istupakov/parakeet-tdt-0.6b-v3-onnx, speech-to-text, named 'parakeet')
    5) Custom Hugging Face repo (org/repo[:QUANT])
    6) Skip model download for now
EOF
    MODEL_CHOICE="$(prompt_line "  Selection [1-6] (default: 1): " "1")"
    case "$MODEL_CHOICE" in
        1)
            "$DROVE_BIN" models download -y "unsloth/Qwen3-8B-GGUF:Q4_K_M" --name "qwen"
            DOWNLOADED_CHAT_MODEL="qwen"
            ;;
        2)
            "$DROVE_BIN" models download -y "mlx-community/Qwen3-8B-4bit" --name "qwen-mlx"
            DOWNLOADED_CHAT_MODEL="qwen-mlx"
            ;;
        3)
            "$DROVE_BIN" models download -y "unsloth/Qwen3-0.6B-GGUF:Q4_K_M" --name "qwen-tiny"
            DOWNLOADED_CHAT_MODEL="qwen-tiny"
            ;;
        4)
            "$DROVE_BIN" models download -y "istupakov/parakeet-tdt-0.6b-v3-onnx" --name "parakeet"
            ;;
        5)
            CUSTOM_REF="$(prompt_line "  Hugging Face repo (e.g. unsloth/Qwen3-8B-GGUF:Q4_K_M): " "")"
            if [ -n "$CUSTOM_REF" ]; then
                CUSTOM_NAME="$(prompt_line "  Local alias (optional, Enter for default): " "")"
                if [ -n "$CUSTOM_NAME" ]; then
                    "$DROVE_BIN" models download -y "$CUSTOM_REF" --name "$CUSTOM_NAME" <&3
                    DOWNLOADED_CHAT_MODEL="$CUSTOM_NAME"
                else
                    "$DROVE_BIN" models download -y "$CUSTOM_REF" <&3
                fi
            fi
            ;;
        *)
            info "Skipping model download."
            ;;
    esac
else
    cat <<'EOF'
  Choose a starter model to download:
    1) Qwen3-8B GGUF        (unsloth/Qwen3-8B-GGUF:Q4_K_M, ~5 GB, 8+ GB RAM/VRAM, named 'qwen') [default]
    2) Qwen3-0.6B GGUF      (unsloth/Qwen3-0.6B-GGUF:Q4_K_M, ~0.5 GB quick test, named 'qwen-tiny')
    3) Parakeet STT ONNX    (istupakov/parakeet-tdt-0.6b-v3-onnx, speech-to-text, named 'parakeet')
    4) Custom Hugging Face repo (org/repo[:QUANT])
    5) Skip model download for now
EOF
    MODEL_CHOICE="$(prompt_line "  Selection [1-5] (default: 1): " "1")"
    case "$MODEL_CHOICE" in
        1)
            "$DROVE_BIN" models download -y "unsloth/Qwen3-8B-GGUF:Q4_K_M" --name "qwen"
            DOWNLOADED_CHAT_MODEL="qwen"
            ;;
        2)
            "$DROVE_BIN" models download -y "unsloth/Qwen3-0.6B-GGUF:Q4_K_M" --name "qwen-tiny"
            DOWNLOADED_CHAT_MODEL="qwen-tiny"
            ;;
        3)
            "$DROVE_BIN" models download -y "istupakov/parakeet-tdt-0.6b-v3-onnx" --name "parakeet"
            ;;
        4)
            CUSTOM_REF="$(prompt_line "  Hugging Face repo (e.g. unsloth/Qwen3-8B-GGUF:Q4_K_M): " "")"
            if [ -n "$CUSTOM_REF" ]; then
                CUSTOM_NAME="$(prompt_line "  Local alias (optional, Enter for default): " "")"
                if [ -n "$CUSTOM_NAME" ]; then
                    "$DROVE_BIN" models download -y "$CUSTOM_REF" --name "$CUSTOM_NAME" <&3
                    DOWNLOADED_CHAT_MODEL="$CUSTOM_NAME"
                else
                    "$DROVE_BIN" models download -y "$CUSTOM_REF" <&3
                fi
            fi
            ;;
        *)
            info "Skipping model download."
            ;;
    esac
fi

if [ -n "$DOWNLOADED_CHAT_MODEL" ]; then
    if prompt_yn "Set '$DOWNLOADED_CHAT_MODEL' as your default_model?" "Y"; then
        "$DROVE_BIN" config default_model "$DOWNLOADED_CHAT_MODEL"
        ok "Set default_model = $DOWNLOADED_CHAT_MODEL"
    fi
fi

# Step 5/6: Background service startup
step "Step 5/6 · Background service startup"
SERVICE_STARTED=0
SERVICE_KIND="systemd user service"
HAS_SERVICE_MANAGER=0

if [ "${DROVE_HAS_SERVICE_MANAGER:-}" = "1" ]; then
    HAS_SERVICE_MANAGER=1
elif [ "${DROVE_HAS_SERVICE_MANAGER:-}" = "0" ]; then
    HAS_SERVICE_MANAGER=0
elif [ "$OS_NAME" = "Darwin" ]; then
    SERVICE_KIND="launchd user agent"
    if command -v launchctl >/dev/null 2>&1; then
        HAS_SERVICE_MANAGER=1
    fi
elif command -v systemctl >/dev/null 2>&1 && systemctl --user show-environment >/dev/null 2>&1; then
    HAS_SERVICE_MANAGER=1
fi

if [ "$HAS_SERVICE_MANAGER" -eq 0 ]; then
    info "No active $SERVICE_KIND session detected (container or non-systemd host)."
    info "Skipping background service setup — start drove in the foreground with 'drove serve --host 127.0.0.1'."
elif prompt_yn "Start drove automatically in the background ($SERVICE_KIND)?" "Y"; then
    cat <<'EOF'
  Choose where the background server should listen:
    1) 127.0.0.1 — this machine only (recommended)
    2) 0.0.0.0   — all network interfaces (LAN access; drove has no API auth)
EOF
    BIND_CHOICE="$(prompt_line "  Selection [1-2] (default: 1): " "1")"
    if [ "$BIND_CHOICE" = "2" ]; then
        "$DROVE_BIN" config listen_host "0.0.0.0"
    else
        "$DROVE_BIN" config listen_host "127.0.0.1"
    fi

    if "$MAKE_BIN" -C "$WORK_REPO" -o install service-install DROVE_BIN="$DROVE_BIN"; then
        SERVICE_STARTED=1
        # Poll server status briefly to confirm startup
        i=0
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
fi

# Step 6/6: Shell completions & coding-agent integration
step "Step 6/6 · Shell completions & coding-agent integration"
if prompt_yn "Install shell tab-completions for drove?" "Y"; then
    "$DROVE_BIN" completions install || warn "Could not install completions automatically for ${SHELL:-current shell}."
fi

if prompt_yn "Register drove models with a coding agent (opencode, pi, or kilo)?" "N"; then
    AGENT_NAME="$(prompt_line "  Agent name [opencode/pi/kilo] (default: opencode): " "opencode")"
    case "$AGENT_NAME" in
        opencode|pi|kilo)
            "$DROVE_BIN" integrate "$AGENT_NAME" || warn "Integration with '$AGENT_NAME' failed."
            ;;
        *)
            warn "Unknown agent '$AGENT_NAME' (supported: opencode, pi, kilo). Skipping."
            ;;
    esac
fi

# ── Summary ────────────────────────────────────────────────────────────────────

step "Setup complete"
"$DROVE_BIN" models list || true

case ":$ORIGINAL_PATH:" in
    *":$(dirname "$DROVE_BIN"):"*) ;;
    *)
        printf "\n"
        warn "$(dirname "$DROVE_BIN") is not in your shell's default PATH yet."
        printf "  Add it to your shell profile (~/.bashrc, ~/.zshrc, etc.):\n"
        printf "    export PATH=\"%s:\$PATH\"\n" "$(dirname "$DROVE_BIN")"
        ;;
esac

printf "\n%sNext steps:%s\n" "$BOLD" "$RESET"
if [ "$SERVICE_STARTED" -eq 1 ]; then
    printf "  • Background server is running — start chatting:  %sdrove chat%s\n" "$BOLD" "$RESET"
    printf "  • Check server health & loaded models:            %sdrove server status%s\n" "$BOLD" "$RESET"
else
    printf "  • Start the proxy in one terminal:                %sdrove serve --host 127.0.0.1%s\n" "$BOLD" "$RESET"
    printf "  • Start chatting in another terminal:             %sdrove chat%s\n" "$BOLD" "$RESET"
fi
printf "  • OpenAI-compatible API endpoint:                 %shttp://127.0.0.1:8080/v1%s\n" "$BOLD" "$RESET"
