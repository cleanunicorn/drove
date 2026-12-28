.PHONY: install install-go install-llama install-go-chat build-go-chat install-go-proxy build-go-proxy build-release-binaries setup completions test test-observe-web-browser cov lint fmt typecheck \
        service-install service-uninstall service-start service-stop service-restart service-status service-logs

DROVE_BIN := $(HOME)/.local/share/uv/tools/drove/bin/drove
DROVE_TOOL_PYTHON := $(HOME)/.local/share/uv/tools/drove/bin/python
SERVICE_DIR := $(HOME)/.config/systemd/user
SERVICE_FILE := $(SERVICE_DIR)/drove.service
LAUNCHD_LABEL := dev.drove.server
LAUNCHD_PLIST := $(HOME)/Library/LaunchAgents/$(LAUNCHD_LABEL).plist
LAUNCHD_LOG := $(HOME)/Library/Logs/drove/server.log

# DROVE_PYTHON and DROVE_EXTRAS are mirrored by drove upgrade's defaults
# (src/drove/cli/upgrade.py); tests/test_cli_upgrade.py keeps them in sync.
DROVE_PYTHON ?= 3.14
# Extras installed by default: speech-to-text + Apple Silicon MLX (the mlx
# extra uses a darwin/arm64 environment marker, so Linux skips it automatically).
# Set DROVE_EXTRAS= for a minimal text-generation-only install.
DROVE_EXTRAS ?= asr,mlx
LLAMA_BACKEND ?= auto
LLAMA_INSTALL_DIR ?= $(HOME)/.local/share/drove/llama.cpp
LLAMA_BIN_DIR ?= $(HOME)/.local/bin
LLAMA_FORCE ?=
GO_INSTALL_DIR ?= $(HOME)/.local/share/drove/go
GO_BIN_DIR ?= $(HOME)/.local/bin
GO_FORCE ?=
export GO_INSTALL_DIR GO_BIN_DIR GO_FORCE

# ── Install ────────────────────────────────────────────────────────────────────

install:
	@set -eu; \
	case "$$(uname -s)" in \
		Linux|Darwin) ;; \
		*) echo "[drove] error: unsupported OS $$(uname -s) — only Linux and macOS are supported" >&2; exit 1 ;; \
	esac; \
	if ! command -v uv >/dev/null 2>&1; then \
		echo "[drove] uv not found — installing uv..."; \
		command -v curl >/dev/null 2>&1 || { echo "[drove] error: curl is required to install uv. Install curl, then re-run make install." >&2; exit 1; }; \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
		PATH="$$HOME/.local/bin:$$PATH"; \
		command -v uv >/dev/null 2>&1 || { echo "[drove] error: uv installation failed. Install uv manually and re-run: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }; \
		echo "[drove] uv installed."; \
	fi; \
	if [ -n "$(DROVE_EXTRAS)" ]; then spec='.[$(DROVE_EXTRAS)]'; else spec='.'; fi; \
	revision=""; \
	if changes="$$(git status --porcelain --untracked-files=normal 2>/dev/null)" && [ -z "$$changes" ]; then \
		revision="$$(git rev-parse --verify HEAD 2>/dev/null || true)"; \
	fi; \
	echo "[drove] installing drove ($$spec) with Python $(DROVE_PYTHON) ..."; \
	uv tool install --force --reinstall-package drove --python "$(DROVE_PYTHON)" "$$spec"; \
	tool_python="$$(uv tool dir)/drove/bin/python"; \
	if [ -n "$$revision" ]; then \
		"$$tool_python" -I -m drove.checkout "$$revision" || \
			echo "[drove] warning: could not record checkout revision." >&2; \
	fi; \
	if [ -z "$${DROVE_CHAT_BIN:-}" ] && [ ! -x "$$HOME/.local/bin/drove-chat" ]; then \
		if "$$tool_python" -I -m drove.chat_binary --prebuilt-only; then \
			:; \
		elif ! "$$tool_python" scripts/install_go.py --check --quiet --bin-dir "$$GO_BIN_DIR"; then \
			case "$${DROVE_INSTALL_GO:-}" in \
				1|[Tt][Rr][Uu][Ee]|[Yy]|[Yy][Ee][Ss]) install_go=1 ;; \
				0|[Ff][Aa][Ll][Ss][Ee]|[Nn]|[Nn][Oo]) install_go=0 ;; \
				"") \
					echo "[drove] Go 1.25 or newer is required locally to build 'drove chat'." >&2; \
					tty_in=""; \
					if [ "$${DROVE_TTY:-}" = "none" ]; then \
						tty_in=""; \
					elif [ -n "$${DROVE_TTY:-}" ]; then \
						tty_in="$$DROVE_TTY"; \
					elif [ -t 0 ]; then \
						tty_in="/dev/stdin"; \
					elif ( exec < /dev/tty ) 2>/dev/null; then \
						tty_in="/dev/tty"; \
					fi; \
					if [ -n "$$tty_in" ]; then \
						printf "[drove] Install Go now? [Y/n] " >&2; \
						ans=""; \
						if IFS= read -r ans < "$$tty_in" || [ -n "$$ans" ]; then \
							case "$${ans:-Y}" in \
								[Yy]|[Yy][Ee][Ss]) install_go=1 ;; \
								*) install_go=0 ;; \
							esac; \
						else \
							install_go=0; \
						fi; \
					else \
						install_go=0; \
					fi ;; \
				*) \
					echo "[drove] warning: ignoring unrecognized DROVE_INSTALL_GO='$${DROVE_INSTALL_GO}'; use 1 or 0." >&2; \
					install_go=0 ;; \
			esac; \
			if [ "$$install_go" = "1" ]; then \
				if "$$tool_python" scripts/install_go.py --install-dir "$$GO_INSTALL_DIR" --bin-dir "$$GO_BIN_DIR"; then \
					go_path="$$PATH"; \
					case "$$GO_BIN_DIR" in /*) go_path="$$GO_BIN_DIR:$$PATH" ;; esac; \
					PATH="$$go_path" "$$tool_python" -I -m drove.chat_binary || \
						echo "[drove] warning: could not build drove-chat now; it will build on first 'drove chat' launch." >&2; \
				else \
					echo "[drove] warning: Go installation failed. Building the chat client requires Go 1.25+. Retry with make install-go." >&2; \
				fi; \
			else \
				echo "[drove] warning: Go 1.25+ was not installed. Building the chat client locally requires it." >&2; \
				echo "[drove] install Go later with: make install-go  (or https://go.dev/dl/)" >&2; \
			fi; \
		else \
			go_path="$$PATH"; \
			case "$$GO_BIN_DIR" in /*) go_path="$$GO_BIN_DIR:$$PATH" ;; esac; \
			PATH="$$go_path" "$$tool_python" -I -m drove.chat_binary || \
				echo "[drove] warning: could not build drove-chat now; it will build on first 'drove chat' launch." >&2; \
		fi; \
	elif [ -z "$${DROVE_CHAT_BIN:-}" ] && [ -x "$$HOME/.local/bin/drove-chat" ]; then \
		echo "[drove] note: standalone $$HOME/.local/bin/drove-chat overrides bundled builds; refresh with 'make install-go-chat' or remove it." >&2; \
	fi; \
	if [ "$${DROVE_PROXY_IMPL:-go}" = go ] && [ -z "$${DROVE_PROXY_BIN:-}" ] && [ ! -x "$$HOME/.local/bin/drove-proxy" ]; then \
		go_path="$$PATH"; \
		case "$$GO_BIN_DIR" in /*) go_path="$$GO_BIN_DIR:$$PATH" ;; esac; \
		PATH="$$go_path" "$$tool_python" -I -m drove.proxy_binary; \
	fi; \
	"$$tool_python" -I -m drove.gguf_binary "$(CURDIR)/build/gguf"; \
	uv_bin="$$(uv tool dir --bin 2>/dev/null || echo "$$HOME/.local/bin")"; \
	case ":$$PATH:" in \
		*":$$uv_bin:"*) echo "[drove] drove installed: $$($$uv_bin/drove --version 2>/dev/null || echo ok)" ;; \
		*) echo "[drove] warning: drove was installed but $$uv_bin is not on your PATH."; \
		   echo "[drove] add the following to your shell profile (~/.bashrc, ~/.zshrc, etc.):"; \
		   echo "  export PATH=\"$$uv_bin:\$$PATH\"" ;; \
	esac; \
	if ! command -v llama-server >/dev/null 2>&1; then \
		echo "[drove] warning: llama-server not found in PATH."; \
		echo "[drove] install llama.cpp automatically for GGUF models with:"; \
		echo "  make install-llama"; \
		case "$$(uname -s)" in \
			Darwin) echo "[drove] or manually via Homebrew: brew install llama.cpp" ;; \
			*) echo "[drove] or download a release binary: https://github.com/ggml-org/llama.cpp/releases" ;; \
		esac; \
	fi; \
	echo ""; \
	echo "[drove] installation complete. Quick start:"; \
	echo "  drove init                                    # Create config file"; \
	echo "  drove models download unsloth/Qwen3-8B-GGUF  # Download a model"; \
	echo "  drove serve                                   # Start the proxy"; \
	echo "  drove chat                                    # Interactive chat"; \
	echo ""; \
	echo "  Speech-to-text:"; \
	echo "  drove models download istupakov/parakeet-tdt-0.6b-v3-onnx"

install-go:
	@set -eu; \
	set -- --install-dir "$$GO_INSTALL_DIR" --bin-dir "$$GO_BIN_DIR"; \
	case "$${GO_FORCE:-}" in 1|[Tt][Rr][Uu][Ee]|[Yy]|[Yy][Ee][Ss]) set -- "$$@" --force ;; esac; \
	if [ -x "$(DROVE_TOOL_PYTHON)" ]; then \
		exec "$(DROVE_TOOL_PYTHON)" scripts/install_go.py "$$@"; \
	elif command -v python3 >/dev/null 2>&1; then \
		exec python3 scripts/install_go.py "$$@"; \
	elif command -v uv >/dev/null 2>&1; then \
		exec uv run --python "$(DROVE_PYTHON)" --no-project scripts/install_go.py "$$@"; \
	else \
		echo "[drove] error: python3 or uv is required to run make install-go. Run make install first." >&2; \
		exit 1; \
	fi

install-llama:
	@set -eu; \
	set -- --install-dir "$(LLAMA_INSTALL_DIR)" --bin-dir "$(LLAMA_BIN_DIR)" --backend "$(LLAMA_BACKEND)"; \
	if [ -n "$(LLAMA_FORCE)" ]; then set -- "$$@" --force; fi; \
	if [ -x "$(DROVE_TOOL_PYTHON)" ]; then \
		exec "$(DROVE_TOOL_PYTHON)" scripts/install_llama.py "$$@"; \
	elif command -v python3 >/dev/null 2>&1; then \
		exec python3 scripts/install_llama.py "$$@"; \
	elif command -v uv >/dev/null 2>&1; then \
		exec uv run --python "$(DROVE_PYTHON)" --no-project scripts/install_llama.py "$$@"; \
	else \
		echo "[drove] error: python3 or uv is required to run make install-llama. Run make install first." >&2; \
		exit 1; \
	fi

setup:
	@./install.sh

# Standalone builds for development or use on machines without a Go toolchain.
build-go-chat:
	mkdir -p build
	go -C go/chat build -o ../../build/drove-chat .

install-go-chat: build-go-chat
	mkdir -p "$(HOME)/.local/bin"
	install -m 755 build/drove-chat "$(HOME)/.local/bin/drove-chat"

build-go-proxy:
	mkdir -p build
	go -C go build -o ../build/drove-proxy ./cmd/drove-proxy

install-go-proxy: build-go-proxy
	mkdir -p "$(HOME)/.local/bin"
	install -m 755 build/drove-proxy "$(HOME)/.local/bin/drove-proxy"

build-release-binaries:
	uv run python scripts/release.py build-binaries --out-dir build/release-binaries

# ── Development ────────────────────────────────────────────────────────────────

completions: install
	drove completions install

.PHONY: docs-update docs-check build-blood-gguf test-blood-gguf
build-blood-gguf:
	uv run --locked python -m scripts.gguf.build

test-blood-gguf: build-blood-gguf
	cd src/drove/_gguf && blood check && blood lint && blood test --release
	env -u DROVE_GGUF_BLOOD_BIN uv run --locked pytest -q \
		tests/test_gguf.py tests/test_gguf_blood.py tests/test_gguf_bench.py

docs-update:
	uv run --locked python scripts/cli_docs.py
	$(MAKE) docs-check

docs-check:
	uv run --locked pytest -q tests/test_cli_docs.py

test:
	uv run pytest -n auto --dist worksteal

# Report only; coverage gaps guide regression tests, without a global floor.
cov:
	uv run pytest -n auto --dist worksteal --cov=drove --cov-report=term-missing

# Real DOM/security assertions; requires the BetterWright browser CLI.
test-observe-web-browser:
	uv run python tests/browser/run_observe_web_security.py $(BROWSER_TEST_ARGS)

lint:
	uv run ruff check .

fmt:
	uv run ruff format .

typecheck:
	uv run mypy src/

# ── Background user service (systemd on Linux, launchd on macOS) ───────────────

# On macOS, `launchctl bootout` can return before the job is unloaded, and an
# immediate bootstrap then fails with error 5: wait up to 10 s for the unload,
# then retry bootstrap a few times.
service-install: install
	@set -e; \
	if [ "$$(uname -s)" = "Darwin" ]; then \
		"$(DROVE_TOOL_PYTHON)" -m drove.launchd --bin "$(DROVE_BIN)" --path "$(PATH)" --output "$(LAUNCHD_PLIST)" --log "$(LAUNCHD_LOG)"; \
		launchctl bootout "gui/$$(id -u)/$(LAUNCHD_LABEL)" 2>/dev/null || true; \
		i=0; while [ $$i -lt 50 ] && launchctl print "gui/$$(id -u)/$(LAUNCHD_LABEL)" >/dev/null 2>&1; do \
			sleep 0.2; i=$$((i + 1)); \
		done; \
		pkill -f "[d]rove server?( |$$)" 2>/dev/null || true; \
		i=0; until launchctl bootstrap "gui/$$(id -u)" "$(LAUNCHD_PLIST)"; do \
			i=$$((i + 1)); [ $$i -lt 5 ] || exit 1; sleep 1; \
		done; \
		launchctl kickstart -k "gui/$$(id -u)/$(LAUNCHD_LABEL)"; \
		echo "launchd user agent installed and started ($(LAUNCHD_PLIST))."; \
	else \
		mkdir -p "$(SERVICE_DIR)"; \
		printf '[Unit]\nDescription=drove llama.cpp server manager and proxy\nAfter=network.target\n\n[Service]\nType=simple\nExecStart=%s server\nEnvironment=PATH=%s\nRestart=on-failure\nRestartSec=5\nOOMPolicy=continue\n\n[Install]\nWantedBy=default.target\n' \
			"$(DROVE_BIN)" "$(PATH)" > "$(SERVICE_FILE)"; \
		systemctl --user daemon-reload; \
		systemctl --user enable drove.service; \
		pkill -f "[d]rove server?( |$$)" 2>/dev/null || true; \
		systemctl --user start drove.service; \
		echo "Service installed and started."; \
		echo "To start at boot without login: loginctl enable-linger $$USER"; \
	fi

service-uninstall:
	@set -e; \
	if [ "$$(uname -s)" = "Darwin" ]; then \
		launchctl bootout "gui/$$(id -u)/$(LAUNCHD_LABEL)" 2>/dev/null || true; \
		rm -f "$(LAUNCHD_PLIST)"; \
		echo "launchd user agent removed."; \
	else \
		systemctl --user stop drove.service 2>/dev/null || true; \
		systemctl --user disable drove.service 2>/dev/null || true; \
		rm -f "$(SERVICE_FILE)"; \
		systemctl --user daemon-reload; \
		echo "Service removed."; \
	fi

service-start:
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		launchctl bootstrap "gui/$$(id -u)" "$(LAUNCHD_PLIST)" 2>/dev/null || true; \
		launchctl kickstart "gui/$$(id -u)/$(LAUNCHD_LABEL)"; \
	else \
		systemctl --user start drove.service; \
	fi

service-stop:
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		launchctl bootout "gui/$$(id -u)/$(LAUNCHD_LABEL)"; \
	else \
		systemctl --user stop drove.service; \
	fi

service-restart:
	@set -e; \
	if [ "$$(uname -s)" = "Darwin" ]; then \
		launchctl bootstrap "gui/$$(id -u)" "$(LAUNCHD_PLIST)" 2>/dev/null || true; \
		launchctl kickstart -k "gui/$$(id -u)/$(LAUNCHD_LABEL)"; \
	else \
		systemctl --user restart drove.service; \
	fi

service-status:
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		launchctl print "gui/$$(id -u)/$(LAUNCHD_LABEL)"; \
	else \
		systemctl --user status drove.service; \
	fi

service-logs:
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		tail -n 100 -f "$(LAUNCHD_LOG)"; \
	else \
		journalctl --user -u drove.service -f; \
	fi

# Real-DOM observe browser checks; requires the betterwright CLI/browser.
.PHONY: test-observe-web-states
test-observe-web-states:
	uv run python tests/browser/run_observe_web_states.py $(OBSERVE_BROWSER_ARGS)

# Real pinned PSR integration, in a disposable local repository; no remote writes.
.PHONY: release-check
release-check:
	uv run python scripts/check_release.py
