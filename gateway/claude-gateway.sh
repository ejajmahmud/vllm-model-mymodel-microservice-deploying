#!/usr/bin/env bash
# Launch Claude Code pointed at the local LiteLLM gateway. Claude Code speaks
# Anthropic's Messages API; LiteLLM auto-translates Anthropic <-> OpenAI on the
# gateway's /v1/messages endpoint, so the same gateway that serves OpenAI-style
# harnesses (Droid, opencode, …) also serves Claude Code with no extra config.
#
# Run via the Taskfile so LITELLM_MASTER_KEY is injected from 1Password:
#   task claude                       # interactive, model = glm-5.2
#   task claude -- -p "fix the tests" # one-shot (print) mode
#   task claude -- --model glm-5.2 "fix the tests"
#
# TTY NOTE: `task`/`op run` forward stdin bytes but not its TTY-ness, so a bare
# `task claude` would make claude think it's non-interactive and fall into
# --print mode ("Input must be provided…"). When stdin is not a TTY and this
# isn't a -p/--print one-shot, we allocate a PTY via python3 so the TUI launches.
# For the BEST interactive experience (correct terminal size, raw mode), prefer
# the `claude-glm` shell function in claude-glm.sh (claude runs as a direct
# child of your real terminal). See docs/claude-code.md.
#
# Any extra args after `--` are forwarded to `claude`. To use a different
# gateway alias for the background "small/fast" calls, export
# ANTHROPIC_SMALL_FAST_MODEL before running (e.g. deepseek-chat to save quota).
set -euo pipefail

: "${LITELLM_TOKEN:?must be set — run via: task claude  (secrets come from 1Password environment)}"

# Point Claude Code at the gateway ROOT (no /v1); it appends /v1/messages itself.
export ANTHROPIC_BASE_URL="http://localhost:4000"
# Claude Code authenticates with this bearer token (the gateway's master key).
export ANTHROPIC_AUTH_TOKEN="$LITELLM_TOKEN"
# All background "haiku" calls also go through the gateway, so they must hit a
# real alias. Default to glm-5.2; override with a cheaper alias if desired.
export ANTHROPIC_SMALL_FAST_MODEL="${ANTHROPIC_SMALL_FAST_MODEL:-glm-5.2}"
# Populate the /model picker from the gateway (Claude Code >= v2.1.129).
export CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1

# Default model is glm-5.2 (GLM 5.2 via OpenRouter). Let the user override with
# --model on the CLI; otherwise inject it.
if [[ $# -gt 0 && "$1" == --model ]]; then
  ARGS=("$@")
else
  ARGS=(--model glm-5.2 "$@")
fi

# One-shot print mode never needs a PTY (and a PTY would make claude launch the
# TUI instead of printing). Detect -p / --print anywhere in the args.
is_print=0
for a in "${ARGS[@]}"; do
  case "$a" in -p|--print) is_print=1; break;; esac
done

if [[ -t 0 ]] || [[ "$is_print" -eq 1 ]] || ! command -v python3 >/dev/null 2>&1; then
  # TTY present (native interactive), one-shot print mode, or no pty allocator:
  # just run claude directly.
  exec claude "${ARGS[@]}"
fi

# No TTY and interactive (e.g. `task claude` with no -p): allocate a PTY so
# claude launches its TUI instead of erroring in --print mode.
exec python3 -c 'import pty,sys; pty.spawn([sys.argv[1]]+sys.argv[2:])' claude "${ARGS[@]}"
