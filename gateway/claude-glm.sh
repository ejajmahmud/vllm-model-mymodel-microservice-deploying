#!/usr/bin/env bash
# Sourceable shell function that runs Claude Code against the local LiteLLM
# gateway WITH A REAL TTY. This is the recommended way to use Claude Code
# interactively against the gateway — claude runs as a direct child of your
# terminal, so the TUI, terminal size, and raw mode all work perfectly.
#
# `task claude` (claude-gateway.sh) is fine for one-shot `-p` use, but `task`/
# `pp run` forward stdin bytes without preserving TTY-ness, which makes claude
# fall into --print mode for interactive sessions. This function avoids that by
# fetching LITELLM_TOKEN directly via a one-shot `ppx` command (the gateway pp
# agent — see the pp-secrets skill), then running claude directly.
#
# Install (one line in your shell rc — bash or zsh):
#   echo 'source ~/my/apps/model/gateway/claude-glm.sh' >> ~/.bashrc
#   # or ~/.zshrc
#
# Use:
#   claude-glm                       # interactive, model = glm-5.2
#   claude-glm -p "fix the tests"    # one-shot (print) mode
#   claude-glm --model glm-5.2-modal # alternate alias
#   claude-glm --resume              # any other claude flags
#
claude-glm() {
  local key="${LITELLM_TOKEN:-}"
  if [[ -z "$key" ]]; then
    key="$(PPX_REASON=claude-glm "$HOME/my/apps/model/gateway/ppx" printenv LITELLM_TOKEN 2>/dev/null)" || true
  fi
  if [[ -z "$key" ]]; then
    echo "claude-glm: could not resolve LITELLM_TOKEN (set it, or fix the gateway pp agent — see the pp-secrets skill)." >&2
    return 1
  fi
  ANTHROPIC_BASE_URL="http://localhost:4000" \
  ANTHROPIC_AUTH_TOKEN="$key" \
  ANTHROPIC_SMALL_FAST_MODEL="${ANTHROPIC_SMALL_FAST_MODEL:-glm-5.2}" \
  CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1 \
  claude --model glm-5.2 "$@"
}
