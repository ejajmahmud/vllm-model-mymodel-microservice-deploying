#!/usr/bin/env bash
# Sourceable shell function that runs Droid against the local LiteLLM gateway.
# Droid speaks OpenAI Chat Completions against http://localhost:4000/v1 with
# ${LITELLM_TOKEN} as the API key (resolved from env by Droid itself via
# the customModels entries in ~/.factory/settings.json).
#
# This function fetches LITELLM_TOKEN via a one-shot `ppx` (the gateway pp
# agent — see the pp-secrets skill) and runs droid with it exported, so you
# don't need a wrapper for the interactive TUI tool.
#
# Install (one line in your shell rc — bash or zsh):
#   echo 'source ~/my/apps/model/gateway/droid-glm.sh' >> ~/.bashrc
#   # or ~/.zshrc
#
# Use (Factory selects custom models by `id`, not by their LiteLLM `model` alias):
#   droid-glm                                             # configured GLM/Wafer default
#   droid-glm --model 'custom:Local-Coder-[4090]-0'      # local vLLM
#   droid-glm --model 'custom:DeepSeek-V4-[Flash]-0'     # OpenRouter V4 Flash
#   droid-glm --model 'custom:DeepSeek-V4-[Pro]-0'       # OpenRouter V4 Pro
#
droid-glm() {
  local key="${LITELLM_TOKEN:-}"
  if [[ -z "$key" ]]; then
    if ! key="$(PPX_REASON=droid-glm "$HOME/my/apps/model/gateway/ppx" printenv LITELLM_TOKEN)"; then
      echo "droid-glm: could not resolve LITELLM_TOKEN; see the Proton Pass diagnostic above." >&2
      return 1
    fi
  fi
  if [[ -z "$key" ]]; then
    echo "droid-glm: could not resolve LITELLM_TOKEN (set it, or fix the gateway pp agent — see the pp-secrets skill)." >&2
    return 1
  fi
  LITELLM_TOKEN="$key" \
  droid "$@"
}
