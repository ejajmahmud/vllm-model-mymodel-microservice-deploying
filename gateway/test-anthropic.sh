#!/usr/bin/env bash
# Smoke-test the gateway's Anthropic Messages surface (/v1/messages) — the one
# Claude Code speaks. LiteLLM auto-translates Anthropic <-> OpenAI, so this
# exercises the exact path Claude Code will use. Run via the Taskfile so the
# gateway master key is injected:  task test:anthropic -- <model>  (default glm-5.2).
set -euo pipefail

MODEL="${1:-glm-5.2}"
: "${LITELLM_TOKEN:?must be set — run via: task test:anthropic}"

body="$(jq -n --arg m "$MODEL" '{model:$m, max_tokens:2048, thinking:{type:"enabled", budget_tokens:1024}, messages:[{role:"user", content:"Reply with exactly: ok"}]}')"

resp="$(curl -fsS -w '\nHTTP %{http_code}' http://localhost:4000/v1/messages \
  -H "x-api-key: ${LITELLM_TOKEN}" \
  -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d "$body")"

echo "$resp" | tail -n1
echo "$resp" | head -n -1 \
  | jq -er '[.content[]? | select(.type == "text") | .text] | join("") | select(length > 0)'
