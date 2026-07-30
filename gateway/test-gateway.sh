#!/usr/bin/env bash
# Smoke-test a model THROUGH the gateway. Run via the Taskfile so secrets are
# injected:  task test -- <model>   (default glm-5.2). Gateway must be running.
set -euo pipefail

MODEL="${1:-glm-5.2}"
REQUEST=$(jq -n --arg m "$MODEL" '
    {
        model: $m,
        messages: [{role: "user", content: "Reply with exactly: ok"}],
        max_tokens: 512
    } + if $m == "glm-5.2" then {reasoning_effort: "high"} else {} end
')

curl -fsS http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${LITELLM_TOKEN}" \
  --data "$REQUEST" \
  | jq -er '.choices[0].message.content'
