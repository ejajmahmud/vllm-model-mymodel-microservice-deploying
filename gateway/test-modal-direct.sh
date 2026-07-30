#!/usr/bin/env bash
# Smoke-test the Modal endpoint DIRECTLY (bypassing the gateway) to confirm
# proxy-auth headers and model id are correct. Run via the Taskfile so secrets
# are injected:  task test:modal. Optional $1 = model id (else first from /v1/models).
set -euo pipefail

MODEL="${1:-}"
if [[ -z "$MODEL" ]]; then
  MODEL="$(curl -fsS "${MODAL_API_BASE}/models" \
    -H "Modal-Key: ${MODAL_KEY}" -H "Modal-Secret: ${MODAL_SECRET}" \
    | jq -r '.data[0].id')"
  echo "[info] using model id from /v1/models: $MODEL"
fi

curl -fsS "${MODAL_API_BASE}/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Modal-Key: ${MODAL_KEY}" \
  -H "Modal-Secret: ${MODAL_SECRET}" \
  -d "$(jq -n --arg m "$MODEL" '{model:$m, messages:[{role:"user", content:"Reply with exactly: ok"}], max_tokens:16}')" \
  | jq -r '.choices[0].message.content'
