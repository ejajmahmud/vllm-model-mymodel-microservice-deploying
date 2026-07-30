#!/usr/bin/env bash
# Query the Modal endpoint's /v1/models to discover the exact model id to put in
# config.yaml (the `openai/<id>` for the glm-5.2 entry).
# Run via the Taskfile so secrets are injected:  task discover
set -euo pipefail

if [[ -z "${MODAL_KEY:-}" || -z "${MODAL_SECRET:-}" ]]; then
  echo "ERROR: MODAL_KEY/MODAL_SECRET not set. Run via: task discover" >&2
  exit 1
fi

echo "GET ${MODAL_API_BASE}/models"
curl -fsS "${MODAL_API_BASE}/models" \
  -H "Modal-Key: ${MODAL_KEY}" \
  -H "Modal-Secret: ${MODAL_SECRET}" | jq -r '.data[].id'
echo
echo "→ Put the id above into config.yaml as:  model: openai/<id>"
