#!/usr/bin/env bash
# Native (non-container) way to run the gateway, using uv. Alternative to the
# container path. Run via the Taskfile so secrets are injected:  task up:native
# (os.environ/ references in config.yaml resolve from the op-injected env).
set -euo pipefail
cd "$(dirname "$0")"
. "$(dirname "$0")/otel-env"

if [[ ! -d .venv ]]; then
  echo "[setup] creating venv and installing litellm[proxy]..."
  uv venv .venv
  uv pip install --python .venv/bin/python "litellm[proxy]"
fi

exec .venv/bin/litellm --config ./config.yaml --port 4000 --num_workers 1
