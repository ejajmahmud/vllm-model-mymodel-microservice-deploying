# llm-gateway

A personal, unified **OpenAI-compatible gateway** (LiteLLM proxy) that fronts:

- **`glm-5.2`** — GLM 5.2 via OpenRouter (provider `z-ai`); the default alias used by Claude Code and the other harnesses.
  `glm-5.2-modal` is the alternate direct Modal route (kept for when that endpoint is up; avoids OpenRouter's margin).
- **`local-coder`** — a generic local vLLM server on the RTX 4090 (started on demand).
- **`local-bonsai-27b`** — guarded Ternary Bonsai 27B for active advisor sessions; loopback-only, single-slot, and never boot-enabled.
- **`deepseek-chat`** / **`deepseek-reasoner`** — DeepSeek's V3 + R1 via their direct API (your platform.deepseek.com credits; key in `pass://dtm-llm/deepseek/api_key`).
- **`deepseek-v4-flash`** / **`deepseek-v4-pro`** — stable short aliases for DeepSeek V4 through OpenRouter, used by the matching Factory custom-model IDs.
- **`anthropic/*`** — native Anthropic passthrough for direct-credit use (key in `pass://dtm-llm/anthropic/api_key`).
- **`openrouter/*`** — passthrough to OpenRouter's catalog (key in `pass://dtm-llm/openrouter_prod/token`; requires a funded OpenRouter balance).
- **`embed-768`** — OpenAI `text-embedding-3-small` via OpenRouter, pinned to 768 output dims (`dimensions: 768`) for the session-registry's `vector(768)` column (MEMY-583).
  Same `OPENROUTER_API_KEY` as the routes above.

Any tool (Droid, Cursor, Cline, scripts) points at `http://localhost:4000/v1` with one key and picks a model by alias.
The gateway holds the upstream credentials, so you configure secrets once.

Orchestrated by **Taskfile** (`task ...`) with secrets injected at runtime from **Proton Pass** (`./ppx` → `pp run`, the `gateway` pp agent) — no plaintext secrets on disk.

```
client (Droid/Claude Code/…) ──Bearer LITELLM_TOKEN──▶ gateway :4000 ─┬─▶ OpenRouter GLM 5.2 (z-ai/glm-5.2)
                                                                          ├─▶ Modal GLM 5.2  (glm-5.2-modal; proxy-auth)
                                                                          ├─▶ local vLLM :8000 (4090)
                                                                          ├─▶ Ternary Bonsai 27B :8001 (4090, session-only)
                                                                          └─▶ DeepSeek direct / OpenRouter catalog
```

## Why Taskfile + Proton Pass

- **Taskfile** is the single entrypoint (matches the rest of `~/my`): `task up`, `task test`, `task ternary:up`, etc. It encodes the multi-step workflow so you don't memorize podman/curl invocations.
- **Proton Pass** keeps `LITELLM_TOKEN`, the Modal token pair, etc. out of plaintext.
  `ppx` resolves the `.env.pp` manifest (pass:// refs into vault `dtm-llm`, under the least-privilege `gateway` agent — see the pp-secrets skill) into the process environment at call time and nothing sensitive is written to disk.

## Requirements

`task`, `podman` (+ NVIDIA CDI for vLLM), `op` (signed in), `jq`, `curl` — all present on this machine.

## Layout

| Path                                                                                      | Purpose                                                                |
| ----------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `Taskfile.yaml`                                                                           | The entrypoint. Run `task` to list everything.                         |
| `config.yaml`                                                                             | LiteLLM model definitions (the routing table).                         |
| `compose.yaml`                                                                            | Gateway container (podman, host networking).                           |
| `gw-start`                                                                                | Readiness-gated full launch with explicit degraded fallbacks.          |
| `run-litellm.sh`                                                                          | Native (uv) alternative to the container.                              |
| `claude-gateway.sh`                                                                       | `task claude` wrapper (one-shot `-p`; PTY fallback for interactive).   |
| `claude-glm.sh`                                                                           | Sourceable `claude-glm` shell function (recommended interactive path). |
| `discover-modal-model.sh`, `test-gateway.sh`, `test-modal-direct.sh`, `test-anthropic.sh` | Helpers invoked by tasks.                                              |
| `vllm/`                                                                                   | Generic local vLLM on the 4090 (compose + sizing notes).               |
| `ternary/`                                                                                | Guarded Ternary profile, user unit, and session contract.              |
| `factory/settings.snippet.json`                                                           | What gets merged into `~/.factory/settings.json`.                      |

## One-time setup

1. **Create the Proton Pass items** in the `dtm-llm` vault.
2. **Add their `pass://` refs to `.env.pp`** as `[NAME]_TOKEN` env names (e.g., `LITELLM_TOKEN`, `OPENROUTER_TOKEN`); non-secret coords go in the committed `.env`.
3. **Verify references resolve** (prints no secret values):
   ```bash
   task secrets:check
   ```
4. **Discover the Modal model id** and paste it into `config.yaml` (`glm-5.2` entry, `model: openai/<id>`):
   ```bash
   task discover
   ```
5. **Enable boot persistence** so a reboot re-launches the gateway:
   ```bash
   task boot:install
   ```
   Installs a systemd `--user` unit (`llm-gateway.service`, symlinked from this repo) that runs `gw-start` at boot.
   The container carries `restart: unless-stopped` for in-session crashes; this unit covers the *reboot* case, which rootless podman does not handle on its own.
   `task boot:status` shows its state. `task boot:uninstall` disables and removes
   the unit without stopping an already-running gateway container; use `task down`
   when you also intend to stop the service.
   Its primary path is Proton Pass — a signed-out `op` does not affect it.

## Usage

```bash
task                 # list all tasks
task up              # start the gateway (secrets injected via ppx)
task logs            # follow either the full or degraded named container
task restart         # recreate after editing config.yaml
task down            # stop either the full Compose or degraded named container

task test            # smoke-test glm-5.2 through the gateway
task test -- local-bonsai-27b  # test an active guarded Ternary session
task test:modal      # hit the Modal endpoint directly (bypass gateway)
```

`task up` and `task restart` report full mode only after the live health endpoint responds.
If the database-backed container cannot become ready, `gw-start` removes it and starts the non-database image through Proton Pass; 1Password is the final secret-source fallback.
Both degraded paths are labeled explicitly and serve models without database-backed virtual keys or spend logging.

## Telemetry

Every full, degraded, and native launcher sources `otel-env` and sends OpenTelemetry v2 traces and metrics to the rootless fleet Collector on loopback port `4318`.
The signal covers gateway route/model/provider, duration, status, finish reason, streaming mode, token counts, and calculated cost.
It does not capture prompts, responses, tool descriptions or schemas, API-key hashes, LiteLLM call IDs, caller metadata or IP addresses, request paths, or exception messages.
`turn_off_message_logging: true`, `no_content` capture, empty baggage promotion lists, and disabled legacy compatibility provide producer-side defense in depth; the Collector's closed allowlist is the final privacy boundary.
The Collector is not a gateway dependency, so an exporter outage does not take inference offline.
LiteLLM's unrelated product telemetry remains disabled by `telemetry: false`.

`task up` and `task restart` load the policy automatically.
For direct Compose use, source it first: `source ./otel-env && ./ppx podman compose up -d`.

Native (no container):

```bash
task up:native       # runs LiteLLM via uv under ppx
```

### Ternary Bonsai advisor session (4090)

The quality-floor advisor route is explicit and session-bounded.
It checks immutable artifacts and GPU admission before launch, remains disabled at boot, and is forcibly stopped after six hours:

```bash
task ternary:preflight
task ternary:up
task ternary:status
task test -- local-bonsai-27b
task ternary:down
```

See `ternary/README.md` for the exact safety and Colab-backend boundary.

### Generic local vLLM (4090)

Bring it up only when you want the independent local-coder lane (see `vllm/README.md` for model sizing and tool-call parsers):

```bash
task vllm:up
task vllm:logs
task vllm:down
```

`vllm/config.env` is the generic lane's committed non-secret launch profile.
It is not an advisor or critic route.
`task vllm:up` passes that file explicitly; `ppx` separately loads the gateway's committed `.env` coordinates and resolves `.env.pp` secrets through Proton Pass.
There is no `.env.op` vLLM path.

## Droid wiring

`~/.factory/settings.json` has four custom models pointing at the gateway (mirror of `factory/settings.snippet.json`).
All four authenticate with `${LITELLM_TOKEN}`, read from Droid's environment — so launch Droid with it injected from Proton Pass.
The entries' short `model` values are LiteLLM aliases; Factory defaults and `--model` arguments use their `custom:...` IDs.
`sync-agents --agent droid` owns this boundary: it repairs any literal `apiKey` on local gateway models back to the environment reference while preserving unrelated Factory settings.

**Interactive (recommended): the `droid-glm` shell function.** Sources the master key from Proton Pass (a one-shot `ppx` fetch under the `gateway` agent) and runs `droid` as a direct child of your terminal.
Each `ppx` invocation has its own short-lived pass-cli session database, and login/resolution failures remain visible on stderr:

```bash
echo 'source ~/my/apps/model/gateway/droid-glm.sh' >> ~/.bashrc   # or ~/.zshrc
# then, in a new shell:
droid-glm                                             # interactive, session default = GLM/Wafer
droid-glm --model 'custom:Local-Coder-[4090]-0'        # local vLLM
droid-glm --model 'custom:DeepSeek-V4-[Flash]-0'       # OpenRouter V4 Flash
droid-glm --model 'custom:DeepSeek-V4-[Pro]-0'         # OpenRouter V4 Pro
```

**One-shot / scripted: `task droid`.** Uses `ppx` for the secret:

```bash
cd ~/my/apps/model/gateway
task up                           # start the gateway (if not already running)
task droid                        # interactive (uses the configured custom GLM default)
```

Inside Droid, `/model` shows the shortened labels "GLM 5.2 [Wafer]", "Local Coder [4090]", "DeepSeek Flash", and "DeepSeek Pro".

Other tools use the gateway aliases directly: base URL `http://localhost:4000/v1`, API key = `LITELLM_TOKEN`, model = `glm-5.2` / `local-coder` / `deepseek-v4-flash` / `deepseek-v4-pro` / `openrouter/<provider>/<model>`.

## Other harnesses (one endpoint, many tools)

The gateway is the **normalization layer** — there is no separate framework to adopt.
LiteLLM exposes two API surfaces on the same `:4000` port, and every harness speaks one of them:

| Surface                                  | URL                                      | Spoken by                                                     |
| ---------------------------------------- | ---------------------------------------- | ------------------------------------------------------------- |
| **OpenAI Chat Completions**              | `http://localhost:4000/v1`               | Droid, opencode, Kilo, Dirac, Warp\*, Cursor, Cline, Codex, … |
| **Anthropic Messages** (auto-translated) | `http://localhost:4000` → `/v1/messages` | Claude Code                                                   |

So "point them at one GLM 5.2 endpoint" = point them at the gateway and select the `glm-5.2` alias.
The credential everywhere is your `LITELLM_TOKEN`; the gateway holds the real Modal/vLLM/OpenRouter secrets.
Summary:

| Harness         | Mechanism                                     | Clean?                          |
| --------------- | --------------------------------------------- | ------------------------------- |
| **opencode**    | JSON provider (`@ai-sdk/openai-compatible`)   | yes                             |
| **Kilo Code**   | "OpenAI Compatible" provider in UI            | yes                             |
| **Dirac**       | `--provider <baseURL>` + custom-key env var   | yes                             |
| **Claude Code** | `ANTHROPIC_BASE_URL` + `ANTHROPIC_AUTH_TOKEN` | yes (LiteLLM translates)        |
| **Warp**        | Custom inference endpoint                     | needs a **public** URL (tunnel) |
| **amp**         | —                                             | no native BYOK/custom endpoint  |

### opencode

`~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "litellm": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "LiteLLM",
      "options": { "baseURL": "http://localhost:4000/v1" },
      "models": {
        "glm-5.2": { "name": "GLM 5.2 (Modal)" },
        "local-coder": { "name": "Local Coder (vLLM)" }
      }
    }
  }
}
```

Launch under `ppx` so the key is available, then `/connect` → provider `LiteLLM` → paste your `LITELLM_TOKEN`; pick the model with `/models`:

```bash
./ppx bash -c 'OPENCODE_LITELLM_KEY=$LITELLM_TOKEN opencode'
```

The model keys must match the `model_name` values in `config.yaml`.
If a tool sends a `reasoningSummary` param and you hit an "unknown parameter" error, add `additional_drop_params: ["reasoningSummary"]` to that model in `config.yaml`.

### Kilo Code (VS Code / CLI)

Settings → provider **OpenAI Compatible**:

- **Base URL**: `http://localhost:4000/v1`
- **API Key**: your `LITELLM_TOKEN`
- **Model**: `glm-5.2` (use the "custom/unlisted model" field; set context window to GLM 5.2's, e.g. 128k+).

### Dirac

Dirac treats `--provider` as a base URL when it's a URL, with the key in `OPENAI_COMPATIBLE_CUSTOM_KEY`:

```bash
./ppx bash -c \
  'OPENAI_COMPATIBLE_CUSTOM_KEY=$LITELLM_TOKEN dirac --provider http://localhost:4000/v1 --model glm-5.2 "your task"'
```

(`dirac auth` can persist this instead of passing flags each run.)

### Claude Code (the tricky one)

Claude Code speaks **Anthropic's Messages API**, not OpenAI — but LiteLLM auto-translates Anthropic ↔ OpenAI on `/v1/messages`, so it works against the *same* gateway with no extra config.

**Interactive (recommended): the `claude-glm` shell function.** `task`/`pp run` forward stdin bytes but not its TTY-ness, so a bare `task claude` makes claude think it's non-interactive and error in `--print` mode.
The `claude-glm` function avoids that by reading just the master key via `op read` and running `claude` as a direct child of your terminal (full TUI, correct terminal size).
Source it once in your shell rc:

```bash
echo 'source ~/my/apps/model/gateway/claude-glm.sh' >> ~/.bashrc   # or ~/.zshrc
# then, in a new shell:
claude-glm                       # interactive, model = glm-5.2 (via OpenRouter)
claude-glm -p "fix the tests"    # one-shot (print) mode
claude-glm --model glm-5.2-modal # alternate alias; any other claude flags work too
```

**One-shot / scripted: `task claude`.** Fine for `-p` use; for no-arg interactive it allocates a PTY via `python3` as a fallback (works, but terminal size may be off — prefer `claude-glm` for real sessions):

```bash
task claude -- -p "fix the tests"
task claude -- --model glm-5.2-modal -p "..."
```

Both paths set the same env vars (`claude-gateway.sh` is the `task claude` wrapper; `claude-glm.sh` is the function).
Doing it by hand is equivalent to:

```bash
./ppx bash -c '
  export ANTHROPIC_BASE_URL="http://localhost:4000"
  export ANTHROPIC_AUTH_TOKEN="$LITELLM_TOKEN"
  export ANTHROPIC_SMALL_FAST_MODEL="glm-5.2"
  export CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1
  claude --model glm-5.2
'
```

- Point `ANTHROPIC_BASE_URL` at the gateway *root* (no `/v1`); Claude Code appends `/v1/messages` itself.
- `ANTHROPIC_SMALL_FAST_MODEL` **must** be a real gateway alias — once `ANTHROPIC_BASE_URL` is set, *all* Claude Code traffic (including background "haiku" calls) goes through the gateway, so the default model name would 404.
  Default is `glm-5.2`; set it to `deepseek-chat` to save quota on background work.
- `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1` (Claude Code ≥ v2.1.129) populates the `/model` picker from `GET /v1/models`, listing each alias as "From gateway".
- Smoke-test the surface any time with `task test:anthropic`.

### Warp (caveat: requires a public URL)

Warp supports custom OpenAI-compatible endpoints (**Settings → search "inference endpoint"** → base URL + key + model id `glm-5.2`), **but Warp routes inference through its own backend servers and rejects `localhost`/private addresses.** A local `:4000` gateway will not work as-is.
To use it you must expose the gateway at a public HTTPS URL, e.g.:

```bash
cloudflared tunnel --url http://localhost:4000     # or: ngrok http 4000
# then use the https://<random>.trycloudflare.com/v1 URL in Warp
```

Because requests then transit the public internet (and Warp's servers), keep the `LITELLM_TOKEN` strong and treat the tunnel as exposed.
If you don't want to publish the gateway, Warp is not a clean fit — prefer BYOK or the other harnesses.

### amp (not cleanly supported)

Sourcegraph **removed BYOK / Isolated Mode** and does not let you point amp at an arbitrary self-hosted OpenAI/Anthropic endpoint; amp manages inference itself.
The only ways to route amp at your GLM 5.2 endpoint are community Anthropic-masquerading proxies (e.g. CLIProxyAPI, vibeproxy) that intercept amp's upstream traffic — these are brittle, unofficial, and run counter to amp's direction, so they're **not recommended**.
Use one of the harnesses above for GLM 5.2 and keep amp for its managed frontier models.

## How secret injection flows

`task up` runs `./ppx podman compose up -d` (via the Taskfile).
`ppx` logs in as the `gateway` pp agent using a unique session directory, cleans that regenerable state on exit, and injects the `.env.pp` values into the `podman compose` process; `compose.yaml` passes those through to the container via its `environment:` list; LiteLLM reads them through the `os.environ/...` references in `config.yaml`.
The same applies to the helper scripts and the native run.

## Notes & caveats

- **Podman host networking**: the gateway listens on the host `:4000` and reaches local vLLM at `localhost:8000`, so no `host.docker.internal` juggling.
  CDI provides the GPU to vLLM (`nvidia.com/gpu=0`).
- **Database budget**: every launcher uses one LiteLLM worker and `database_connection_pool_limit: 2`, for an aggregate ceiling of two Prisma connections from this gateway.
  The shared Postgres tenant needs headroom for other services; do not raise either number without measuring the whole budget.
  Connect/call timeouts fail visibly, and the five-minute socket timeout releases idle or stalled connections.
- **Readiness**: a running `llm-gateway` container is not proof of service.
  Verify `http://127.0.0.1:4000/health/liveliness`; fleet host telemetry also reports the fixed listener as `service.endpoint.available`.
- **Modal model id is literal** in `config.yaml` (LiteLLM can't env-substitute inside `model:`); rerun `task discover` if you redeploy under a new id.
- **Modal cold starts**: scale-to-zero means the first request after idle can be slow; `request_timeout` is set to 600s.
  Configure keep-warm on Modal if needed.
- **Tool-call parser** must match each local model family — see `vllm/README.md`.
- **Secrets**: Rotate by updating the Proton Pass items (owner session).
  Keep secrets out of task logs; compare values by hash, never print them.

```
```
