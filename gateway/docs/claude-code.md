# Claude Code + the LiteLLM gateway

This is a focused runbook for wiring **Claude Code** to **GLM 5.2** through the LiteLLM gateway in this repo (`gateway/`).
It records exactly what was done and why, so you can re-derive or extend it later.
The broad "many harnesses" picture lives in `gateway/README.md`; this doc is the Claude Code specifics.

## What we wanted

Use the **Claude Code** harness with the **GLM 5.2** model, reached the same way as in other harnesses — through **OpenRouter** (provider `z-ai/glm-5.2`, branded "Wafer" in its responses).
Claude Code must not need its own upstream credentials; the gateway holds them.

## The key fact: the gateway already speaks Anthropic's format

LiteLLM proxy exposes **two** API surfaces on the same `:4000` port:

| Surface                             | URL                                      | Who speaks it      |
| ----------------------------------- | ---------------------------------------- | ------------------ |
| OpenAI Chat Completions             | `http://localhost:4000/v1`               | Droid, opencode, … |
| **Anthropic Messages** (translated) | `http://localhost:4000` → `/v1/messages` | **Claude Code**    |

LiteLLM **auto-translates** Anthropic Messages ↔ OpenAI on `/v1/messages`.
So *any* model alias in `config.yaml` is reachable from Claude Code with no extra proxy config.
The only work was: (1) point the `glm-5.2` alias at OpenRouter, and (2) point Claude Code at the gateway with the right env vars.

## What was changed, file by file

### 1. `gateway/config.yaml` — repointed `glm-5.2` to OpenRouter

The `glm-5.2` alias used to hit a self-hosted Modal endpoint (currently down / not the route we want).
It now routes through OpenRouter, matching the other harnesses:

```yaml
- model_name: glm-5.2
  litellm_params:
    model: openrouter/z-ai/glm-5.2   # literal id sent to OpenRouter
    api_key: os.environ/OPENROUTER_API_KEY
  model_info:
    mode: chat
```

The old Modal entry was **kept** (not deleted) as `glm-5.2-modal`, so it's ready when that endpoint comes back and you want to skip OpenRouter's margin:

```yaml
- model_name: glm-5.2-modal
  litellm_params:
    model: openai/GLM-5.2-FP8        # TODO: fix via `task discover` when Modal is up
    api_base: os.environ/MODAL_API_BASE
    api_key: os.environ/MODAL_DUMMY_KEY
    extra_headers:
      Modal-Key: os.environ/MODAL_KEY
      Modal-Secret: os.environ/MODAL_SECRET
```

`OPENROUTER_TOKEN` was **already** wired through 1Password Environment → `compose.yaml` environment allowlist → `os.environ/OPENROUTER_API_KEY`, so no secret-plumbing changes were needed.
(That three-file flow is the thing to check when adding a *new* secret-backed model — see `gateway/README.md` and the `llm-gateway` skill.)

Two `litellm_settings` were also added so the `/v1/messages` surface is robust for a non-Claude reasoning model: `modify_params: true` (drops `thinking` on a tool-use turn missing `thinking_blocks`, preventing multi-turn 400s) and `supports_reasoning: true` on the alias (declares the capability).
See "Reasoning (thinking) in Claude Code" below for why `reasoning_auto_summary` was deliberately left off.

### 2. `gateway/claude-gateway.sh` + `gateway/claude-glm.sh` — the launchers (new)

Two ways to launch Claude Code against the gateway, both setting the same four env vars:

- **`claude-gateway.sh`** — the `task claude` wrapper, run under
  `devrun` so `LITELLM_TOKEN` is injected from
  1Password. Good for one-shot `-p` use. For no-arg interactive it allocates a
  PTY via `python3` as a fallback (see the TTY note below).
- **`claude-glm.sh`** — a **sourceable shell function** (`claude-glm`) that reads
  the token via a one-shot `op run printenv` (resolving the value from the environment)
  and runs `claude` as a direct child of your terminal. This is
  the recommended interactive path — full TUI, correct terminal size.

**The TTY gotcha (why two launchers exist):** `task`/`op run` forward stdin bytes but not its TTY-ness, so a bare `task claude` makes claude see a non-TTY and auto-enter `--print` mode, erroring "Input must be provided either through stdin or as a prompt argument."
`claude-glm` sidesteps `op run` entirely (it only uses `op read` to fetch one value, then `exec`s claude in your own shell).
`task claude` instead falls back to `pty.spawn` when stdin isn't a TTY and the args aren't `-p`/`--print`.

The env vars both set:

| Env var                                      | Value / meaning                                                                                                                                                                                                                                  |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ANTHROPIC_BASE_URL`                         | `http://localhost:4000` — the gateway **root** (no `/v1`); Claude Code appends `/v1/messages` itself.                                                                                                                                            |
| `ANTHROPIC_AUTH_TOKEN`                       | `$LITELLM_TOKEN` — the bearer token clients use to authenticate to the gateway.                                                                                                                                                                  |
| `ANTHROPIC_SMALL_FAST_MODEL`                 | `glm-5.2` — **must** be a real alias. Once the base URL is redirected, *all* traffic (including background "haiku" calls) hits the gateway, so the default Claude model name would 404. Set to `deepseek-chat` to save quota on background work. |
| `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY` | `1` — populates the `/model` picker from `GET /v1/models` (Claude Code ≥ v2.1.129).                                                                                                                                                              |

### 3. `gateway/test-anthropic.sh` + `test:anthropic` task (new)

A smoke test that hits `/v1/messages` directly with `x-api-key` + the `anthropic-version` header — the exact surface Claude Code uses.
Run it any time to confirm the path is healthy without launching Claude Code:

```bash
task test:anthropic                 # default model glm-5.2
task test:anthropic -- glm-5.2-modal
```

### 4. `gateway/Taskfile.yaml` — two new tasks

- `task claude -- [args]` → runs `claude-gateway.sh` under `op run` (interactive
  by default; pass `-p "…"` or a prompt after `--` for one-shot).
- `task test:anthropic -- [model]` → the smoke test above.

### 5. `gateway/README.md` — updated

The model list, architecture diagram, layout table, and the Claude Code section now reflect the OpenRouter route and the `task claude` shortcut.

## How to use it

**Interactive (recommended)** — the `claude-glm` shell function.
Source it once in your shell rc, then it's always available:

```bash
echo 'source ~/my/apps/model/gateway/claude-glm.sh' >> ~/.bashrc   # or ~/.zshrc
# new shell:
claude-glm                       # interactive Claude Code on glm-5.2 (via OpenRouter)
claude-glm -p "fix the failing tests in tests/"   # one-shot
claude-glm --model glm-5.2-modal # alternate alias; any claude flag works
```

**One-shot / scripted** — `task claude` (uses `op run` for the secret):

```bash
cd ~/my/apps/model/gateway
task up                           # start the gateway (if not already running)
task claude -- -p "fix the failing tests in tests/"
task claude -- --model glm-5.2-modal -p "..."
```

> Why two paths?
> `task`/`op run` forward stdin bytes but not its TTY-ness, so a bare `task claude` (no `-p`) makes claude think it's non-interactive and error in `--print` mode ("Input must be provided…").
> `task claude` now allocates a PTY via `python3` as a fallback so the TUI launches anyway, but terminal size may be wrong.
> `claude-glm` runs `claude` as a direct child of your real terminal, so the TUI, size, and raw mode all work perfectly — prefer it for real sessions.

Inside Claude Code, `/model` lists every gateway alias as "From gateway" (thanks to the discovery flag).
Pick `glm-5.2`, `glm-5.2-modal`, `deepseek-chat`, etc.

## How to verify it works (the replication checklist)

1. **Gateway is up and serving the alias:**
   ```bash
   task test:anthropic          # expect: HTTP 200 + a short reply
   curl -s http://localhost:4000/v1/models -H "Authorization: Bearer $LITELLM_TOKEN" | jq -r '.data[].id'
   ```
2. **Claude Code can talk to it:**
   ```bash
   task claude -- -p "Reply with exactly: ok"   # expect: ok
   ```

If `test:anthropic` returns **402**, the OpenRouter account has no credits.
If it returns **404 / model-not-found**, the `glm-5.2` alias isn't in `config.yaml` or the gateway wasn't restarted after editing (`task restart`).
If Claude Code errors on background calls, `ANTHROPIC_SMALL_FAST_MODEL` isn't set to a real alias.

## How to replicate from scratch (the short version)

1. Have a model alias in `gateway/config.yaml` (here `glm-5.2` →
   `openrouter/z-ai/glm-5.2`, key from `OPENROUTER_API_KEY`).
2. Make sure its secret flows through the chain: 1Password Environment mapping,
   `compose.yaml` (the `environment:` allowlist), and `config.yaml`
   (`os.environ/VAR`). Restart with `task restart`.
3. Launch Claude Code with the four env vars above. The `task claude` wrapper
   does this for you; doing it by hand is the `bash -c` snippet in
   `gateway/README.md`'s Claude Code section.
4. Confirm with `task test:anthropic` and `task claude -- -p "…"`.

## Reasoning (thinking) in Claude Code — does it work like Opus?

Short answer: **it shows up and round-trips, but it is not the same mechanism as Opus, so it does not work "fully" the same way.** Here is the precise picture, verified against this gateway.

**What works (same as Opus, from Claude Code's point of view):**

- GLM 5.2's reasoning surfaces as Anthropic `thinking` content blocks in the
  response. Claude Code renders them as it would Opus's thinking.
- Thinking + tool use interleave correctly: GLM emits a `thinking` block then a
  `tool_use` block with `stop_reason: "tool_use"`, so agentic tool-calling turns
  that begin with reasoning work.
- The `thinking: {type: "enabled", budget_tokens: N}` request parameter Claude
  Code sends is accepted (LiteLLM's `/v1/messages` adapter maps `budget_tokens`
  to OpenRouter's `reasoning_effort` string: ≥10000→`high`, ≥5000→`medium`,
  ≥2000→`low`, \<2000→`minimal`).

**Where it differs from Opus:**

- **No signed thinking state.** Opus's `thinking` blocks carry a `signature` that
  Anthropic validates server-side; this is what lets extended thinking persist
  securely across turns and be "tamper-proof." GLM's blocks come back with
  `signature: null`. The gateway still passes them back as plaintext context, so
  reasoning carries across turns, but without Opus's cryptographic guarantees.
  Practically: reasoning is visible and useful, not encrypted/validated state.
- **`budget_tokens` does not tightly cap reasoning.** Opus respects
  `budget_tokens` as a hard ceiling on thinking. GLM 5.2 is an always-reasoning
  model: it reasons until it finishes or hits `max_tokens`, and `budget_tokens`
  only loosely maps to an effort tier. If `max_tokens` is too low, GLM spends it
  all on thinking and truncates before producing a text answer (you'll see the
  `[Wafer: response was truncated…]` notice). **Use a generous `max_tokens`**
  (e.g. ≥4096 for real work; Claude Code sets its own, which is fine).
- **No Anthropic-side reasoning validation.** Because requests go to OpenRouter,
  not Anthropic, the server-side rules that make Opus's thinking robust
  (signature checks, thinking-block-required-after-tool-use) don't apply. LiteLLM's
  `modify_params: true` (set in `config.yaml`) is the safety net: if a multi-turn
  tool-use request is missing `thinking_blocks`, LiteLLM drops `thinking` for that
  turn instead of letting the upstream 400.

**Net:** GLM 5.2 reasoning is functional in Claude Code for both chat and tool-using agentic loops — you'll see thinking and it carries across turns — but treat it as "a reasoning model exposed through Anthropic-shaped blocks," not as Opus's signed, budget-capped extended thinking.
Plan for high `max_tokens`.

## `config.yaml` settings that make this robust

These live in `litellm_settings:` / `model_info:` and are what turn the raw gateway into something Claude Code can drive reliably:

- `modify_params: true` — the important one. Auto-drops `thinking` on a
  tool-use turn whose prior assistant message lacks `thinking_blocks`, so
  multi-turn tool loops don't 400. Needed for any non-Claude reasoning model
  behind `/v1/messages`.
- `supports_reasoning: true` on the `glm-5.2` alias — declares the capability so
  `/model_group/info` and clients report it correctly.
- `drop_params: true` (already present) — silently discards params an upstream
  doesn't accept.
- **Deliberately NOT set: `reasoning_auto_summary: true`.** The LiteLLM docs
  recommend it for the `/v1/messages` adapter, but it makes LiteLLM send
  `reasoning_effort` as a `{effort, summary}` dict, which OpenRouter rejects
  (`Invalid option: expected one of "max"|"xhigh"|"high"|"medium"|"low"|"minimal"|"none"`).
  GLM 5.2 already returns reasoning as thinking blocks, so the flag is unnecessary
  here and breaks the OpenRouter path. If you ever point `glm-5.2` at a true
  OpenAI Responses-API model, revisit this.

## Notes / caveats

- **Harmless warnings**: Claude Code may warn that "connectors are disabled"
  (because a custom auth token takes precedence over your claude.ai login) and
  that "advisor disabled — base model 'glm-5.2' has no advisor rank" (because the
  alias isn't a known public Claude model). Both are expected and safe to ignore.
- **Cost**: every Claude Code request (including background small/fast calls) goes
  to OpenRouter and spends your balance. Point `ANTHROPIC_SMALL_FAST_MODEL` at a
  cheaper alias (e.g. `deepseek-chat`) to reduce that.
- **Modal alias**: `glm-5.2-modal` is kept but currently unverified (the Modal
  endpoint was returning 503). Run `task discover` and fix the `model:` id there
  before relying on it.
