# Ternary Bonsai 27B session service

This is the local, quality-floor runtime for active advisor/critic sessions.
It is deliberately not enabled at boot and has no `[Install]` target.
The operator or an agent starts it for a review session and stops it afterward; systemd forcibly ends any forgotten session after six hours.

`mymodel.ternary` is the single source for immutable artifact paths, hashes, and the pinned Prism revision; `config.env` contains only the operational session bounds.
The launcher verifies the exact opened model and executable inodes, trusted runtime-library roots, a 16 GiB free-VRAM floor, an idle GPU compute lane, and a free loopback socket before exec.
The raw endpoint binds only to `127.0.0.1:8001`; LiteLLM exposes it as `local-bonsai-27b`.

The trust boundary is a single-principal workstation.
The committed loopback token prevents accidental cross-wiring; it is not isolation from another process running as the operator.
The project venv and its CUDA/NCCL packages are trusted, package-managed inputs.
The service hides the rest of the home tree and passes only an explicit non-secret environment allowlist.

The server admits one request at a time.
Its full 262,144-token model context, 65,536-token reasoning budget, 30-minute request deadline, disabled prompt cache, cgroup memory bounds, process-group kill policy, and six-hour session ceiling prevent silent unlimited work without turning normal long reviews into wasted inferences.
Application replay remains checkpointed and resumable; a deadline or interrupted service is never counted as a successful review.

Corpus independently supervises each local merge-gate review in a dedicated process group with a one-hour default ceiling.
The exact stage receipt prevents automatic replay after a timeout; for an operator-attached Ternary session that intentionally needs longer, raise the finite `CORPUS_CRITIC_REVIEW_TIMEOUT_SECONDS` ceiling for that invocation and keep this service's 30-minute per-request bound unchanged.

```bash
task -d gateway ternary:preflight
task -d gateway ternary:up
task -d gateway ternary:status
task -d gateway ternary:logs
task -d gateway ternary:down
```

`ternary:up` installs a user-unit symlink and starts it, but never enables it.
The status task shows both systemd state and the model's live health endpoint.
After changing the profile, run `systemctl --user daemon-reload` through `ternary:install` and repeat the preflight.

MEMY-706 also owns the operator-attached Colab A100 backend boundary: it may implement the same `ternary-bonsai-27b` OpenAI-compatible contract when the local 4090 is insufficient.
Backend selection remains explicit for each active session; this service never creates or keeps cloud runtimes alive.
