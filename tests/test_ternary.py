"""Contracts for the session-bounded Ternary Bonsai service."""

############
### HEAD ###
############
### STANDARD
from __future__ import annotations

import hashlib
import os
import subprocess as sbp
from pathlib import Path

### EXTERNAL
import pytest as pyt

### INTERNAL
from mymodel import ternary


############
### DATA ###
############
ROOT = Path(__file__).parents[1]
GATEWAY = ROOT / 'gateway'
TERNARY = GATEWAY / 'ternary'


############
### BODY ###
############
def _sha256(path: Path) -> str:
    """Return a small fixture's digest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _worker(tmp_path: Path) -> ternary.Worker:
    """Build a worker whose immutable inputs live in a temporary tree."""
    runtime_root = tmp_path / 'llama.cpp'
    runtime_bin = runtime_root / 'build' / 'bin'
    cuda_lib = tmp_path / 'cuda'
    nccl_lib = tmp_path / 'nccl'
    runtime_bin.mkdir(parents=True)
    cuda_lib.mkdir()
    nccl_lib.mkdir()
    binary = runtime_bin / 'llama-server'
    model = tmp_path / 'ternary.gguf'
    binary.write_bytes(b'binary')
    binary.chmod(0o755)
    model.write_bytes(b'model')
    return ternary.Worker(
        runtime_root=runtime_root,
        binary=binary,
        model=model,
        cuda_lib=cuda_lib,
        nccl_lib=nccl_lib,
        runtime_commit='7529fdaa',
        binary_sha256=_sha256(binary),
        model_sha256=_sha256(model),
    )


class TestLaunchContract:
    """Keep the local model identity, bounds, and ingress exact."""

    def test_argv_is_loopback_single_slot_and_reasoning_bounded(self, tmp_path: Path) -> None:
        worker = _worker(tmp_path)

        argv = worker.argv()

        assert argv[0] == str(worker.binary)
        assert argv[argv.index('--alias') + 1] == 'ternary-bonsai-27b'
        assert argv[argv.index('--host') + 1] == '127.0.0.1'
        assert argv[argv.index('--port') + 1] == '8001'
        assert argv[argv.index('--ctx-size') + 1] == '262144'
        assert argv[argv.index('--parallel') + 1] == '1'
        assert argv[argv.index('--reasoning-budget') + 1] == '65536'
        assert argv[argv.index('--timeout') + 1] == '1800'
        assert '--api-key' not in argv

    def test_environment_exposes_libraries_and_key_without_argv_leak(self, tmp_path: Path) -> None:
        worker = _worker(tmp_path)

        environment = worker.environment(
            {
                'PATH': '/usr/bin',
                'LD_LIBRARY_PATH': '/tmp/tainted',
                'LITELLM_TOKEN': 'must-not-cross-boundary',
                'OPENROUTER_API_KEY': 'must-not-cross-boundary',
            }
        )

        assert environment['LLAMA_API_KEY'] == 'local-bonsai-key'
        assert 'LITELLM_TOKEN' not in environment
        assert 'OPENROUTER_API_KEY' not in environment
        assert environment['LD_LIBRARY_PATH'].split(':') == [
            str(worker.binary.parent),
            str(worker.cuda_lib),
            str(worker.nccl_lib),
        ]

    def test_open_file_hash_uses_the_pinned_inode(self, tmp_path: Path) -> None:
        worker = _worker(tmp_path)
        descriptor = os.open(worker.model, os.O_RDONLY)
        try:
            replacement = tmp_path / 'replacement.gguf'
            replacement.write_bytes(b'replacement path')
            replacement.replace(worker.model)
            assert worker._sha256_fd(descriptor) == worker.model_sha256
        finally:
            os.close(descriptor)

    def test_model_open_failure_closes_the_binary_fd(
        self, tmp_path: Path, monkeypatch: pyt.MonkeyPatch
    ) -> None:
        worker = _worker(tmp_path)
        closed: list[int] = []
        calls = 0

        def fake_open(path: Path, flags: int) -> int:
            nonlocal calls
            calls += 1
            if calls == 1:
                return 71
            raise PermissionError(path)

        monkeypatch.setattr(ternary.Worker, 'preflight', lambda self: None)
        monkeypatch.setattr(ternary.os, 'open', fake_open)
        monkeypatch.setattr(ternary.os, 'close', closed.append)

        with pyt.raises(PermissionError):
            worker.serve()

        assert closed == [71]


class TestPreflight:
    """Fail closed before the expensive runtime owns the GPU."""

    def test_preflight_accepts_exact_artifacts_and_idle_gpu(
        self, tmp_path: Path, monkeypatch: pyt.MonkeyPatch
    ) -> None:
        worker = _worker(tmp_path)
        responses = iter(
            (
                sbp.CompletedProcess([], 0, stdout='7529fdaa\n', stderr=''),
                sbp.CompletedProcess([], 0, stdout='22000\n', stderr=''),
                sbp.CompletedProcess([], 0, stdout='3458, /usr/bin/kwin_wayland\n', stderr=''),
            )
        )
        monkeypatch.setattr(ternary.sbp, 'run', lambda *args, **kwargs: next(responses))
        monkeypatch.setattr(ternary.Worker, '_port_is_free', lambda self: True)

        worker.preflight()

    def test_preflight_rejects_artifact_drift(
        self, tmp_path: Path, monkeypatch: pyt.MonkeyPatch
    ) -> None:
        worker = _worker(tmp_path)
        worker.model.write_bytes(b'drift')
        monkeypatch.setattr(ternary.Worker, '_port_is_free', lambda self: True)

        with pyt.raises(RuntimeError, match='model SHA-256 mismatch'):
            worker.preflight()

    @pyt.mark.parametrize(
        'compute_stdout,expected_match',
        [
            ('4321, vllm\n', 'GPU compute is already occupied'),
            ('driver warning', 'invalid compute-process data'),
        ],
        ids=['competing-process', 'invalid-probe'],
    )
    def test_preflight_rejects_bad_compute_probe(
        self,
        tmp_path: Path,
        monkeypatch: pyt.MonkeyPatch,
        compute_stdout: str,
        expected_match: str,
    ) -> None:
        worker = _worker(tmp_path)
        responses = iter(
            (
                sbp.CompletedProcess([], 0, stdout='7529fdaa\n', stderr=''),
                sbp.CompletedProcess([], 0, stdout='22000\n', stderr=''),
                sbp.CompletedProcess([], 0, stdout=compute_stdout, stderr=''),
            )
        )
        monkeypatch.setattr(ternary.sbp, 'run', lambda *args, **kwargs: next(responses))
        monkeypatch.setattr(ternary.Worker, '_port_is_free', lambda self: True)

        with pyt.raises(RuntimeError, match=expected_match):
            worker.preflight()

    @pyt.mark.parametrize(
        'gpu_stdout,expected_match',
        [
            ('', 'no GPU free-memory values'),
            ('12000\n', 'GPU free memory 12000 MiB'),
        ],
        ids=['empty-probe', 'insufficient-reserve'],
    )
    def test_preflight_rejects_bad_gpu_probe(
        self,
        tmp_path: Path,
        monkeypatch: pyt.MonkeyPatch,
        gpu_stdout: str,
        expected_match: str,
    ) -> None:
        worker = _worker(tmp_path)
        responses = iter(
            (
                sbp.CompletedProcess([], 0, stdout='7529fdaa\n', stderr=''),
                sbp.CompletedProcess([], 0, stdout=gpu_stdout, stderr=''),
            )
        )
        monkeypatch.setattr(ternary.sbp, 'run', lambda *args, **kwargs: next(responses))
        monkeypatch.setattr(ternary.Worker, '_port_is_free', lambda self: True)

        with pyt.raises(RuntimeError, match=expected_match):
            worker.preflight()


class TestServiceProjection:
    """Keep the reviewed runtime profile visible beside its mutable mechanism."""

    def test_profile_pins_ternary_artifacts_and_limits(self) -> None:
        profile = (TERNARY / 'config.env').read_text()

        assert ternary.MODEL_PATH.name == 'Ternary-Bonsai-27B-Q2_0.gguf'
        assert len(ternary.MODEL_SHA256) == 64
        assert len(ternary.BINARY_SHA256) == 64
        assert len(ternary.RUNTIME_COMMIT) == 40
        assert 'TERNARY_MODEL_SHA256' not in profile
        assert 'TERNARY_BINARY_SHA256' not in profile
        assert 'TERNARY_RUNTIME_COMMIT' not in profile
        assert 'TERNARY_CONTEXT_TOKENS=262144' in profile
        assert 'TERNARY_REASONING_BUDGET=65536' in profile
        assert 'TERNARY_PARALLEL=1' in profile
        assert 'Qwen3-4B' not in profile

    def test_user_unit_is_session_bounded_and_kills_the_cgroup(self) -> None:
        unit = (TERNARY / 'ternary-bonsai-27b.service').read_text()

        assert 'RuntimeMaxSec=6h' in unit
        assert 'MemoryHigh=20G' in unit
        assert 'MemoryMax=28G' in unit
        assert 'KillMode=control-group' in unit
        assert 'TimeoutStopSec=45s' in unit
        assert 'Restart=no' in unit
        assert 'ProtectHome=tmpfs' in unit
        assert 'ProtectHome=yes' not in unit
        assert 'ProtectHome=read-only' not in unit
        assert 'BindReadOnlyPaths=%h/my/apps/model/.venv' in unit
        assert 'BindReadOnlyPaths=%h/.local/share/uv/python' in unit
        assert 'BindReadOnlyPaths=%h/.local/share/prism-bonsai' in unit
        assert 'WantedBy=' not in unit

    def test_gateway_route_is_exactly_once_and_has_a_session_deadline(self) -> None:
        config = (GATEWAY / 'config.yaml').read_text()
        start = config.index('    - model_name: local-bonsai-27b')
        end = config.index('    - model_name:', start + 1)
        route = config[start:end]

        assert 'model: openai/ternary-bonsai-27b' in route
        assert 'api_base: os.environ/LOCAL_GGUF_API_BASE' in route
        assert 'api_key: os.environ/LOCAL_GGUF_API_KEY' in route
        assert 'num_retries: 0' in route
        assert 'timeout: 1860' in route

    def test_every_gateway_launcher_projects_the_loopback_route(self) -> None:
        compose = (GATEWAY / 'compose.yaml').read_text()
        fallback = (GATEWAY / 'gw-start').read_text()

        for source in (compose, fallback):
            assert 'LOCAL_GGUF_API_BASE' in source
            assert 'LOCAL_GGUF_API_KEY' in source
            assert 'http://127.0.0.1:8001/v1' in source
            assert 'local-bonsai-key' in source

    def test_unit_install_replaces_only_the_named_link_and_verifies_it(self) -> None:
        taskfile = (GATEWAY / 'Taskfile.yaml').read_text()

        assert 'ln -sfnT' in taskfile
        assert 'readlink -f' in taskfile
        assert 'ln -sf {{._0}}/ternary' not in taskfile


############
### MAIN ###
############
