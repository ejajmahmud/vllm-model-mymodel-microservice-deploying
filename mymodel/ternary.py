"""Launch the pinned Ternary Bonsai 27B runtime for an active operator session.

The worker fails closed on artifact drift, runtime drift, competing GPU compute, insufficient
VRAM, or an occupied loopback port. It deliberately depends only on ``pydantic`` + stdlib so
the safety boundary remains usable while the larger model stack is being repaired.
"""

############
### HEAD ###
############
### STANDARD
from __future__ import annotations

import argparse as ap
import contextlib
import hashlib
import os
import socket
import subprocess as sbp
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

### EXTERNAL
import pydantic as pyd


############
### DATA ###
############
#: Pinned PrismML source and executable locations.
RUNTIME_ROOT = Path('/home/robbd/.local/share/prism-bonsai/llama.cpp')
BINARY_PATH = RUNTIME_ROOT / 'build/bin/llama-server'
MODEL_PATH = Path('/home/robbd/.local/share/prism-bonsai/models/Ternary-Bonsai-27B-Q2_0.gguf')
CUDA_LIB_PATH = Path('/home/robbd/my/apps/model/.venv/lib/python3.13/site-packages/nvidia/cu13/lib')
NCCL_LIB_PATH = Path('/home/robbd/my/apps/model/.venv/lib/python3.13/site-packages/nvidia/nccl/lib')

#: Pinned PrismML runtime source revision.
RUNTIME_COMMIT = '7529fdaaf99ffdc5ca71ace9c7409a56b27ad92f'

#: Pinned local executable digest.
BINARY_SHA256 = 'b545bbed33bf821a14a260c59f26a75ecacd10e13f3dd558ca0c49adf674fd04'

#: Pinned Ternary Bonsai 27B Q2_0 artifact digest.
MODEL_SHA256 = '868c11714cf8fe47f5ec9eeb2be0ab1a337112886f92ee0ede6b855c4fa31757'

#: Display processes that may hold a tiny CUDA context without owning the compute lane.
DISPLAY_COMPUTE_PROCESSES = frozenset({'kwin_wayland', 'Xorg'})

#: Non-secret process state the native runtime is allowed to inherit.
PASSTHROUGH_ENVIRONMENT = (
    'CUDA_CACHE_PATH',
    'HOME',
    'LANG',
    'LC_ALL',
    'LOGNAME',
    'PATH',
    'TMPDIR',
    'USER',
    'XDG_CACHE_HOME',
)


def _env(name: str, default: str) -> str:
    """Read one launch-profile override."""
    return os.environ.get(name, default)


############
### BODY ###
############
class Worker(pyd.BaseModel):
    """Validate and execute one session-bounded Ternary Bonsai server."""

    runtime_root: Path = RUNTIME_ROOT
    binary: Path = BINARY_PATH
    model: Path = MODEL_PATH
    cuda_lib: Path = CUDA_LIB_PATH
    nccl_lib: Path = NCCL_LIB_PATH
    runtime_commit: str = RUNTIME_COMMIT
    binary_sha256: str = BINARY_SHA256
    model_sha256: str = MODEL_SHA256
    alias: str = pyd.Field(
        default_factory=lambda: _env('TERNARY_MODEL_ALIAS', 'ternary-bonsai-27b')
    )
    host: str = pyd.Field(default_factory=lambda: _env('TERNARY_HOST', '127.0.0.1'))
    port: int = pyd.Field(default_factory=lambda: int(_env('TERNARY_PORT', '8001')))
    context_tokens: int = pyd.Field(
        default_factory=lambda: int(_env('TERNARY_CONTEXT_TOKENS', '262144'))
    )
    parallel: int = pyd.Field(default_factory=lambda: int(_env('TERNARY_PARALLEL', '1')))
    reasoning_budget: int = pyd.Field(
        default_factory=lambda: int(_env('TERNARY_REASONING_BUDGET', '65536'))
    )
    request_timeout: int = pyd.Field(
        default_factory=lambda: int(_env('TERNARY_REQUEST_TIMEOUT', '1800'))
    )
    min_gpu_free_mib: int = pyd.Field(
        default_factory=lambda: int(_env('TERNARY_MIN_GPU_FREE_MIB', '16000'))
    )
    api_key: str = pyd.Field(
        default_factory=lambda: _env('LOCAL_GGUF_TOKEN', 'local-bonsai-key'),
        repr=False,
    )

    # -------------------
    # `-` Private Methods
    # -------------------
    @staticmethod
    def _sha256(path: Path) -> str:
        """Hash a potentially large artifact without reading it into memory."""
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while block := stream.read(8 * 1024 * 1024):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _sha256_fd(file_descriptor: int) -> str:
        """Hash an already-open inode and rewind it for the runtime."""
        digest = hashlib.sha256()
        os.lseek(file_descriptor, 0, os.SEEK_SET)
        while block := os.read(file_descriptor, 8 * 1024 * 1024):
            digest.update(block)
        os.lseek(file_descriptor, 0, os.SEEK_SET)
        return digest.hexdigest()

    @staticmethod
    def _run(*args: str) -> sbp.CompletedProcess[str]:
        """Run one read-only preflight probe."""
        return sbp.run(args, check=True, capture_output=True, text=True)

    @staticmethod
    def _require_trusted_directory(path: Path) -> None:
        """Reject runtime-library roots writable by another local principal."""
        metadata = path.stat()
        if metadata.st_uid not in {0, os.getuid()}:
            raise RuntimeError(f'runtime library directory has an unexpected owner: {path}')
        if metadata.st_mode & 0o022:
            raise RuntimeError(f'runtime library directory is group/world writable: {path}')

    def _port_is_free(self) -> bool:
        """Return whether the exact loopback socket can be bound."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((self.host, self.port))
            except OSError:
                return False
        return True

    def _probe(self) -> bool:
        """Return whether the runtime's unauthenticated health endpoint is ready."""
        try:
            with urllib.request.urlopen(
                f'http://{self.host}:{self.port}/health',
                timeout=2,
            ) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError):
            return False

    # ------------------
    # `*` Public Methods
    # ------------------
    def argv(self, model_path: str | None = None) -> list[str]:
        """Build the reviewed one-slot, bounded-reasoning server command."""
        return [
            str(self.binary),
            '--model',
            model_path or str(self.model),
            '--alias',
            self.alias,
            '--host',
            self.host,
            '--port',
            str(self.port),
            '--ctx-size',
            str(self.context_tokens),
            '--n-gpu-layers',
            'all',
            '--flash-attn',
            'on',
            '--cache-type-k',
            'q8_0',
            '--cache-type-v',
            'q8_0',
            '--cache-ram',
            '0',
            '--parallel',
            str(self.parallel),
            '--threads-http',
            '4',
            '--timeout',
            str(self.request_timeout),
            '--reasoning',
            'on',
            '--reasoning-format',
            'deepseek',
            '--reasoning-budget',
            str(self.reasoning_budget),
        ]

    def environment(self, source: Mapping[str, str] | None = None) -> dict[str, str]:
        """Build a minimal child environment without gateway credentials."""
        parent = source if source is not None else os.environ
        environment = {key: parent[key] for key in PASSTHROUGH_ENVIRONMENT if key in parent}
        environment.setdefault('PATH', '/usr/bin:/bin')
        environment['LD_LIBRARY_PATH'] = ':'.join(
            (str(self.binary.parent), str(self.cuda_lib), str(self.nccl_lib))
        )
        environment['LLAMA_API_KEY'] = self.api_key
        return environment

    def preflight(self) -> None:
        """Fail closed unless immutable inputs and the GPU admission gate hold."""
        if self.host != '127.0.0.1':
            raise RuntimeError(f'Ternary host must remain loopback, got {self.host!r}')
        if self.parallel != 1:
            raise RuntimeError(f'Ternary parallelism must remain 1, got {self.parallel}')
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK):
            raise RuntimeError(f'llama-server is missing or not executable: {self.binary}')
        if not self.model.is_file():
            raise RuntimeError(f'Ternary model is missing: {self.model}')
        for library_dir in (self.binary.parent, self.cuda_lib, self.nccl_lib):
            if not library_dir.is_dir():
                raise RuntimeError(f'runtime library directory is missing: {library_dir}')
            self._require_trusted_directory(library_dir)
        if (actual := self._sha256(self.binary)) != self.binary_sha256:
            raise RuntimeError(
                f'binary SHA-256 mismatch: expected {self.binary_sha256}, got {actual}'
            )
        if (actual := self._sha256(self.model)) != self.model_sha256:
            raise RuntimeError(
                f'model SHA-256 mismatch: expected {self.model_sha256}, got {actual}'
            )
        actual_commit = self._run(
            'git', '-C', str(self.runtime_root), 'rev-parse', 'HEAD'
        ).stdout.strip()
        if actual_commit != self.runtime_commit:
            raise RuntimeError(
                f'runtime commit mismatch: expected {self.runtime_commit}, got {actual_commit}'
            )
        free_output = self._run(
            'nvidia-smi',
            '--query-gpu=memory.free',
            '--format=csv,noheader,nounits',
        ).stdout
        free_lines = [line.strip() for line in free_output.splitlines() if line.strip()]
        if not free_lines:
            raise RuntimeError('nvidia-smi returned no GPU free-memory values')
        try:
            free_mib = min(int(line) for line in free_lines)
        except ValueError as exc:
            raise RuntimeError(
                f'nvidia-smi returned invalid free-memory data: {free_lines!r}'
            ) from exc
        if free_mib < self.min_gpu_free_mib:
            raise RuntimeError(
                f'GPU free memory {free_mib} MiB is below the '
                f'{self.min_gpu_free_mib} MiB admission floor'
            )
        compute = self._run(
            'nvidia-smi',
            '--query-compute-apps=pid,process_name',
            '--format=csv,noheader',
        ).stdout.strip()
        occupants = []
        for line in compute.splitlines():
            _pid, separator, process = line.partition(',')
            if not separator:
                raise RuntimeError(f'nvidia-smi returned invalid compute-process data: {line!r}')
            if Path(process.strip()).name not in DISPLAY_COMPUTE_PROCESSES:
                occupants.append(line)
        if occupants:
            raise RuntimeError('GPU compute is already occupied:\n' + '\n'.join(occupants))
        if not self._port_is_free():
            raise RuntimeError(f'loopback port {self.host}:{self.port} is already occupied')
        print('[ternary-service]')
        print(f'  model    : {self.model}')
        print(f'  runtime  : {self.runtime_commit}')
        print(f'  endpoint : http://{self.host}:{self.port}/v1')
        print(f'  GPU free : {free_mib} MiB')
        print('  admission: ok')

    def serve(self) -> None:
        """Exec the exact verified binary against the exact verified model inode."""
        self.preflight()
        flags = os.O_RDONLY | getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_NOFOLLOW', 0)
        with contextlib.ExitStack() as opened:
            binary_fd = os.open(self.binary, flags)
            opened.callback(os.close, binary_fd)
            model_fd = os.open(self.model, flags)
            opened.callback(os.close, model_fd)
            if (actual := self._sha256_fd(binary_fd)) != self.binary_sha256:
                raise RuntimeError(
                    f'opened binary SHA-256 mismatch: expected {self.binary_sha256}, got {actual}'
                )
            if (actual := self._sha256_fd(model_fd)) != self.model_sha256:
                raise RuntimeError(
                    f'opened model SHA-256 mismatch: expected {self.model_sha256}, got {actual}'
                )
            if os.execve not in os.supports_fd:
                raise RuntimeError('this platform cannot exec a verified file descriptor')
            os.set_inheritable(model_fd, True)
            os.execve(binary_fd, self.argv(f'/proc/self/fd/{model_fd}'), self.environment())

    def status(self) -> bool:
        """Print and return the authoritative runtime health."""
        healthy = self._probe()
        print('[ternary-service]')
        print(f'  endpoint : http://{self.host}:{self.port}/v1')
        print(f'  healthy  : {str(healthy).lower()}')
        return healthy

    def wait(self, timeout: float) -> None:
        """Wait for readiness within one explicit startup deadline."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._probe():
                print('[ternary-service]')
                print(f'  ready     : http://{self.host}:{self.port}/v1')
                return
            time.sleep(1)
        raise RuntimeError(f'Ternary service did not become ready within {timeout:g}s')


############
### MAIN ###
############
def _cli(*vargs: str) -> ap.Namespace:
    """Parse the session-service command."""
    parser = ap.ArgumentParser(description='Guard the local Ternary Bonsai 27B runtime.')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('preflight', help='Validate immutable inputs and GPU admission.')
    commands.add_parser('serve', help='Validate and exec the pinned llama-server.')
    commands.add_parser('status', help='Report health from the loopback endpoint.')
    wait = commands.add_parser('wait', help='Wait for the loopback endpoint to become ready.')
    wait.add_argument('--timeout', type=float, default=120, help='Startup deadline in seconds.')
    return parser.parse_args(vargs or None)


def main(*vargs: str) -> None:
    """Module entrypoint."""
    args = _cli(*vargs)
    worker = Worker()
    if args.command == 'preflight':
        worker.preflight()
    elif args.command == 'serve':
        worker.serve()
    elif args.command == 'status':
        if not worker.status():
            raise SystemExit(1)
    elif args.command == 'wait':
        worker.wait(args.timeout)


if __name__ == '__main__':
    main()
