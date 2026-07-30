"""Regression tests for the gateway Proton Pass runner and Droid launcher."""

############
### HEAD ###
############
### STANDARD
from __future__ import annotations

import os
import subprocess as sbp
from pathlib import Path

### EXTERNAL
import pytest as pyt


############
### DATA ###
############
ROOT = Path(__file__).resolve().parents[1]
PPX = ROOT / 'gateway' / 'ppx'
DROID_GLM = ROOT / 'gateway' / 'droid-glm.sh'


############
### BODY ###
############
def _write_executable(path: Path, text: str) -> None:
    """Write a test executable without involving a real credential provider."""
    path.write_text(text)
    path.chmod(0o755)


@pyt.fixture
def fake_pp_tools(tmp_path: Path) -> tuple[Path, Path]:
    """Return a fake tool directory and login ledger for isolated ppx tests."""
    tool_dir = tmp_path / 'bin'
    tool_dir.mkdir()
    log = tmp_path / 'sessions.log'
    _write_executable(
        tool_dir / 'systemd-creds',
        """#!/bin/sh
printf 'fake-sealed-agent-token'
""",
    )
    _write_executable(
        tool_dir / 'pass-cli',
        """#!/bin/sh
set -eu
verb=$1
shift
case "$verb" in
  login)
    if [ "${PPX_TEST_LOGIN_FAIL:-0}" = 1 ]; then
      echo 'synthetic login failure' >&2
      exit 17
    fi
    mkdir -p "$PROTON_PASS_SESSION_DIR/.session"
    printf '%s\n' "$PROTON_PASS_SESSION_DIR" >> "$PPX_TEST_LOG"
    sleep 0.1
    ;;
  logout)
    ;;
  run)
    while [ "$1" != -- ]; do shift; done
    shift
    LITELLM_TOKEN=fake-token "$@"
    ;;
  *)
    echo "unexpected pass-cli verb: $verb" >&2
    exit 2
    ;;
esac
""",
    )
    return tool_dir, log


def _ppx_env(tmp_path: Path, tool_dir: Path, log: Path) -> dict[str, str]:
    """Build a hermetic ppx environment with no live secret variables."""
    env = os.environ.copy()
    env.update(
        {
            'AI_HOME': str(tmp_path / 'ai-home'),
            'HOME': str(tmp_path / 'home'),
            'PATH': f'{tool_dir}:{env["PATH"]}',
            'PPX_REASON': 'pytest concurrency probe',
            'PPX_TEST_LOG': str(log),
        }
    )
    env.pop('LITELLM_TOKEN', None)
    env.pop('PROTON_PASS_PERSONAL_ACCESS_TOKEN', None)
    return env


class TestPpx:
    """The gateway runner isolates every login and preserves failure information."""

    def test_concurrent_calls_use_unique_cleaned_sessions(
        self, tmp_path: Path, fake_pp_tools: tuple[Path, Path]
    ) -> None:
        """Concurrent callers never share an encrypted pass-cli database."""
        tool_dir, log = fake_pp_tools
        env = _ppx_env(tmp_path, tool_dir, log)
        processes = [
            sbp.Popen(
                [PPX, 'sh', '-c', 'test "$LITELLM_TOKEN" = fake-token'],
                env=env,
                stdout=sbp.PIPE,
                stderr=sbp.PIPE,
                text=True,
            )
            for _ in range(6)
        ]

        results = [(*process.communicate(timeout=10), process.returncode) for process in processes]

        assert results == [('', '', 0)] * 6
        sessions = log.read_text().splitlines()
        assert len(sessions) == 6
        assert len(set(sessions)) == 6
        assert all(not Path(session).exists() for session in sessions)

    def test_login_failure_keeps_the_real_diagnostic(
        self, tmp_path: Path, fake_pp_tools: tuple[Path, Path]
    ) -> None:
        """A Proton Pass failure is returned verbatim instead of becoming an empty token."""
        tool_dir, log = fake_pp_tools
        env = _ppx_env(tmp_path, tool_dir, log)
        env['PPX_TEST_LOGIN_FAIL'] = '1'

        result = sbp.run([PPX, 'true'], env=env, text=True, capture_output=True, check=False)

        assert result.returncode == 17
        assert 'synthetic login failure' in result.stderr

    def test_child_exit_status_is_preserved(
        self, tmp_path: Path, fake_pp_tools: tuple[Path, Path]
    ) -> None:
        """Cleanup never converts the invoked command's status into success."""
        tool_dir, log = fake_pp_tools
        env = _ppx_env(tmp_path, tool_dir, log)

        result = sbp.run(
            [PPX, 'sh', '-c', 'exit 23'], env=env, text=True, capture_output=True, check=False
        )

        assert result.returncode == 23


class TestDroidGlm:
    """The sourceable launcher keeps ppx's failure diagnostic visible."""

    def test_ppx_failure_is_not_suppressed(self, tmp_path: Path) -> None:
        """The concise launcher error follows, rather than replaces, the root cause."""
        fake_gateway = tmp_path / 'my' / 'apps' / 'model' / 'gateway'
        fake_gateway.mkdir(parents=True)
        _write_executable(
            fake_gateway / 'ppx',
            """#!/bin/sh
echo 'synthetic ppx diagnostic' >&2
exit 17
""",
        )
        env = os.environ.copy()
        env['HOME'] = str(tmp_path)
        env.pop('LITELLM_TOKEN', None)

        result = sbp.run(
            ['bash', '-c', f'source "{DROID_GLM}"; droid-glm --version'],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

        assert result.returncode == 1
        assert 'synthetic ppx diagnostic' in result.stderr
        assert 'could not resolve LITELLM_TOKEN' in result.stderr
