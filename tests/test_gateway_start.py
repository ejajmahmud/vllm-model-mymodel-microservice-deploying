########################
### I. DEPENDENCIES ###
########################

### STANDARD
import os
import shutil
import subprocess as sbp
from pathlib import Path

### EXTERNAL
import pytest as pyt


###################
### II. FIXTURES ###
###################

ROOT = Path(__file__).parents[1]
GW_START = ROOT / 'gateway' / 'gw-start'
OTEL_ENV = ROOT / 'gateway' / 'otel-env'


def _write_executable(path: Path, text: str) -> None:
    """Write one hermetic fake executable."""
    path.write_text(text)
    path.chmod(0o755)


@pyt.fixture
def fake_gateway(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    """Build a gateway directory whose startup dependencies are deterministic."""
    gateway = tmp_path / 'gateway'
    tools = tmp_path / 'bin'
    calls = tmp_path / 'calls.log'
    ready_checks = tmp_path / 'ready-checks'
    gateway.mkdir()
    tools.mkdir()
    shutil.copy2(GW_START, gateway / 'gw-start')
    shutil.copy2(OTEL_ENV, gateway / 'otel-env')

    _write_executable(
        gateway / 'ppx',
        """#!/bin/sh
printf 'ppx:%s\n' "$*" >> "$GW_TEST_CALLS"
exit "${GW_TEST_PPX_STATUS:-0}"
""",
    )
    _write_executable(
        tools / 'podman',
        """#!/bin/sh
printf 'podman:%s\n' "$*" >> "$GW_TEST_CALLS"
exit 0
""",
    )
    _write_executable(
        tools / 'curl',
        """#!/bin/sh
count=0
test ! -f "$GW_TEST_READY_CHECKS" || count=$(cat "$GW_TEST_READY_CHECKS")
count=$((count + 1))
printf '%s' "$count" > "$GW_TEST_READY_CHECKS"
test "$count" -ge "$GW_TEST_READY_AFTER"
""",
    )
    for name in ('op', 'systemd-creds'):
        _write_executable(
            tools / name,
            f"""#!/bin/sh
printf '{name}:%s\n' "$*" >> "$GW_TEST_CALLS"
exit 97
""",
        )

    env = os.environ.copy()
    env.update(
        {
            'GATEWAY_STARTUP_CHECKS': '1',
            'GATEWAY_STARTUP_INTERVAL': '0',
            'GW_TEST_CALLS': str(calls),
            'GW_TEST_READY_CHECKS': str(ready_checks),
            'PATH': f'{tools}:{env["PATH"]}',
        }
    )
    return gateway, calls, env


#################
### III. TESTS ###
#################


class TestGatewayStart:
    """The launcher reports only modes that actually become ready."""

    def test_full_mode_returns_after_readiness(
        self, fake_gateway: tuple[Path, Path, dict[str, str]]
    ) -> None:
        """A healthy database-backed launch never enters degraded mode."""
        gateway, calls, env = fake_gateway
        env['GW_TEST_READY_AFTER'] = '1'

        result = sbp.run(
            [gateway / 'gw-start'],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

        assert result.returncode == 0
        assert 'full mode' in result.stderr
        assert calls.read_text().splitlines() == ['ppx:podman compose up -d']

    def test_database_failure_uses_proton_pass_degraded_mode(
        self, fake_gateway: tuple[Path, Path, dict[str, str]]
    ) -> None:
        """A spawned-but-unready full container degrades without 1Password."""
        gateway, calls, env = fake_gateway
        env['GW_TEST_READY_AFTER'] = '2'

        result = sbp.run(
            [gateway / 'gw-start'],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

        lines = calls.read_text().splitlines()
        assert result.returncode == 0
        assert 'full mode did not become ready' in result.stderr
        assert 'Proton Pass degraded mode' in result.stderr
        assert lines[0] == 'ppx:podman compose up -d'
        assert any(line.startswith('ppx:bash -c ') for line in lines)
        assert not any(line.startswith(('op:', 'systemd-creds:')) for line in lines)

    def test_no_ready_mode_returns_failure(
        self, fake_gateway: tuple[Path, Path, dict[str, str]]
    ) -> None:
        """The launcher never reports success for an unavailable endpoint."""
        gateway, calls, env = fake_gateway
        env['GW_TEST_READY_AFTER'] = '999'

        result = sbp.run(
            [gateway / 'gw-start'],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

        assert result.returncode != 0
        assert 'did not become ready' in result.stderr
        assert any(line.startswith('systemd-creds:') for line in calls.read_text().splitlines())
