"""Static contracts for the reproducible local-vLLM gateway launch."""

### STANDARD
import os
import subprocess as sbp
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GATEWAY = ROOT / 'gateway'
VLLM = GATEWAY / 'vllm'


def _profile() -> dict[str, str]:
    """Read the committed non-secret vLLM profile."""
    return dict(
        line.split('=', maxsplit=1)
        for line in (VLLM / 'config.env').read_text().splitlines()
        if line and not line.startswith('#')
    )


def test_gateway_taskfile_uses_committed_profile_and_explicit_secret_injection() -> None:
    taskfile = (GATEWAY / 'Taskfile.yaml').read_text()

    assert taskfile.count('dir: vllm') == 3
    assert "cmd: '../ppx podman compose --env-file config.env up -d {{.CLI_ARGS}}'" in taskfile
    assert 'cmd: podman compose --env-file config.env down {{.CLI_ARGS}}' in taskfile
    assert 'cmd: podman compose --env-file config.env logs -f {{.CLI_ARGS}}' in taskfile
    assert '{{.TASK_DIR}}/vllm' not in taskfile
    assert '.env.op' not in taskfile


def test_committed_profile_pins_the_generic_56k_launch_contract() -> None:
    profile = _profile()

    assert profile == {
        'HF_HOME': '/home/robbd/.cache/huggingface',
        'VLLM_MODEL': (
            '/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/'
            'snapshots/cdbee75f17c01a7cc42f958dc650907174af0554'
        ),
        'VLLM_MAX_LEN': '56000',
        'VLLM_GPU_UTIL': '0.85',
        'VLLM_MAX_NUM_SEQS': '8',
        'VLLM_TOOL_PARSER': 'hermes',
        'VLLM_MAX_LORAS': '4',
        'VLLM_MAX_LORA_RANK': '32',
        'VLLM_LORA_HOT_SWAP': 'True',
    }


def test_compose_consumes_profile_without_a_second_set_of_defaults() -> None:
    compose = (VLLM / 'compose.yaml').read_text()

    for variable in _profile():
        assert f'${{{variable}}}' in compose
        assert f'${{{variable}:-' not in compose
    assert '--api-key=${LOCAL_VLLM_TOKEN:-local-vllm-key}' in compose
    assert '--max-tokens' not in compose


def test_serve_consumes_the_same_profile(tmp_path: Path) -> None:
    fake_bin = tmp_path / 'bin'
    fake_bin.mkdir()
    fake_podman = fake_bin / 'podman'
    fake_podman.write_text('#!/bin/sh\nprintf \'%s\\n\' "$@"\n')
    fake_podman.chmod(0o755)
    env = os.environ.copy()
    env['PATH'] = f'{fake_bin}:{env["PATH"]}'
    for variable in (*_profile(), 'HF_TOKEN', 'LOCAL_VLLM_TOKEN'):
        env.pop(variable, None)

    result = sbp.run(
        [VLLM / 'serve.sh'],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )

    assert f'--model={_profile()["VLLM_MODEL"]}' in result.stdout
    assert '--max-model-len=56000' in result.stdout
    assert '--max-num-seqs=8' in result.stdout
    assert '--max-tokens' not in result.stdout


def test_gateway_tasks_cover_full_and_degraded_container_lifecycle() -> None:
    taskfile = (GATEWAY / 'Taskfile.yaml').read_text()

    assert 'systemctl --user disable --now llm-gateway.service' not in taskfile
    assert 'leave a running container untouched' in taskfile
    assert "- 'podman compose down {{.CLI_ARGS}}'" in taskfile
    assert 'if podman container exists llm-gateway; then' in taskfile
    assert 'cmd: podman logs -f {{.CLI_ARGS}} llm-gateway' in taskfile
