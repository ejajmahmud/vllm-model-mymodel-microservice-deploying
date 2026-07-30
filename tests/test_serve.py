############
### I. METADATA ###
############
"""Tests for the catalogue-driven launcher: build_args -> `vllm serve` argv construction."""

### STANDARD
from pathlib import Path

### EXTERNAL
import pytest as pyt

### INTERNAL
from mymodel.catalogue import ModelCard
from mymodel.serve import VLLMServer, OpsStance, _to_flags


############
### II. FLAG RENDERING ###
############
@pyt.mark.parametrize(
    'build_args,expected',
    [
        ({'max_model_len': 8192}, ['--max-model-len', '8192']),
        ({'enable_auto_tool_choice': True}, ['--enable-auto-tool-choice']),
        ({'disabled': False, 'absent': None}, []),
        ({'gpu_memory_utilization': 0.9}, ['--gpu-memory-utilization', '0.9']),
    ],
)
def test_to_flags(build_args, expected):
    assert _to_flags(build_args) == expected


############
### III. VLLMSERVER ARGV ###
############
def _server(**kw) -> VLLMServer:
    card = ModelCard(myname='coder_md', hfname='Qwen/Qwen2.5-Coder', verb='chat', **kw)
    return VLLMServer(card=card, host='0.0.0.0', port=8001, model_dir=Path('/nonexistent'))


def test_model_ref_falls_back_to_hf_id_when_no_local_weights():
    assert _server().model_ref == 'Qwen/Qwen2.5-Coder'


def test_model_ref_prefers_local_weights(tmp_path):
    card = ModelCard(myname='coder_md', hfname='Qwen/Qwen2.5-Coder', verb='chat')
    weights = tmp_path / card.path
    weights.mkdir(parents=True)
    server = VLLMServer(card=card, host='0.0.0.0', port=8001, model_dir=tmp_path)
    assert server.model_ref == str(weights)


def test_argv_shape():
    server = _server()
    server.api_key = 'secret'
    argv = server.argv({'max_model_len': 4096})
    assert argv[:3] == ['vllm', 'serve', 'Qwen/Qwen2.5-Coder']
    assert '--served-model-name' in argv and 'coder_md' in argv
    assert argv[argv.index('--port') + 1] == '8001'
    assert argv[argv.index('--api-key') + 1] == 'secret'
    assert argv[argv.index('--max-model-len') + 1] == '4096'


def test_base_url():
    assert _server().base_url == 'http://0.0.0.0:8001/v1'


def test_ops_stance_is_dev():
    assert OpsStance.DEV.is_dev() and not OpsStance.PRD.is_dev()
