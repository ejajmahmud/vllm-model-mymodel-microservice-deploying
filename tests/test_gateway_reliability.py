########################
### I. DEPENDENCIES ###
########################

### STANDARD
import json
import re
import tomllib
from pathlib import Path


###################
### II. FIXTURES ###
###################

ROOT = Path(__file__).parents[1]
GATEWAY = ROOT / 'gateway'


#################
### III. TESTS ###
#################


def _yaml_int(source: str, key: str) -> int:
    """Read one integer-valued key from the gateway's reviewed YAML."""
    match = re.search(rf'^\s*{re.escape(key)}:\s*(\d+)(?:\s*#.*)?$', source, re.MULTILINE)
    assert match is not None, f'missing {key}'
    return int(match.group(1))


def _yaml_bool(source: str, key: str) -> bool:
    """Read one Boolean-valued key from the gateway's reviewed YAML."""
    match = re.search(
        rf'^\s*{re.escape(key)}:\s*(true|false)(?:\s*#.*)?$',
        source,
        re.MULTILINE,
    )
    assert match is not None, f'missing {key}'
    return match.group(1) == 'true'


def _model_route(source: str, name: str) -> str:
    """Return the uniquely named LiteLLM route block from reviewed YAML."""
    pattern = rf'^    - model_name: {re.escape(name)}\n(?P<body>.*?)(?=^    - model_name: |\Z)'
    matches = list(re.finditer(pattern, source, re.MULTILINE | re.DOTALL))
    assert len(matches) == 1
    return matches[0].group('body')


def test_database_pool_has_a_two_connection_process_budget() -> None:
    """Keep the personal gateway below two aggregate Prisma connections."""
    config = (GATEWAY / 'config.yaml').read_text()
    compose = (GATEWAY / 'compose.yaml').read_text()

    worker_match = re.search(r'"--num_workers=(\d+)"', compose)
    assert worker_match is not None
    worker_count = int(worker_match.group(1))
    pool_limit = _yaml_int(config, 'database_connection_pool_limit')

    assert worker_count == 1
    assert pool_limit == 2
    assert worker_count * pool_limit <= 2
    assert _yaml_int(config, 'database_connection_timeout') == 10
    assert _yaml_int(config, 'database_connect_timeout') == 10
    assert _yaml_int(config, 'database_socket_timeout') == 300


def test_every_gateway_launcher_uses_one_worker() -> None:
    """Keep container, fallback, and native launch paths on the same budget."""
    compose = (GATEWAY / 'compose.yaml').read_text()
    fallback = (GATEWAY / 'gw-start').read_text()
    native = (GATEWAY / 'run-litellm.sh').read_text()

    assert '--num_workers=1' in compose
    assert '--num_workers=1' in fallback
    assert '--num_workers 1' in native
    assert '--num_workers=2' not in compose
    assert '--num_workers=2' not in fallback
    assert '--num_workers 2' not in native


def test_default_glm_route_preserves_client_reasoning_effort_and_outlives_supervisor() -> None:
    """Keep one long reasoning pass while leaving effort policy to each harness."""
    config = (GATEWAY / 'config.yaml').read_text()
    route = _model_route(config, 'glm-5.2')

    assert _yaml_int(route, 'num_retries') == 0
    assert _yaml_int(route, 'timeout') == 3_660
    assert _yaml_int(route, 'stream_timeout') == 3_660
    assert _yaml_int(route, 'timeout') > _yaml_int(config, 'request_timeout')
    assert not re.search(r'^\s+effort:', route, re.MULTILINE)
    assert not re.search(r'^\s+reasoning_effort:', route, re.MULTILINE)
    assert _yaml_bool(route, 'exclude')
    assert _yaml_bool(route, 'supports_reasoning')


def test_deepseek_v4_routes_preserve_short_factory_aliases() -> None:
    """Keep Factory short aliases stable while OpenRouter owns provider selection."""
    config = (GATEWAY / 'config.yaml').read_text()
    expected = {
        'deepseek-v4-flash': 'openrouter/deepseek/deepseek-v4-flash',
        'deepseek-v4-pro': 'openrouter/deepseek/deepseek-v4-pro',
    }

    for alias, upstream in expected.items():
        route = _model_route(config, alias)
        assert f'model: {upstream}' in route
        assert 'api_key: os.environ/OPENROUTER_API_KEY' in route
        assert _yaml_int(route, 'num_retries') == 0
        assert _yaml_int(route, 'timeout') == 3_660
        assert _yaml_int(route, 'stream_timeout') == 3_660
        assert not re.search(r'^\s+effort:', route, re.MULTILINE)
        assert not re.search(r'^\s+reasoning_effort:', route, re.MULTILINE)
        assert _yaml_bool(route, 'exclude')
        assert _yaml_bool(route, 'supports_reasoning')


def test_factory_snippet_propagates_short_ids_to_every_litellm_selector() -> None:
    """Prevent Factory built-ins from shadowing the custom LiteLLM models."""
    settings = json.loads((GATEWAY / 'factory' / 'settings.snippet.json').read_text())
    expected = {
        'custom:GLM-5.2-[Wafer]-0': ('glm-5.2', 'GLM 5.2 [Wafer]'),
        'custom:Local-Coder-[4090]-0': ('local-coder', 'Local Coder [4090]'),
        'custom:DeepSeek-V4-[Flash]-0': ('deepseek-v4-flash', 'DeepSeek Flash'),
        'custom:DeepSeek-V4-[Pro]-0': ('deepseek-v4-pro', 'DeepSeek Pro'),
    }
    custom = {model['id']: model for model in settings['customModels']}

    assert set(custom) == set(expected)
    for model_id, (alias, display_name) in expected.items():
        model = custom[model_id]
        assert model['model'] == alias
        assert model['displayName'] == display_name
        assert model['baseUrl'] == 'http://localhost:4000/v1'
        assert model['apiKey'] == '${LITELLM_TOKEN}'
        assert model['provider'] == 'generic-chat-completion-api'

    glm_id = 'custom:GLM-5.2-[Wafer]-0'
    selectors = {
        settings['sessionDefaultSettings']['model'],
        settings['missionModelSettings']['workerModel'],
        settings['missionModelSettings']['validationWorkerModel'],
        settings['missionOrchestratorModel'],
        settings['subagentModelSettings']['mediumModel'],
        settings['subagentModelSettings']['heavyModel'],
    }
    assert selectors == {glm_id}
    assert 'glm-5.2' not in settings['modelFavorites']


def test_default_glm_smokes_match_client_owned_reasoning_requests() -> None:
    """Exercise the effort controls that Droid and Claude Code send."""
    openai_smoke = (GATEWAY / 'test-gateway.sh').read_text()
    anthropic_smoke = (GATEWAY / 'test-anthropic.sh').read_text()

    assert re.search(r'reasoning_effort\s*:\s*"high"', openai_smoke)
    assert "jq -er '.choices[0].message.content'" in openai_smoke
    assert re.search(
        r'thinking\s*:\s*\{\s*type\s*:\s*"enabled"\s*,\s*budget_tokens\s*:\s*1024\s*\}',
        anthropic_smoke,
    )
    assert 'select(length > 0)' in anthropic_smoke
    assert 'glm-5.2' in openai_smoke
    assert 'glm-5.2' in anthropic_smoke


def test_paid_advisor_route_has_one_upstream_attempt_and_longrun_deadline() -> None:
    """A healthy accepted review must not be retried or killed by the global 10m deadline."""
    config = (GATEWAY / 'config.yaml').read_text()
    route = _model_route(config, 'gitlab-critic')
    route_timeout = _yaml_int(route, 'timeout')

    assert 'model: openrouter/minimax/minimax-m3' in route
    assert _yaml_int(route, 'num_retries') == 0
    assert not _yaml_bool(route, 'allow_fallbacks')
    assert 'effort:' not in route
    assert _yaml_bool(route, 'exclude')
    assert _yaml_bool(route, 'supports_reasoning')
    assert route_timeout >= 86_400
    assert route_timeout > _yaml_int(config, 'request_timeout')


def test_kimi_remains_an_explicit_non_retrying_route() -> None:
    """A Kimi experiment is deliberate and cannot silently fan out after admission."""
    config = (GATEWAY / 'config.yaml').read_text()
    route = _model_route(config, 'kimi-k3')

    assert 'model: openrouter/moonshotai/kimi-k3-20260715' in route
    assert _yaml_int(route, 'num_retries') == 0
    assert not _yaml_bool(route, 'allow_fallbacks')
    assert _yaml_bool(route, 'supports_reasoning')


def test_retired_critic_local_routes_are_absent() -> None:
    """A generic local server must not silently become a critic or curator route."""
    config = (GATEWAY / 'config.yaml').read_text()

    assert 'advisor-curator-local' not in config
    assert 'advisor-v0' not in config


def test_gateway_otel_policy_is_private_and_shared_by_every_launcher() -> None:
    """Export useful GenAI structure without request content or identity."""
    compose = (GATEWAY / 'compose.yaml').read_text()
    config = (GATEWAY / 'config.yaml').read_text()
    launcher = (GATEWAY / 'gw-start').read_text()
    native = (GATEWAY / 'run-litellm.sh').read_text()
    policy = (GATEWAY / 'otel-env').read_text()
    version = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']['version']
    required = {
        'LITELLM_OTEL_V2': 'true',
        'OTEL_EXPORTER': 'otlp_http',
        'OTEL_ENDPOINT': 'http://127.0.0.1:4318',
        'OTEL_SERVICE_NAME': 'llm-gateway',
        'OTEL_ENVIRONMENT_NAME': 'workstation',
        'OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT': 'no_content',
        'LITELLM_OTEL_INTEGRATION_ENABLE_METRICS': 'true',
        'LITELLM_OTEL_LEGACY_COMPAT': 'false',
        'LITELLM_OTEL_BAGGAGE_PROMOTED_KEYS': '',
        'LITELLM_OTEL_BAGGAGE_METADATA_KEYS': '',
        'LITELLM_OTEL_BAGGAGE_TEAM_METADATA_KEYS': '',
    }

    assert 'turn_off_message_logging: true' in config
    assert 'telemetry: false' in config
    assert '- gen_ai.system' in config
    assert '- gen_ai.provider.name' not in config
    assert '. "$dir/otel-env"' in launcher
    assert '. "$(dirname "$0")/otel-env"' in native
    for key, value in required.items():
        assert f'export {key}="{value}"' in policy
        assert f'- {key}=${{{key}}}' in compose
        assert f'--env {key}' in launcher

    resource = next(line for line in policy.splitlines() if 'OTEL_RESOURCE_ATTRIBUTES=' in line)
    assert 'service.namespace=doering-ai' in resource
    assert f'service.version={version}' in resource
    assert 'gitlab.project.id=73716301' in resource
    assert 'gitlab.project.name=model' in resource
    assert '- OTEL_RESOURCE_ATTRIBUTES=${OTEL_RESOURCE_ATTRIBUTES}' in compose
    assert '--env OTEL_RESOURCE_ATTRIBUTES' in launcher
    for denied in (
        'api_key',
        'call_id',
        'exception.message',
        'gen_ai.input.messages',
        'gen_ai.output.messages',
        'requester_ip_address',
        'tool.description',
    ):
        assert denied not in policy.lower()
