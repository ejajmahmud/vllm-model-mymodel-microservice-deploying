############
### I. METADATA ###
############
"""Tests for `mymodel.tune`: run config, trace-dataset schema, and machine prechecks."""

### STANDARD
import json
from pathlib import Path
from typing import Literal

### EXTERNAL
import pydantic as pyd
import pytest as pyt

### INTERNAL
from mymodel.tune import (
    ChatMessage,
    GpuSnapshot,
    PrecheckError,
    TraceRecord,
    TuneConfig,
    load_traces,
    parse_meminfo_available_gib,
    parse_smi_csv,
    to_training_messages,
    trace_stats,
    violations,
)
from mymodel.tune import precheck as pc

############
### II. FIXTURES ###
############
GOOD_RECORD = {
    'messages': [
        {'role': 'system', 'content': 'You are a code reviewer.'},
        {'role': 'user', 'content': 'Review this diff.'},
    ],
    'completion': 'Looks solid.',
    'meta': {'ref': 'ex-1', 'model': 'deepseek-chat', 'cost_usd': 0.01},
}

SMI_LINE = '2853 MiB, 24564 MiB, 0 %'
SMI_MULTI = '9188 MiB, 24564 MiB, 92 %\n64 MiB, 16384 MiB, 3 %'
MEMINFO = 'MemTotal:       63216132 kB\nMemFree:         1642340 kB\nMemAvailable:   18227200 kB\n'
BASE_MODEL = 'example/model'


@pyt.fixture
def traces_file(tmp_path: Path) -> Path:
    """A JSONL with two good records and one malformed line in the middle."""
    lines = [json.dumps(GOOD_RECORD), '{"messages": [], "completion": ""}', json.dumps(GOOD_RECORD)]
    path = tmp_path / 'traces.jsonl'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


############
### III. CONFIG ###
############
class TestTuneConfig:
    def test_minimal_config_gets_recipe_defaults(self, tmp_path: Path) -> None:
        cfg = TuneConfig(
            base_model=BASE_MODEL, adapter_name='example-adapter', dataset_path=tmp_path / 'd.jsonl'
        )
        assert cfg.base_model == BASE_MODEL
        assert (cfg.lora_r, cfg.lora_alpha) == (16, 32)
        assert cfg.load_in_4bit is True

    def test_base_model_is_required(self, tmp_path: Path) -> None:
        with pyt.raises(pyd.ValidationError, match='base_model'):
            TuneConfig.model_validate({'adapter_name': 'a', 'dataset_path': tmp_path / 'd.jsonl'})

    def test_paths_expand_user(self) -> None:
        cfg = TuneConfig(base_model=BASE_MODEL, adapter_name='a', dataset_path=Path('~/d.jsonl'))
        assert not str(cfg.dataset_path).startswith('~')
        assert not str(cfg.output_dir).startswith('~')

    def test_adapter_dir_composes(self, tmp_path: Path) -> None:
        cfg = TuneConfig(
            base_model=BASE_MODEL,
            adapter_name='a',
            dataset_path=tmp_path,
            output_dir=tmp_path / 'out',
        )
        assert cfg.adapter_dir == tmp_path / 'out' / 'a'

    def test_effective_batch(self, tmp_path: Path) -> None:
        cfg = TuneConfig(
            base_model=BASE_MODEL,
            adapter_name='a',
            dataset_path=tmp_path,
            batch_size=2,
            grad_accum=8,
        )
        assert cfg.effective_batch() == 16

    def test_from_json_file_round_trips(self, tmp_path: Path) -> None:
        cfg = TuneConfig(
            base_model=BASE_MODEL,
            adapter_name='a',
            dataset_path=tmp_path / 'd.jsonl',
            max_steps=5,
        )
        path = tmp_path / 'run.json'
        path.write_text(cfg.model_dump_json(), encoding='utf-8')
        assert TuneConfig.from_file(path) == cfg

    @pyt.mark.parametrize(
        'field,value',
        [('lora_r', 0), ('max_seq_len', 1), ('epochs', 0.0), ('batch_size', 0), ('max_steps', 0)],
    )
    def test_bounds_rejected(self, tmp_path: Path, field: str, value: int | float) -> None:
        data = {
            'base_model': BASE_MODEL,
            'adapter_name': 'a',
            'dataset_path': tmp_path,
            field: value,
        }
        with pyt.raises(pyd.ValidationError):
            TuneConfig.model_validate(data)

    def test_unknown_keys_rejected(self, tmp_path: Path) -> None:
        # A typo'd knob must fail loudly, not silently train with defaults.
        with pyt.raises(pyd.ValidationError):
            TuneConfig.model_validate(
                {
                    'base_model': BASE_MODEL,
                    'adapter_name': 'a',
                    'dataset_path': tmp_path,
                    'lora_rank': 8,
                }
            )


############
### IV. DATASET ###
############
class TestTraces:
    def test_load_collects_errors_without_dropping_good_lines(self, traces_file: Path) -> None:
        records, errors = load_traces(traces_file)
        assert len(records) == 2
        assert len(errors) == 1
        assert errors[0].startswith('line 2:')

    def test_to_training_messages_appends_completion_as_assistant(self) -> None:
        record = TraceRecord.model_validate(GOOD_RECORD)
        turns = to_training_messages(record)
        assert [t['role'] for t in turns] == ['system', 'user', 'assistant']
        assert turns[-1]['content'] == 'Looks solid.'

    def test_empty_completion_rejected(self) -> None:
        bad = dict(GOOD_RECORD, completion='')
        with pyt.raises(pyd.ValidationError):
            TraceRecord.model_validate(bad)

    @pyt.mark.parametrize('role', ['system', 'user', 'assistant', 'tool'])
    def test_known_roles_accepted(
        self, role: Literal['assistant', 'system', 'tool', 'user']
    ) -> None:
        assert ChatMessage(role=role, content='x').role == role

    def test_unknown_role_rejected(self) -> None:
        with pyt.raises(pyd.ValidationError):
            ChatMessage.model_validate({'role': 'narrator', 'content': 'x'})

    def test_stats_aggregates(self) -> None:
        records = [TraceRecord.model_validate(GOOD_RECORD) for _ in range(3)]
        stats = trace_stats(records)
        assert stats.n_records == 3
        assert stats.n_refs == 1
        assert stats.models == {'deepseek-chat': 3}
        assert stats.completion_chars == 3 * len('Looks solid.')


############
### V. PRECHECK ###
############
class TestPrecheck:
    def test_parse_smi_single_line(self) -> None:
        snap = parse_smi_csv(SMI_LINE)
        assert snap == GpuSnapshot(used_mib=2853, total_mib=24564, util_pct=0)

    def test_parse_smi_takes_device_zero_of_many(self) -> None:
        snap = parse_smi_csv(SMI_MULTI)
        assert (snap.used_mib, snap.util_pct) == (9188, 92)

    def test_parse_meminfo(self) -> None:
        assert parse_meminfo_available_gib(MEMINFO) == pyt.approx(17.38, abs=0.01)

    def test_parse_meminfo_missing_line_raises(self) -> None:
        with pyt.raises(ValueError, match='MemAvailable'):
            parse_meminfo_available_gib('MemTotal: 1 kB\n')

    def test_idle_machine_has_no_violations(self) -> None:
        gpu = GpuSnapshot(used_mib=2853, total_mib=24564, util_pct=0)
        assert violations(gpu, ram_available_gib=20.0) == []

    @pyt.mark.parametrize(
        'gpu,ram,expected_fragments',
        [
            (GpuSnapshot(used_mib=9188, total_mib=24564, util_pct=0), 20.0, ['GPU memory']),
            (GpuSnapshot(used_mib=100, total_mib=24564, util_pct=92), 20.0, ['utilization']),
            (GpuSnapshot(used_mib=100, total_mib=24564, util_pct=0), 3.7, ['RAM available']),
            (
                GpuSnapshot(used_mib=9188, total_mib=24564, util_pct=92),
                3.7,
                ['GPU memory', 'utilization', 'RAM available'],
            ),
        ],
        ids=['busy-vram', 'busy-util', 'low-ram', 'all-three'],
    )
    def test_violations_reported(
        self, gpu: GpuSnapshot, ram: float, expected_fragments: list[str]
    ) -> None:
        found = violations(gpu, ram_available_gib=ram)
        assert len(found) == len(expected_fragments)
        for fragment, violation in zip(expected_fragments, found):
            assert fragment in violation

    def test_assert_ready_raises_with_every_violation(self, monkeypatch: pyt.MonkeyPatch) -> None:
        busy = GpuSnapshot(used_mib=9188, total_mib=24564, util_pct=92)
        monkeypatch.setattr(pc, 'snapshot', lambda: (busy, 3.7))
        with pyt.raises(PrecheckError) as exc:
            pc.assert_ready()
        message = str(exc.value)
        assert 'GPU memory' in message and 'RAM available' in message

    def test_assert_ready_passes_on_idle_machine(self, monkeypatch: pyt.MonkeyPatch) -> None:
        idle = GpuSnapshot(used_mib=2000, total_mib=24564, util_pct=5)
        monkeypatch.setattr(pc, 'snapshot', lambda: (idle, 25.0))
        pc.assert_ready()
