############
### HEAD ###
############
"""Fine-tuning support: trace-dataset schema, run config, and machine prechecks.

The pure, testable half of the tuning story (finetune pilot 1, spec:
``corpus/journal/reports/references/finetuning-cheap-serving-survey-2026-07-16.md`` §4.2).
The GPU training entrypoint lives in ``pods/tune/train.py`` — its own uv project, because
unsloth's dependency pins must not join ``my-model``'s vllm tree in one resolution — and
imports these modules across the package boundary; everything here therefore stays
stdlib + pydantic so both environments can load it.
"""

### INTERNAL
from mymodel.tune.config import TuneConfig
from mymodel.tune.dataset import (
    ChatMessage,
    TraceMeta,
    TraceRecord,
    load_traces,
    to_training_messages,
    trace_stats,
)
from mymodel.tune.precheck import (
    GpuSnapshot,
    PrecheckError,
    assert_ready,
    parse_meminfo_available_gib,
    parse_smi_csv,
    violations,
)

__all__ = [
    'ChatMessage',
    'GpuSnapshot',
    'PrecheckError',
    'TraceMeta',
    'TraceRecord',
    'TuneConfig',
    'assert_ready',
    'load_traces',
    'parse_meminfo_available_gib',
    'parse_smi_csv',
    'to_training_messages',
    'trace_stats',
    'violations',
]
