############
### HEAD ###
############
"""The teacher-trace dataset schema and JSONL loader (finetune pilot 1).

One JSONL line per teacher LM call, exactly as ``critic export-traces`` (corpus) writes
them: the chat ``messages`` the teacher received, the ``completion`` it returned, and a
small provenance ``meta``. This module validates and reshapes those records for TRL's
conversational SFT format; it never touches the network or any ML framework.
"""

### STANDARD
from __future__ import annotations
import json
from collections import Counter
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pathlib import Path

### EXTERNAL
import pydantic as pyd

############
### DATA ###
############
Role = Literal['system', 'user', 'assistant', 'tool']


class ChatMessage(pyd.BaseModel):
    """One chat turn as the teacher LM saw it."""

    role: Role
    content: str


class TraceMeta(pyd.BaseModel):
    """Provenance for one trace: which example, which teacher, what it cost."""

    ref: str = ''
    model: str = ''
    cost_usd: float | None = None


class TraceRecord(pyd.BaseModel):
    """One teacher LM call: prompt messages in, completion out."""

    model_config = pyd.ConfigDict(extra='ignore')

    messages: list[ChatMessage] = pyd.Field(min_length=1)
    completion: str = pyd.Field(min_length=1)
    meta: TraceMeta = pyd.Field(default_factory=TraceMeta)


class TraceStats(pyd.BaseModel):
    """Cheap corpus-shape summary for run manifests and sanity eyeballs."""

    n_records: int = 0
    n_refs: int = 0
    prompt_chars: int = 0
    completion_chars: int = 0
    models: dict[str, int] = pyd.Field(default_factory=dict)


############
### BODY ###
############
def load_traces(path: Path) -> tuple[list[TraceRecord], list[str]]:
    """Read a trace JSONL; return `(records, per-line error strings)`.

    Malformed lines are collected, not fatal — a long export with one bad line should
    still train — but the caller decides whether any errors are acceptable.
    """
    records: list[TraceRecord] = []
    errors: list[str] = []
    with path.open(encoding='utf-8') as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(TraceRecord.model_validate(json.loads(line)))
            except (json.JSONDecodeError, pyd.ValidationError) as exc:
                errors.append(f'line {lineno}: {exc}')
    return records, errors


def to_training_messages(record: TraceRecord) -> list[dict[str, str]]:
    """One TRL-conversational training row: prompt turns plus the teacher completion.

    The completion becomes the final assistant turn — the supervised target.
    """
    turns = [{'role': m.role, 'content': m.content} for m in record.messages]
    turns.append({'role': 'assistant', 'content': record.completion})
    return turns


def trace_stats(records: list[TraceRecord]) -> TraceStats:
    """Aggregate corpus-shape numbers over `records`."""
    models = Counter(r.meta.model for r in records if r.meta.model)
    return TraceStats(
        n_records=len(records),
        n_refs=len({r.meta.ref for r in records if r.meta.ref}),
        prompt_chars=sum(len(m.content) for r in records for m in r.messages),
        completion_chars=sum(len(r.completion) for r in records),
        models=dict(models),
    )
