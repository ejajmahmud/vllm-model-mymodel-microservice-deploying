#!/usr/bin/env python3
############
### HEAD ###
############
"""Model-agnostic QLoRA entrypoint: trace JSONL in, LoRA adapter out.

Runs inside the standalone `pods/tune` uv project (`task tune:smoke` / `task tune:train`).
Every run is declared by one `TuneConfig` file; the machine precheck refuses to start on
a busy box (the 4090 is shared with the desktop). Heavy imports are deferred so `--help`
and prechecks stay instant. Wrap real runs in a memory scope, e.g.::

    systemd-run --user --scope -p MemoryMax=40G task tune:train -- --config runs/my-run.json

Spec: `corpus/journal/reports/references/finetuning-cheap-serving-survey-2026-07-16.md` §4.2.
"""

### STANDARD
from __future__ import annotations
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

# Bootstrap the sibling package: `my-model` is deliberately NOT a dependency of this
# project (its vllm tree must not join unsloth's resolution), and `mymodel.tune` is
# deliberately stdlib+pydantic-only so this env can import it directly.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

### INTERNAL
from mymodel.tune.config import TuneConfig  # noqa: E402
from mymodel.tune.dataset import load_traces, to_training_messages, trace_stats  # noqa: E402
from mymodel.tune.precheck import assert_ready  # noqa: E402

############
### DATA ###
############
#: Tiny synthetic conversations for `--smoke`: enough to prove the whole loop
#: (load -> 4-bit base -> LoRA -> train steps -> save adapter) in a few minutes.
SMOKE_ROWS = [
    {
        'messages': [{'role': 'user', 'content': f'Reply with exactly the word "{word}".'}],
        'completion': word,
        'meta': {'ref': f'smoke-{i}', 'model': 'synthetic'},
    }
    for i, word in enumerate(['ready', 'steady', 'go', 'north', 'south', 'east', 'west', 'done'])
]

#: LoRA target modules for Qwen/Llama-family decoders (the unsloth-recommended set).
TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


############
### BODY ###
############
def smoke_config(workdir: Path) -> TuneConfig:
    """A self-contained tiny run: 0.6B base, 5 steps, synthetic dataset in `workdir`."""
    dataset = workdir / 'smoke-traces.jsonl'
    dataset.write_text('\n'.join(json.dumps(row) for row in SMOKE_ROWS) + '\n', encoding='utf-8')
    return TuneConfig(
        base_model='Qwen/Qwen3-0.6B',
        adapter_name='smoke',
        dataset_path=dataset,
        output_dir=workdir / 'out',
        lora_r=8,
        lora_alpha=16,
        max_seq_len=1024,
        max_steps=5,
        batch_size=1,
        grad_accum=1,
    )


def train(cfg: TuneConfig) -> dict:
    """One full training run; returns the run manifest (also written to the adapter dir)."""
    started = time.time()
    records, errors = load_traces(cfg.dataset_path)
    if errors:
        print(f'[tune] skipping {len(errors)} malformed dataset lines', file=sys.stderr)
    if not records:
        raise SystemExit('[tune] no valid records in dataset -- nothing to train on')
    stats = trace_stats(records)
    print(f'[tune] {stats.n_records} records / {stats.n_refs} refs', file=sys.stderr)

    from unsloth import FastLanguageModel  # heavy; patches transformers first
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.base_model,
        max_seq_length=cfg.max_seq_len,
        load_in_4bit=cfg.load_in_4bit,
        dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=TARGET_MODULES,
        use_gradient_checkpointing='unsloth',
        random_state=cfg.seed,
    )
    # Unsloth's patched SFTTrainer rejects raw conversational rows ('you must specify
    # a formatting_func'); pre-render each conversation through the model's own chat
    # template into a plain text field instead.
    texts = [
        tokenizer.apply_chat_template(
            to_training_messages(r), tokenize=False, add_generation_prompt=False
        )
        for r in records
    ]
    dataset = Dataset.from_list([{'text': t} for t in texts])

    with tempfile.TemporaryDirectory(prefix='tune-run-') as rundir:
        args = SFTConfig(
            output_dir=rundir,
            per_device_train_batch_size=cfg.batch_size,
            gradient_accumulation_steps=cfg.grad_accum,
            learning_rate=cfg.learning_rate,
            num_train_epochs=cfg.epochs,
            max_steps=cfg.max_steps if cfg.max_steps is not None else -1,
            max_length=cfg.max_seq_len,
            dataset_text_field='text',
            seed=cfg.seed,
            logging_steps=1,
            bf16=True,
            report_to='none',
        )
        trainer = SFTTrainer(
            model=model, processing_class=tokenizer, train_dataset=dataset, args=args
        )
        result = trainer.train()

    cfg.adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(cfg.adapter_dir)
    tokenizer.save_pretrained(cfg.adapter_dir)

    manifest = {
        'config': json.loads(cfg.model_dump_json()),
        'dataset': stats.model_dump(),
        'train_loss': getattr(result, 'training_loss', None),
        'global_steps': int(getattr(result, 'global_step', 0)),
        'wall_s': round(time.time() - started, 1),
        'peak_vram_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if torch.cuda.is_available()
        else None,
        'adapter_dir': str(cfg.adapter_dir),
    }
    (cfg.adapter_dir / 'run-manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8'
    )
    return manifest


############
### MAIN ###
############
def _cli(*vargs: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='tune', description='QLoRA-train a LoRA adapter from a teacher-trace JSONL.'
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--config', type=Path, help='TuneConfig file (.json/.yaml)')
    source.add_argument(
        '--smoke',
        action='store_true',
        help='tiny synthetic 5-step run on Qwen3-0.6B -- proves the loop end to end',
    )
    parser.add_argument('--max-steps', type=int, help='override the config step cap')
    parser.add_argument(
        '--skip-precheck',
        action='store_true',
        help='skip the busy-machine refusal (cloud/burst runs where the box is not shared)',
    )
    return parser.parse_args(vargs or None)


def main(*vargs: str) -> None:
    """Module entrypoint."""
    ns = _cli(*vargs)
    if not ns.skip_precheck:
        assert_ready()
    if ns.smoke:
        workdir = Path(tempfile.mkdtemp(prefix='tune-smoke-'))
        cfg = smoke_config(workdir)
    else:
        cfg = TuneConfig.from_file(ns.config)
    if ns.max_steps is not None:
        cfg = cfg.model_copy(update={'max_steps': ns.max_steps})
    manifest = train(cfg)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
