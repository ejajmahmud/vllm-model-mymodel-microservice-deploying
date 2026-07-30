############
### HEAD ###
############
"""The declarative config for one explicit QLoRA training run.

A run is fully described by one small file (JSON, or YAML when available) so runs are
reproducible and reviewable; ``pods/tune/train.py`` consumes nothing but a `TuneConfig`.
The base model has no implicit campaign default: every run names its exact checkpoint.
"""

### STANDARD
from __future__ import annotations
import json
from pathlib import Path

### EXTERNAL
import pydantic as pyd

############
### DATA ###
############
#: Where serving expects adapters: `${HF_HOME}/loras/<adapter>` is bind-mounted into the
#: local vLLM container (gateway/vllm/compose.yaml) as part of its HF cache volume.
DEFAULT_OUTPUT_DIR = Path('~/local/models/loras').expanduser()


############
### BODY ###
############
class TuneConfig(pyd.BaseModel):
    """One training run, fully declared.

    Attributes:
        base_model: HF id of the student base; must match the serving base exactly.
        adapter_name: Name of the produced LoRA adapter (also its output subdirectory).
        dataset_path: Trace JSONL produced by ``critic export-traces``.
        output_dir: Parent directory for adapter output (``output_dir / adapter_name``).
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha; the house default keeps the template's 2x-rank ratio.
        lora_dropout: LoRA dropout.
        max_seq_len: Max training sequence length — the binding VRAM knob on a 24GB card.
        epochs: Passes over the dataset (ignored when `max_steps` is set).
        max_steps: Hard step cap; `None` trains by epochs. Smoke runs set this small.
        learning_rate: AdamW peak LR.
        batch_size: Per-device micro-batch size.
        grad_accum: Gradient-accumulation steps (effective batch = batch_size * grad_accum).
        seed: RNG seed for the whole run.
        load_in_4bit: QLoRA (4-bit base) vs bf16 LoRA; 4-bit is what fits ≥4B locally.
    """

    model_config = pyd.ConfigDict(extra='forbid')

    base_model: str
    adapter_name: str
    dataset_path: Path
    output_dir: Path = DEFAULT_OUTPUT_DIR
    lora_r: int = pyd.Field(default=16, ge=1)
    lora_alpha: int = pyd.Field(default=32, ge=1)
    lora_dropout: float = pyd.Field(default=0.05, ge=0.0, lt=1.0)
    max_seq_len: int = pyd.Field(default=8192, ge=128)
    epochs: float = pyd.Field(default=1.0, gt=0.0)
    max_steps: int | None = pyd.Field(default=None, ge=1)
    learning_rate: float = pyd.Field(default=2e-4, gt=0.0)
    batch_size: int = pyd.Field(default=2, ge=1)
    grad_accum: int = pyd.Field(default=8, ge=1)
    seed: int = 3407
    load_in_4bit: bool = True

    ### `0` Initial Methods
    @pyd.field_validator('dataset_path', 'output_dir')
    @classmethod
    def _expand_user(cls, value: Path) -> Path:
        """Expand `~` so configs stay portable between the operator and pods."""
        return value.expanduser()

    @classmethod
    def from_file(cls, path: Path) -> TuneConfig:
        """Load a run config from a `.json` or `.yaml`/`.yml` file.

        YAML needs `pyyaml` in the running environment (present in the main package's
        env; the lean pods env can stick to JSON) — a missing import fails loudly.
        """
        text = path.read_text(encoding='utf-8')
        if path.suffix in {'.yaml', '.yml'}:
            import yaml  # type: ignore[import-untyped]  # lazy; main env only

            return cls.model_validate(yaml.safe_load(text))
        return cls.model_validate(json.loads(text))

    ### `x` Public Methods
    @property
    def adapter_dir(self) -> Path:
        """Where this run writes its adapter (and run manifest)."""
        return self.output_dir / self.adapter_name

    def effective_batch(self) -> int:
        """The optimizer-visible batch size."""
        return self.batch_size * self.grad_accum
