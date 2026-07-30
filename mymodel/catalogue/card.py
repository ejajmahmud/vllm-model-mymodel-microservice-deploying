############
### HEAD ###
############
### STANDARD
from typing import Any
from collections.abc import Callable, Coroutine
import functools as ft
from pathlib import Path
from datetime import date

### EXTERNAL
import pydantic as pyd

### INTERNAL
from my import ut
from .ontology import Verb, Modality, Size

# Migrated out of the `ai` monorepo (`_2_texts/_a_Tone.py::ToneData`) and decoupled from
# the architectonic scaffolding (`Idx`, `ARCH`, `TextData`). A ModelCard is the persisted,
# HuggingFace-backed metadata record for one model — local or remote — keyed on its `verb`
# and `(input, output)` modality pair. It is the "comfortable intermediary" the serving
# layer reads: `build_args` are the engine-init kwargs, `infer_args` the inference params.


############
### DATA ###
############
def _as_set(value: Any) -> Any:
    """Coerce a scalar / comma-separated string / iterable into a set of trimmed strings."""
    if isinstance(value, str):
        return {part.strip() for part in value.split(',') if part.strip()}
    if isinstance(value, (list, tuple, set)):
        return {str(v).strip() for v in value}
    return value


class ModelCard(pyd.BaseModel):
    """The persisted, HuggingFace-backed metadata record for one inference model."""

    # Identifiers
    myname: str  # system name of the specific model in use (not the HF or DSPy name)
    hfname: str
    family: str = ''

    # Type
    verb: Verb = Verb.CHAT
    # Populated from `verb.value` by `_deserialize` when omitted; the default is never kept.
    modality: tuple[Modality, Modality] = (Modality.ANY, Modality.ANY)
    engine: str = ''  # Model framework, "remote" if non-local
    hftask: str = ''  # Auto-generated "pipeline tag"
    usecase: str = ''  # Manually-entered description

    # Local-specific metadata
    size: Size = Size.MD
    f_size: str = ''  # Total file size for local models
    params: str = ''  # Number of parameters
    weight: int = 0  # The datatype used for each parameter

    # Remote-specific metadata
    i_cost: float = 0.0  # Input cost per million tokens
    o_cost: float = 0.0  # Output cost per million tokens

    # Quantization-specific metadata
    parent: str = ''
    target: str = ''

    # Social metadata
    c_time: date = date.fromtimestamp(0)
    m_time: date = date.fromtimestamp(0)
    usages: int = 0
    hearts: int = 0
    license: str = ''
    papers: set[str] = set()
    tags: set[str] = set()

    class HFConfig(pyd.BaseModel):
        """Architecture-level metadata scraped from the HuggingFace model card and config.

        Named ``HFConfig`` (not ``Config``) so pydantic does not mistake it for the deprecated
        class-based model-config mechanism.
        """

        m_type: str = ''
        m_auto: str = ''
        processor: str = ''
        libraries: set[str] = set()
        pipeline: str = ''
        pipeline_tag: str = ''
        architecture: str = ''
        context_window: int = 0  # Context window size

        @pyd.field_validator('libraries', mode='before')
        @classmethod
        def _coerce_libraries(cls, value: Any) -> Any:
            return _as_set(value)

    # Model contents
    config: HFConfig = pyd.Field(default_factory=HFConfig)
    files: list[str] = []

    # Runtime caches and parameters
    local: bool = False
    build_args: dict[str, Any] = {}  # engine-init kwargs (e.g. vLLM AsyncEngineArgs)
    infer_args: dict[str, Any] = {}  # inference-time params (e.g. temperature, max_tokens)
    callbacks: list[Callable[[], Coroutine]] = []

    @pyd.model_validator(mode='before')
    @classmethod
    def _deserialize(cls, data: dict[str, Any]) -> dict[str, Any]:
        assert ut.has_all(data, 'myname', 'hfname', 'verb'), 'Missing required keys.'
        # I. Deserialize size
        if 'size' not in data:
            data['size'] = Size.get_size_suffix(data['myname'])
        elif isinstance(data['size'], str):
            data['size'] = Size.read(data['size'])

        # II. Deserialize verb (...early)
        if isinstance(data['verb'], str):
            data['verb'] = Verb.read(data['verb'])

        # III. Deserialize modality
        modality = data.get('modality', '')
        if not modality:
            data['modality'] = data['verb'].value
        elif isinstance(modality, str):
            data['modality'] = Modality.read_pair(modality)
        elif (
            isinstance(modality, list | tuple)
            and len(modality) == 2
            and all(isinstance(m, str) for m in modality)
        ):
            data['modality'] = (Modality.read(modality[0]), Modality.read(modality[1]))

        return data

    @pyd.field_validator('c_time', 'm_time', mode='before')
    @classmethod
    def _coerce_date(cls, value: Any) -> Any:
        # The catalogue mixes ISO `YYYY-MM-DD` (auto-parsed by YAML) with 2-digit `YY-MM-DD`
        # strings; normalize the latter to a real date (all catalogued this millennium).
        if isinstance(value, str) and value.count('-') == 2:
            y, m, d = value.split('-')
            return date(int(y) + 2000 if len(y) == 2 else int(y), int(m), int(d))
        return value

    @pyd.field_validator('papers', 'tags', mode='before')
    @classmethod
    def _coerce_set(cls, value: Any) -> Any:
        # The YAML catalogue stores these as scalar or comma-separated strings; the arch layer
        # used to coerce them to sets before pydantic saw them, so we restore that here.
        return _as_set(value)

    @pyd.field_validator('license', mode='before')
    @classmethod
    def _validate_license(cls, value: str) -> str:
        return '' if value == 'other' else value

    def _sortkey(self) -> tuple[Verb, str, str, Size]:
        return (self.verb, self.family, self.myname[:-3], self.size)

    def serialize(self) -> dict[str, Any]:
        """Dump to a minimal dict for the YAML catalogue (only non-default, set fields)."""
        return self.model_dump(exclude_unset=True, exclude_defaults=True, exclude_none=True)

    @staticmethod
    @ft.lru_cache(maxsize=1)
    def field_ranks() -> dict[str, int]:
        """Map each field name to its declaration order, for stable catalogue serialization."""
        return {key: i for i, key in enumerate(ModelCard.model_fields.keys())}

    @staticmethod
    def sort_fields(data: dict[str, Any]) -> dict[str, Any]:
        """Reorder a serialized dict into canonical field-declaration order."""
        return {key: data[key] for key in ModelCard.field_ranks() if key in data.keys()}

    @property
    def is_remote(self) -> bool:
        """Whether this model is served by a remote provider rather than local weights."""
        return self.engine == 'remote'

    @property
    def is_local(self) -> bool:
        """Whether this model runs from locally-hosted weights."""
        return not self.is_remote

    def price(self, ppm: bool = False) -> tuple[float, float]:
        """Input/output cost, per-token by default or per-million-tokens when ``ppm``."""
        assert self.i_cost and self.o_cost, f'Model {self.myname} has no cost information.'
        if ppm:
            return self.i_cost, self.o_cost
        return self.i_cost / 10**6, self.o_cost / 10**6

    @property
    def path(self) -> Path:
        """Relative on-disk location under the catalogue's model directory."""
        parts: list[str] = [p for p in (self.verb.write(), self.family, self.myname) if p]
        return Path(*parts)

    def __lt__(self, other: 'ModelCard') -> bool:
        return self._sortkey() < other._sortkey()
