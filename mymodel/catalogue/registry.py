############
### HEAD ###
############
### STANDARD
from typing import Any, ClassVar, cast  # cast used in fetch()
from collections.abc import Iterator
import itertools as it
import functools as ft
import more_itertools as mi
from pathlib import Path
from datetime import date, timedelta
import logging
import pickle
import asyncio as aio

### EXTERNAL
import pydantic as pyd
from huggingface_hub import hf_api  # type: ignore
from huggingface_hub.hf_api import ModelInfo  # type: ignore

### INTERNAL
from my import typist, ut, RegexStore
from .card import ModelCard
from .ontology import Verb, Modality, Size  # Modality/Size used by _yaml_safe

# Migrated out of the `ai` monorepo (`_2_texts/_a_Tone.py::Tone`) and decoupled from the
# architectonic scaffolding. The hardest coupling — `Element.__init_subclass__`'s IDX-keyed
# auto-registration into a global `CLASS_REGISTRY` and the import-time `ARCH` singleton that
# fed `PARAMETERS` — is *deleted*, not reimplemented: a Registry is a plain object owning one
# YAML catalogue file, its ModelCards, and an explicit `RegistryConfig` (no `Idx`, no `ARCH`).

logger = logging.getLogger('mymodel.catalogue')

DEFAULT_MODEL_DIR = Path('~/local/models').expanduser()

# Known HuggingFace library tags, used to separate library names from descriptive tags.
DEFAULT_LIBRARIES: frozenset[str] = frozenset(
    {
        'transformers',
        'safetensors',
        'pytorch',
        'tensorflow',
        'jax',
        'onnx',
        'gguf',
        'diffusers',
        'sentence-transformers',
        'timm',
        'peft',
        'transformers.js',
        'keras',
        'flair',
        'espnet',
        'nemo',
        'stable-baselines3',
        'ml-agents',
        'coreml',
        'tensorboard',
    }
)


############
### DATA ###
############
class RegistryConfig(pyd.BaseModel):
    """Explicit replacement for the ai monorepo's global, ARCH-file-driven ``PARAMETERS``."""

    model_dir: Path = DEFAULT_MODEL_DIR
    libraries: set[str] = set(DEFAULT_LIBRARIES)
    refresh_days: int = 7
    # Hierarchical engine-init / inference-param defaults, layered default -> verb -> family
    # -> myname over each card by ``resolve_args`` (mirrors the old PARAMETERS search keys).
    build_args: dict[str, Any] = {}
    infer_args: dict[str, Any] = {}


def _yaml_safe(obj: Any) -> Any:
    """Recursively convert a serialized index tree into YAML-native primitives.

    The ontology enums and sets pydantic emits are Python objects the YAML dumper cannot render.
    """
    if isinstance(obj, Verb):
        return obj.name
    if isinstance(obj, Size):
        return obj.write()
    if isinstance(obj, Modality):
        return Modality.write(obj)
    if isinstance(obj, tuple) and len(obj) == 2 and isinstance(obj[0], Modality):
        return Modality.write_pair(*obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(str(v) for v in obj)
    if isinstance(obj, dict):
        return {_yaml_safe(k): _yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yaml_safe(v) for v in obj]
    return obj


############
### BODY ###
############
class Registry:
    """A single persisted model catalogue: one YAML index file plus its live ModelCards."""

    RGXS: ClassVar[RegexStore] = RegexStore.new(
        options=dict(
            separator='',
            force_named_groups=True,
            strip_spaces=True,
            strip_brackets=True,
        ),
        arxiv=r'^arxiv\:(?P<id>\d+.\d+)$',
        file_exclude=(
            '|:',
            [
                ('|:', r'\.', ['png', r'jpe?g', 'gif', 'svg', 'wav', 'mp3', 'mp4'], r'$'),
                ('|:', r'(^|\/)', ['speaker_embeddings', 'reproducible_research'], r'\/'),
                ('|:', r'(^|\/)', ['README', 'LICENSE', 'NOTICE'], r'(\.(md|txt))?$'),
                ('|:', r'(^|\/)\.', [r'git'], r''),  # hidden directories
                ('|:', r'', [r'model-0*([1-9]{2,}|[2-9])-of-\d+.safetensors$'], r''),
            ],
        ),
        yaml_split_line=(
            '|:',
            [
                ('|:', r' {4,}- ', ['myname', 'family'], r': \S+'),
                r'\S -> \S:',
            ],
        ),
    )

    # -------------------
    # `0` Initial Methods
    # -------------------
    def __init__(self, index_file: Path, config: RegistryConfig | None = None):
        """Open the catalogue at ``index_file``, loading its models if the file exists."""
        self.index_file = Path(index_file).expanduser()
        self.config = config or RegistryConfig()
        self.models: dict[str, ModelCard] = {}
        if self.index_file.exists():
            self.load()

    def load(self) -> 'Registry':
        """Read the catalogue's YAML index into ``self.models``."""
        index = typist.from_yaml(self.index_file)
        self.models = {model.myname: model for model in self.read_index(index)}
        logger.debug('Loaded %d models from %s', len(self.models), self.index_file.name)
        return self

    # -------------------
    # `-` Private Methods
    # -------------------
    @property
    def _cache_dir(self) -> Path:
        cache = self.config.model_dir / 'hf_cache'
        cache.mkdir(parents=True, exist_ok=True)
        return cache

    def parse_hf_metadata(self, model: ModelCard, info: ModelInfo) -> None:
        """Populate a card's social/provenance fields (dates, usages, license) from HF info."""
        # Social & organizational metadata from parent
        if info.created_at:
            model.c_time = info.created_at.date()
        if info.last_modified:
            model.m_time = info.last_modified.date()
        if info.downloads:
            model.usages = info.downloads
        if info.likes:
            model.hearts = info.likes
        if info.safetensors:
            model.params = ut.format_amount(info.safetensors.total)
        if info.card_data:
            card = info.card_data
            if card.license:
                model.license = card.license
            elif card.license_name:
                model.license = card.license_name

    def parse_hf_data(self, model: ModelCard, info: ModelInfo) -> None:
        """Populate a card's technical fields (tags, papers, engine, config, files) from HF info."""
        # I. Parse tags
        if info.tags:
            # I.i. Filter out the names of known libraries
            tags, library_tags = map(
                set, mi.partition(self.config.libraries.__contains__, info.tags)
            )
            model.config.libraries |= library_tags

            # I.ii. Filter out paper names
            tags, paper_tags = map(set, mi.partition(self.RGXS.partial('arxiv'), tags))
            model.papers |= {tag.split(':', 1)[1] for tag in paper_tags}

            # I.iii. Add the rest to the raw tags container
            model.tags |= tags

        # II. Parse general engine info
        if info.pipeline_tag:
            model.hftask = info.pipeline_tag
        if info.library_name:
            model.engine = info.library_name
        if info.config:
            if 'architectures' in info.config:
                model.config.architecture = info.config['architectures'][0]
            if 'model_type' in info.config:
                model.config.m_type = info.config['model_type']

        # III. Parse `hf.transformers`-specific info
        if trinfo := info.transformers_info:
            if trinfo.auto_model:
                model.config.m_auto = trinfo.auto_model
            if trinfo.pipeline_tag:
                model.config.pipeline = trinfo.pipeline_tag
            if trinfo.processor:
                model.config.processor = trinfo.processor

        # IV. Parse files
        if model.target:
            model.files = [model.target]
        elif info.siblings:
            files = list(
                it.filterfalse(
                    lambda sib: self.RGXS.search('file_exclude', sib.rfilename), info.siblings
                )
            )
            model.f_size = ut.format_amount(
                sum(file.size for file in files if file.size), unit='mem'
            )
            model.files = list(sorted(file.rfilename for file in files))

    @staticmethod
    def _pop_models(node: dict, datatype: type[ModelCard]) -> tuple[dict, dict, dict]:
        models = {}
        families = node.pop('families', {})

        items = list(node.items())
        index = ut.find(items, lambda item: item[0] not in datatype.model_fields)
        if index != -1:
            node = dict(items[:index])
            models = dict(items[index:])

        return node, models, families

    @ft.lru_cache(maxsize=1)
    @staticmethod
    def _refresh_period(days: float | int) -> timedelta:
        return timedelta(days=days)

    def _needs_refresh(self, cache_file: Path) -> bool:
        cutoff = date.today() - Registry._refresh_period(self.config.refresh_days)
        return date.fromtimestamp(cache_file.stat().st_mtime) < cutoff

    @staticmethod
    def _read_models(root: dict, datatype: type[ModelCard], models: dict) -> Iterator[ModelCard]:
        for myname, model in models.items():
            yield datatype(myname=myname, **typist.assemble(model, root, copy=False))

    @staticmethod
    def _write_models(src: list[dict], nested: dict[str, dict] | None = None) -> dict:
        # `myname` is the node's key, not a body field, so drop it from the body to avoid a
        # duplicate on read (`_read_models` re-injects it from the key). Re-attach any nested
        # dict fields (config/build_args/infer_args) held aside during distillation.
        nested = nested or {}
        out = {}
        for model in src:
            merged = {**model, **nested.get(model['myname'], {})}
            out[model['myname']] = {
                k: v for k, v in ModelCard.sort_fields(merged).items() if k != 'myname'
            }
        return out

    # -------------------
    # `+` Primary Methods
    # -------------------
    async def fetch(self, myname: str, hfname: str, is_parent: bool = False) -> ModelInfo:
        """Retrieve full model info from HuggingFace, using an up-to-date local pickle cache."""
        filename = f'{myname}_parent.pkl' if is_parent else f'{myname}.pkl'
        file = self._cache_dir / filename
        if file.exists() and not self._needs_refresh(file):
            logger.debug('Loading cached model info from %s...', file.name)
            with file.open('rb') as f:
                info = pickle.load(f)
        else:
            logger.info('Fetching %s...', hfname)
            await aio.sleep(0.5)
            file.touch(exist_ok=True)
            info = cast('ModelInfo', hf_api.repo_info(hfname, files_metadata=True))
            with file.open('wb') as f:
                pickle.dump(info, f)

        return info

    async def refresh_hf_data(self, model: ModelCard) -> None:
        """Re-fetch and merge a local model's HuggingFace metadata (no-op for remote models)."""
        # 0. Don't try to fetch data for models that aren't on HuggingFace
        if model.is_remote:
            return

        # I. Fetch the "main" model info from HuggingFace
        info = await self.fetch(model.myname, model.hfname)
        if model.parent:
            # II.i. If this model is descended from another, use that model's info for metadata
            parent_data = await self.fetch(model.myname, model.parent, True)
            self.parse_hf_metadata(model, parent_data)
        else:
            # II.ii. Otherwise, use the same model for both steps
            self.parse_hf_metadata(model, info)
        self.parse_hf_data(model, info)

    def read_index(self, index: dict) -> Iterator[ModelCard]:
        """Read a distilled per-verb tree, yielding ModelCard instances."""
        datatype = ModelCard
        for verb, root in index.items():
            root, models, families = self._pop_models(root, datatype)
            root['verb'] = Verb.read(verb)

            # I. Yield lone models
            yield from self._read_models(root, datatype, models)

            # II. Yield family models
            for family_name, family in families.items():
                family, _models, _families = self._pop_models(family, datatype)
                assert not _families, f'Nested families in {family_name}: {list(_families.keys())}'

                family['family'] = family_name
                typist.assemble(family, root, copy=False)
                yield from self._read_models(family, datatype, _models)

    def write_index(self, models: list[ModelCard] | None = None) -> None:
        """Serialize ``self.models`` (or the given list) to the catalogue's YAML index file."""
        models = list(self.models.values()) if models is None else models
        logger.debug('Writing index file %s...', self.index_file.name)
        index: dict[str, dict] = {}

        # I. Separate by verb. `serialize` drops fields at their default, so force `verb` back
        # in (it is the grouping key and becomes the top-level YAML key) and drop `modality`
        # whenever it is the plain verb-derived pair (it is re-derived from `verb` on read).
        def _row(card: ModelCard) -> dict[str, Any]:
            row = card.serialize()
            row['verb'] = card.verb
            if row.get('modality') == card.verb.value:
                row.pop('modality', None)
            return row

        # `typist.distill`/`assemble` mangle collection fields on round-trip: a shared `config`
        # collapses to single-item lists, and a family-hoisted `files` list is reordered by the
        # merge (breaking write idempotence). So hold these fields aside per-model — sorting
        # `files` for a canonical order — and re-attach them intact in `_write_models`; only
        # top-level scalars get hoisted.
        raw_models = [_row(card) for card in sorted(models)]
        nested: dict[str, dict] = {}
        for row in raw_models:
            kept = {
                k: row.pop(k) for k in ('config', 'build_args', 'infer_args', 'files') if k in row
            }
            if 'files' in kept:
                kept['files'] = sorted(kept['files'])
            if kept:
                nested[row['myname']] = kept
        for verb, verb_group in it.groupby(raw_models, lambda m: m['verb']):
            verb_models = list(verb_group)

            # Distill shared info into the verb's root node (distill needs >= 2 to compare).
            if len(verb_models) > 1:
                root = typist.distill(verb_models)
            else:
                root = {'verb': verb_models[0].pop('verb')}
            loners, families = map(list, mi.partition(lambda m: 'family' in m, verb_models))

            # II. Build family-grouped models. `families` is a dict keyed by family name (the
            # name is the key, not a body field), matching what `read_index` consumes.
            if families:
                root['families'] = {}
                for family, family_group in it.groupby(families, lambda m: m['family']):
                    family_models = list(family_group)
                    if len(family_models) == 1:
                        loners.append(family_models[0])
                        continue

                    # Distill shared info into family node
                    family_node = typist.distill(family_models)
                    family_node |= self._write_models(family_models, nested)

                    # Populate and save the family to the current verb (drop the redundant name)
                    family_node.pop('family', None)
                    root['families'][family] = family_node

            # III. Build individual models
            if loners:
                root |= self._write_models(loners, nested)

            # IV. Write each verb node to the top-level tree
            del root['verb']
            index[verb] = root

        # V. Serialize to YAML and add some blank lines for parsability
        lines = typist.to_yaml(_yaml_safe(index)).split('\n')
        for i, line in enumerate(lines[1:], 1):
            if self.RGXS.fullmatch('yaml_split_line', line) and not lines[i - 1].endswith(':'):
                lines[i - 1] += '\n'

        # VI. Write the index file to disk
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        self.index_file.write_text('\n'.join(lines))

    def resolve_args(self, card: ModelCard) -> tuple[dict[str, Any], dict[str, Any]]:
        """Resolve a card's effective (build_args, infer_args).

        The config's default trees are layered default -> verb -> family -> myname under the
        card's own values.
        """
        keys = ('default', card.verb.write(), card.family, card.myname)

        def _layer(tree: dict[str, Any], own: dict[str, Any]) -> dict[str, Any]:
            return typist.assemble(dict(own), *(tree.get(k, {}) for k in keys))

        return _layer(self.config.build_args, card.build_args), _layer(
            self.config.infer_args, card.infer_args
        )

    # ------------------
    # `x` Public Methods
    # ------------------
    async def add(self, hfname: str, myname: str, verb: str, family: str = '') -> ModelCard:
        """Create, HF-populate, register, and persist a single new model."""
        assert myname not in self.models, f'Model {myname} already exists in the catalogue.'
        assert hfname and myname and verb, 'Required fields missing for new model.'

        # I. Create the model instance
        model = ModelCard(hfname=hfname, myname=myname, verb=verb, family=family)

        # II. Populate the model with info from the HF api
        await self.refresh_hf_data(model)

        # III. Register and persist
        self.models[myname] = model
        self.write_index()
        return model

    async def refresh(self) -> None:
        """Re-fetch HuggingFace metadata for every local model, then rewrite the index."""
        if not self.models:
            return
        logger.debug('Refreshing %d models...', len(self.models))
        for model in self.models.values():
            await self.refresh_hf_data(model)
        self.write_index()
