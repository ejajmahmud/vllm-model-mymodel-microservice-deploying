"""The model catalogue: a HuggingFace-backed, YAML-persisted registry of inference models.

Migrated out of the `ai` monorepo and decoupled from its architectonic scaffolding. Every model
is a :class:`ModelCard` placed in the input/output-type ontology by its :class:`Verb` and
:class:`Modality` pair; a :class:`Registry` owns one YAML catalogue file plus its live cards.
"""

from pathlib import Path

from .ontology import Modality, Verb, Size
from .card import ModelCard
from .registry import Registry, RegistryConfig, DEFAULT_MODEL_DIR

# Seed catalogues shipped with the repo (the versioned source of truth).
DATA_DIR = Path(__file__).parent / 'data'
OPTIMIZERS = DATA_DIR / 'optimizers.yaml'  # generative/transformer models (CHAT, CODE, DRAW, ...)
CLASSIFIERS = DATA_DIR / 'classifiers.yaml'  # reductive models (EMBED, SEGMENT, SCORE, ...)

__all__ = [
    'Modality',
    'Verb',
    'Size',
    'ModelCard',
    'Registry',
    'RegistryConfig',
    'DEFAULT_MODEL_DIR',
    'DATA_DIR',
    'OPTIMIZERS',
    'CLASSIFIERS',
]
