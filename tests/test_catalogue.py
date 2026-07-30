############
### I. METADATA ###
############
"""Tests for the model catalogue: ontology, ModelCard deserialization, and Registry round-trips."""

### STANDARD
from datetime import date

### EXTERNAL
import pytest as pyt

### INTERNAL
from mymodel.catalogue import Registry, ModelCard, Modality, Verb, Size, OPTIMIZERS, CLASSIFIERS


############
### II. FIXTURES ###
############
@pyt.fixture(params=[OPTIMIZERS, CLASSIFIERS], ids=['optimizers', 'classifiers'])
def catalogue(request):
    """A loaded Registry for each shipped catalogue."""
    return Registry(request.param)


def _fields(card: ModelCard) -> tuple:
    """A comparable snapshot of a card's identity + key metadata, for round-trip assertions."""
    return (
        card.verb.name,
        card.hfname,
        card.size.name,
        card.license,
        card.family,
        tuple(sorted(card.files)),
        tuple(sorted(card.config.libraries)),
        card.config.m_type,
        card.f_size,
        tuple(sorted(card.papers)),
    )


############
### III. ONTOLOGY ###
############
@pyt.mark.parametrize(
    'text,expected',
    [
        ('text -> image', (Modality.TEXT, Modality.IMAGE)),
        ('text2image', (Modality.TEXT, Modality.IMAGE)),
        ('text to text', (Modality.TEXT, Modality.TEXT)),
        ('text', (Modality.TEXT, Modality.TEXT)),
    ],
)
def test_modality_read_pair(text, expected):
    assert Modality.read_pair(text) == expected


@pyt.mark.parametrize(
    'pair,expected',
    [
        ((Modality.TEXT, Modality.IMAGE), 'text -> image'),
        ((Modality.TEXT, Modality.TEXT), 'text'),
    ],
)
def test_modality_write_pair(pair, expected):
    assert Modality.write_pair(*pair) == expected


@pyt.mark.parametrize(
    'name,size',
    [('bart_lg', Size.LG), ('tapas-seq_md', Size.MD), ('plain', Size(0)), ('x_xs', Size.XS)],
)
def test_size_suffix(name, size):
    assert Size.get_size_suffix(name) == size


def test_verb_carries_modality_pair():
    assert Verb.EMBED.value == (Modality.TEXT, Modality.VECTOR)


############
### IV. MODELCARD DESERIALIZATION ###
############
def test_card_derives_modality_from_verb():
    card = ModelCard(myname='m', hfname='org/m', verb='embed')
    assert card.modality == (Modality.TEXT, Modality.VECTOR)


def test_card_coerces_scalar_and_comma_strings():
    card = ModelCard(
        myname='m',
        hfname='org/m',
        verb='chat',
        papers='2106.05234',
        config={'libraries': 'transformers, safetensors'},
    )
    assert card.papers == {'2106.05234'}
    assert card.config.libraries == {'transformers', 'safetensors'}


def test_card_coerces_two_digit_dates():
    card = ModelCard(myname='m', hfname='org/m', verb='chat', c_time='23-09-21')
    assert card.c_time == date(2023, 9, 21)


def test_card_size_from_name_suffix_when_absent():
    assert ModelCard(myname='foo_xl', hfname='org/foo', verb='chat').size == Size.XL


def test_card_requires_core_keys():
    with pyt.raises(ValueError, match='Missing required keys'):
        ModelCard(myname='m', verb='chat')  # type: ignore[missing-argument]  # missing hfname


def test_card_path_has_no_arch_prefix():
    card = ModelCard(myname='bart_lg', hfname='org/bart', verb='complete', family='bart')
    assert card.path.as_posix() == 'complete/bart/bart_lg'


############
### V. REGISTRY ROUND-TRIP ###
############
def test_catalogue_loads_models(catalogue):
    assert len(catalogue.models) > 0
    assert all(isinstance(m, ModelCard) for m in catalogue.models.values())


def test_full_field_round_trip_is_stable(catalogue, tmp_path):
    out = tmp_path / 'rt.yaml'
    catalogue.index_file = out
    catalogue.write_index()

    reloaded = Registry(out)
    assert set(catalogue.models) == set(reloaded.models)
    for name in catalogue.models:
        assert _fields(catalogue.models[name]) == _fields(reloaded.models[name]), name


def test_write_is_idempotent(catalogue, tmp_path):
    first, second = tmp_path / 'a.yaml', tmp_path / 'b.yaml'
    catalogue.index_file = first
    catalogue.write_index()

    reloaded = Registry(first)
    reloaded.index_file = second
    reloaded.write_index()
    assert first.read_text() == second.read_text()


def test_resolve_args_layers_config_defaults():
    from mymodel.catalogue import RegistryConfig

    cfg = RegistryConfig(build_args={'default': {'dtype': 'auto'}, 'chat': {'max_model_len': 4096}})
    reg = Registry(OPTIMIZERS, cfg)
    card = ModelCard(myname='m', hfname='org/m', verb='chat', build_args={'seed': 1})
    build, _ = reg.resolve_args(card)
    assert build['dtype'] == 'auto' and build['max_model_len'] == 4096 and build['seed'] == 1
