"""Tests for the catalogue-driven Semioserve launcher (singleton, status, lifecycle)."""

### STANDARD
import asyncio

### EXTERNAL
import pytest as pyt

### INTERNAL
from mymodel.serve import Semioserve, OpsStance


############
### II. FIXTURES ###
############
@pyt.fixture
def temp_root(tmp_path):
    """A temp directory pre-seeded with the dirs Semioserve.__init__ validates."""
    for d in ('models', 'logs', 'metrics', 'data'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    return tmp_path


############
### III. TESTS ###
############
def test_semioserve_initialization(temp_root):
    # Reset singleton
    Semioserve.INST = None
    app = Semioserve(models=[], host='127.0.0.1', port=8000, dev_mode=True, directory=temp_root)
    assert app.mode == OpsStance.DEV
    assert app.host == '127.0.0.1'
    assert app.port == 8000
    assert app.root == temp_root.resolve()
    assert Semioserve.INST is app


def test_status_reports_active_and_catalogue(temp_root):
    Semioserve.INST = None
    app = Semioserve(models=[], host='127.0.0.1', port=8000, dev_mode=True, directory=temp_root)
    res = asyncio.run(app.status())
    assert 'active' in res
    assert 'catalogue' in res
    assert res['active'] == {}
