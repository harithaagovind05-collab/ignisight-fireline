import copy

import pytest

from agents.config import load_config


@pytest.fixture(scope="session")
def _base_config():
    return load_config()


@pytest.fixture
def config(_base_config):
    return copy.deepcopy(_base_config)
