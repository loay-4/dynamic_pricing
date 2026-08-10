import pytest

from dynpricing import config
from dynpricing.config import EnvConfig


@pytest.fixture
def seasonal_cfg() -> EnvConfig:
    return config.load_named(EnvConfig, "env", "seasonal")


@pytest.fixture
def unconstrained_cfg() -> EnvConfig:
    return config.load_named(EnvConfig, "env", "unconstrained")


@pytest.fixture(scope="module")
def seasonal_cfg_module() -> EnvConfig:
    """Module-scoped twin of ``seasonal_cfg``, for sharing a solved DP across tests."""
    return config.load_named(EnvConfig, "env", "seasonal")
