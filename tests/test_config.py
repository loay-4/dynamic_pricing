import pytest

from dynpricing import config
from dynpricing.config import EnvConfig, ExperimentConfig


def test_shipped_configs_load(tmp_path):
    env = config.load_named(EnvConfig, "env", "seasonal")
    assert env.initial_inventory is not None
    assert env.price_grid.points()[0] == pytest.approx(env.price_grid.low)

    unconstrained = config.load_named(EnvConfig, "env", "unconstrained")
    assert unconstrained.initial_inventory is None

    experiment = config.load_named(ExperimentConfig, "experiment", "default")
    assert experiment.agents == ("myopic", "static", "dp", "bandit", "ppo")
    for name in experiment.agents:
        assert "kind" in config.load_raw("agent", name)


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(
        "horizon: 10\nunit_cost: 8.0\nelasticty: 2.0\n"
        "price_grid: {low: 10.0, high: 30.0, n_points: 5}\n"
        "demand: {base_demand: 40.0, elasticity: 2.2, ref_price: 18.0}\n"
    )
    with pytest.raises(ValueError, match="unknown key"):
        config.load(EnvConfig, path)


def test_nested_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "bad_nested.yaml"
    path.write_text(
        "horizon: 10\nunit_cost: 8.0\n"
        "price_grid: {low: 10.0, high: 30.0, n_points: 5}\n"
        "demand: {base_demand: 40.0, elasticity: 2.2, ref_price: 18.0, seasonality: 0.3}\n"
    )
    with pytest.raises(ValueError, match="seasonality"):
        config.load(EnvConfig, path)


def test_fractional_value_for_an_int_field_is_rejected(tmp_path):
    path = tmp_path / "fractional.yaml"
    path.write_text(
        "horizon: 10.5\nunit_cost: 8.0\n"
        "price_grid: {low: 10.0, high: 30.0, n_points: 5}\n"
        "demand: {base_demand: 40.0, elasticity: 2.2, ref_price: 18.0}\n"
    )
    with pytest.raises(TypeError, match="integer"):
        config.load(EnvConfig, path)


def test_overrides_reach_nested_keys():
    raw = {"horizon": 10, "demand": {"elasticity": 2.2, "noise_scale": 0.1}}
    out = config.apply_overrides(raw, {"demand.elasticity": "3.0", "horizon": "52"})
    assert out["demand"]["elasticity"] == 3.0
    assert out["horizon"] == 52
    assert raw["demand"]["elasticity"] == 2.2  # inputs stay untouched


def test_override_of_an_unknown_key_raises():
    with pytest.raises(KeyError):
        config.apply_overrides({"horizon": 10}, {"horizen": "20"})
