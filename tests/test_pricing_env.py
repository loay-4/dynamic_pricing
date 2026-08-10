import dataclasses

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from dynpricing.config import DemandConfig, EnvConfig, PriceGrid
from dynpricing.env.pricing_env import PricingEnv


def rollout(env, actions, seed=0):
    """Run an episode with a fixed action sequence, returning per-step records."""
    env.reset(seed=seed)
    steps = []
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        steps.append((obs, reward, terminated, truncated, info))
        if terminated or truncated:
            break
    return steps


def test_passes_gymnasium_api_checker(seasonal_cfg):
    check_env(PricingEnv(seasonal_cfg), skip_render_check=True)


def test_reset_restores_the_initial_state(seasonal_cfg):
    env = PricingEnv(seasonal_cfg)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["inventory"] == seasonal_cfg.initial_inventory
    assert env.state() == (0, seasonal_cfg.initial_inventory)

    rollout(env, [5] * 4, seed=0)
    env.reset(seed=0)
    assert env.state() == (0, seasonal_cfg.initial_inventory)


def test_same_seed_reproduces_the_episode(seasonal_cfg):
    env = PricingEnv(seasonal_cfg)
    actions = [3, 7, 12, 0, 20] * 4
    first = [s[1] for s in rollout(env, actions, seed=42)]
    second = [s[1] for s in rollout(env, actions, seed=42)]
    assert first == second


def test_different_seeds_diverge(seasonal_cfg):
    env = PricingEnv(seasonal_cfg)
    actions = [10] * seasonal_cfg.horizon
    a = [s[1] for s in rollout(env, actions, seed=1)]
    b = [s[1] for s in rollout(env, actions, seed=2)]
    assert a != b


def test_reward_is_margin_times_sales(seasonal_cfg):
    env = PricingEnv(seasonal_cfg)
    for _, reward, terminated, _, info in rollout(env, [4, 9, 15] * 3, seed=7):
        expected = (info["price"] - seasonal_cfg.unit_cost) * info["sales"]
        if terminated:
            expected += seasonal_cfg.salvage_value * info["inventory"]
        assert reward == pytest.approx(expected)


def test_inventory_accounting_closes_over_an_episode(seasonal_cfg):
    env = PricingEnv(seasonal_cfg)
    steps = rollout(env, [8] * seasonal_cfg.horizon, seed=3)
    sold = sum(info["sales"] for *_, info in steps)
    assert steps[-1][4]["inventory"] == seasonal_cfg.initial_inventory - sold

    total = sum(reward for _, reward, *_ in steps)
    margin = sum((info["price"] - seasonal_cfg.unit_cost) * info["sales"] for *_, info in steps)
    salvage = seasonal_cfg.salvage_value * steps[-1][4]["inventory"]
    assert total == pytest.approx(margin + salvage)


def test_action_selects_the_expected_price(seasonal_cfg):
    env = PricingEnv(seasonal_cfg)
    env.reset(seed=0)
    _, _, _, _, info = env.step(0)
    assert info["price"] == pytest.approx(seasonal_cfg.price_grid.low)

    env.reset(seed=0)
    _, _, _, _, info = env.step(seasonal_cfg.price_grid.n_points - 1)
    assert info["price"] == pytest.approx(seasonal_cfg.price_grid.high)


def test_sales_are_censored_by_inventory(seasonal_cfg):
    cfg = dataclasses.replace(seasonal_cfg, initial_inventory=3)
    env = PricingEnv(cfg)
    env.reset(seed=0)
    # The cheapest price makes expected demand far exceed three units.
    _, reward, terminated, _, info = env.step(0)
    assert info["sales"] == 3
    assert info["lost_sales"] == info["demand"] - 3
    assert info["inventory"] == 0
    assert terminated
    assert reward == pytest.approx((info["price"] - cfg.unit_cost) * 3)


def test_leftover_stock_earns_salvage_value(seasonal_cfg):
    """A price high enough to suppress demand leaves stock, which must be salvaged."""
    cfg = dataclasses.replace(seasonal_cfg, horizon=2, initial_inventory=500)
    env = PricingEnv(cfg)
    steps = rollout(env, [cfg.price_grid.n_points - 1] * 2, seed=11)
    leftover = steps[-1][4]["inventory"]
    assert leftover > 0
    _, reward, terminated, _, info = steps[-1]
    assert terminated
    assert reward == pytest.approx(
        (info["price"] - cfg.unit_cost) * info["sales"] + cfg.salvage_value * leftover
    )


def test_episode_terminates_at_the_horizon_without_truncation(seasonal_cfg):
    cfg = dataclasses.replace(seasonal_cfg, initial_inventory=10**6)
    env = PricingEnv(cfg)
    steps = rollout(env, [10] * cfg.horizon, seed=0)
    assert len(steps) == cfg.horizon
    assert steps[-1][2] is True
    assert all(s[3] is False for s in steps)
    assert env.state()[0] == cfg.horizon


@pytest.mark.parametrize("stock", [3, 10**6], ids=["ends_by_stockout", "ends_at_horizon"])
def test_stepping_a_finished_episode_raises(seasonal_cfg, stock):
    cfg = dataclasses.replace(seasonal_cfg, initial_inventory=stock)
    env = PricingEnv(cfg)
    steps = rollout(env, [0] * cfg.horizon, seed=0)
    assert steps[-1][2] is True
    with pytest.raises(RuntimeError, match="reset"):
        env.step(10)


def test_action_outside_the_grid_raises(seasonal_cfg):
    env = PricingEnv(seasonal_cfg)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="outside"):
        env.step(seasonal_cfg.price_grid.n_points)


def test_observation_tracks_time_and_stock(seasonal_cfg):
    env = PricingEnv(seasonal_cfg)
    obs, _ = env.reset(seed=0)
    assert obs[0] == pytest.approx(1.0)
    assert obs[1] == pytest.approx(1.0)

    time_left, stock_left = [obs[0]], [obs[1]]
    for obs, *_ in rollout(env, [6] * seasonal_cfg.horizon, seed=0):
        assert env.observation_space.contains(obs)
        time_left.append(obs[0])
        stock_left.append(obs[1])
    assert np.all(np.diff(time_left) < 0)
    assert np.all(np.diff(stock_left) <= 0)


def test_seasonal_encoding_is_periodic(seasonal_cfg):
    """sin/cos of the seasonal phase must return to its start after one period."""
    cfg = dataclasses.replace(seasonal_cfg, horizon=seasonal_cfg.demand.season_period + 1,
                              initial_inventory=10**6)
    env = PricingEnv(cfg)
    start, _ = env.reset(seed=0)
    steps = rollout(env, [10] * cfg.horizon, seed=0)
    after_one_cycle = steps[cfg.demand.season_period - 1][0]
    assert after_one_cycle[2:] == pytest.approx(start[2:], abs=1e-6)


def test_unconstrained_config_never_stocks_out(unconstrained_cfg):
    env = PricingEnv(unconstrained_cfg)
    assert env.constrained is False
    steps = rollout(env, [0] * unconstrained_cfg.horizon, seed=0)
    assert len(steps) == unconstrained_cfg.horizon
    assert steps[-1][4]["lost_sales"] == 0


def test_config_rejects_inconsistent_economics():
    grid = PriceGrid(low=10.0, high=30.0, n_points=21)
    demand = DemandConfig(base_demand=40.0, elasticity=2.2, ref_price=18.0)
    with pytest.raises(ValueError, match="no profitable price"):
        EnvConfig(horizon=10, unit_cost=35.0, price_grid=grid, demand=demand)
    with pytest.raises(ValueError, match="salvage_value"):
        EnvConfig(horizon=10, unit_cost=8.0, price_grid=grid, demand=demand, salvage_value=12.0)
    with pytest.raises(ValueError, match="elasticity"):
        DemandConfig(base_demand=40.0, elasticity=0.8, ref_price=18.0)
