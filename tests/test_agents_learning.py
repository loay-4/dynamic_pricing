import dataclasses

import numpy as np
import pytest

from dynpricing.agents import registry
from dynpricing.agents.bandit import BanditAgent, BanditConfig
from dynpricing.agents.base import build_table, dense_actions
from dynpricing.agents.dp import BackwardInduction

pytest.importorskip("stable_baselines3")


@pytest.fixture
def small_cfg(seasonal_cfg):
    """A shorter, smaller season, so learning tests stay quick."""
    return dataclasses.replace(seasonal_cfg, horizon=8, initial_inventory=60)


def test_bandit_context_buckets_cover_the_stock_range(small_cfg):
    agent = BanditAgent(small_cfg, seed=0, params=BanditConfig(inventory_bins=5))
    assert agent._bucket(1) == 0
    assert agent._bucket(small_cfg.initial_inventory) == 4
    assert agent._bucket(small_cfg.initial_inventory + 100) == 4


def test_bandit_uses_a_single_bucket_when_unconstrained(unconstrained_cfg):
    agent = BanditAgent(unconstrained_cfg, seed=0)
    assert agent.counts.shape[1] == 1


def test_bandit_falls_back_to_mid_grid_before_learning(small_cfg):
    agent = BanditAgent(small_cfg, seed=0)
    assert agent.act(0, small_cfg.initial_inventory) == small_cfg.price_grid.n_points // 2


def test_bandit_learns_and_respects_its_budget(small_cfg):
    agent = BanditAgent(small_cfg, seed=1)
    agent.learn(500)
    assert 500 <= agent.counts.sum() < 500 + small_cfg.horizon
    assert agent.act(0, small_cfg.initial_inventory) < small_cfg.price_grid.n_points


def test_bandit_prefers_an_arm_that_pays_better(small_cfg):
    """A hand-seeded estimate must drive the greedy choice, confirming that act
    reads the statistics it accumulates rather than re-exploring."""
    agent = BanditAgent(small_cfg, seed=0)
    agent.counts[0, -1, 7] = 10
    agent.sums[0, -1, 7] = 900.0
    agent.counts[0, -1, 3] = 10
    agent.sums[0, -1, 3] = 100.0
    assert agent.act(0, small_cfg.initial_inventory) == 7


def test_bandit_is_reproducible(small_cfg):
    values = []
    for _ in range(2):
        agent = BanditAgent(small_cfg, seed=42)
        agent.learn(400)
        values.append(agent.sums.copy())
    assert np.array_equal(values[0], values[1])


def test_ppo_exports_the_same_table_both_ways(small_cfg):
    """The batched export exists only for speed, so it must agree exactly with
    querying the policy one state at a time."""
    agent = registry.build("ppo", small_cfg, seed=0, params={"total_timesteps": 256, "n_envs": 2})
    agent.learn(256)

    batched = agent.action_table()
    one_by_one = np.array(
        [[agent.act(t, s) for s in range(1, small_cfg.initial_inventory + 1)]
         for t in range(small_cfg.horizon)]
    )
    assert np.array_equal(batched, one_by_one)


def test_ppo_produces_an_evaluable_policy(small_cfg):
    agent = registry.build("ppo", small_cfg, seed=0, params={"total_timesteps": 256, "n_envs": 2})
    agent.learn(256)
    solver = BackwardInduction(small_cfg)
    value = solver.evaluate(dense_actions(build_table(agent, small_cfg), small_cfg))
    assert 0 <= value[0, small_cfg.initial_inventory] <= solver.solve().optimal_value + 1e-9


def test_registry_rejects_an_unknown_agent(small_cfg):
    with pytest.raises(KeyError, match="unknown agent"):
        registry.build("qlearning", small_cfg, seed=0)


def test_registry_reports_learner_budgets():
    assert registry.total_timesteps("bandit", {"total_timesteps": 1234}) == 1234
    assert registry.total_timesteps("ppo", {"total_timesteps": 4321}) == 4321
    with pytest.raises(KeyError, match="not a learner"):
        registry.total_timesteps("dp", {})
