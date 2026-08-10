import dataclasses

import numpy as np
import pytest

from dynpricing.agents.baselines import MyopicPolicy
from dynpricing.agents.dp import BackwardInduction, DPPolicy
from dynpricing.env.pricing_env import PricingEnv
from dynpricing.env.sales import SalesTables
from dynpricing.evaluation.rollout import run_episodes


@pytest.fixture(scope="module")
def solved(seasonal_cfg_module):
    cfg = seasonal_cfg_module
    tables = SalesTables.build(cfg, cfg.initial_inventory)
    solver = BackwardInduction(cfg, tables)
    return cfg, tables, solver, solver.solve()


def policy_actions(policy, cfg):
    """Dense action table over all states, the layout ``evaluate`` expects."""
    return np.stack(
        [[policy.act(t, s) for s in range(cfg.initial_inventory + 1)] for t in range(cfg.horizon)]
    )


def test_terminal_values_are_salvage(solved):
    cfg, _, _, result = solved
    stock = np.arange(cfg.initial_inventory + 1)
    assert result.values[cfg.horizon] == pytest.approx(cfg.salvage_value * stock)


def test_empty_shelf_has_no_value(solved):
    _, _, _, result = solved
    assert np.all(result.values[:, 0] == 0.0)


def test_value_increases_with_stock_and_shrinks_over_time(solved):
    cfg, _, _, result = solved
    for t in range(cfg.horizon):
        assert np.all(np.diff(result.values[t]) >= -1e-9)
    full = cfg.initial_inventory
    assert np.all(np.diff(result.values[:, full]) <= 1e-9)


def test_optimal_price_falls_as_stock_grows(solved):
    """Scarcer stock must never be priced lower -- the shadow price of a unit falls
    as stock accumulates. A violation would indicate a sign or indexing error in
    the Bellman update."""
    cfg, _, _, result = solved
    for t in range(cfg.horizon):
        assert np.all(np.diff(result.actions[t, 1:]) <= 0)


def test_optimal_price_falls_over_time_without_seasonality(seasonal_cfg):
    """With a flat season the only reason to move price is the shrinking horizon,
    which leaves less time to sell and so pushes prices down."""
    cfg = dataclasses.replace(
        seasonal_cfg,
        initial_inventory=150,
        demand=dataclasses.replace(seasonal_cfg.demand, season_amplitude=0.0),
    )
    result = BackwardInduction(cfg).solve()
    for stock in range(1, cfg.initial_inventory + 1):
        assert np.all(np.diff(result.actions[:, stock]) <= 0)


def test_evaluate_reproduces_solve_on_the_optimal_policy(solved):
    """Policy evaluation and value iteration must agree where they overlap."""
    _, _, solver, result = solved
    assert solver.evaluate(result.actions) == pytest.approx(result.values, rel=1e-12)


def test_single_period_optimum_is_the_myopic_choice(seasonal_cfg):
    """Over one period there is no future, so backward induction reduces to the
    greedy rule -- a closed-form check on the Bellman update."""
    cfg = dataclasses.replace(seasonal_cfg, horizon=1, initial_inventory=120)
    tables = SalesTables.build(cfg, cfg.initial_inventory)
    result = BackwardInduction(cfg, tables).solve()
    myopic = MyopicPolicy(cfg, tables)
    assert list(result.actions[0, 1:]) == [myopic.act(0, s) for s in range(1, 121)]


def test_myopic_and_dp_agree_in_the_final_period(solved):
    cfg, tables, _, result = solved
    myopic = MyopicPolicy(cfg, tables)
    last = cfg.horizon - 1
    assert list(result.actions[last, 1:]) == [
        myopic.act(last, s) for s in range(1, cfg.initial_inventory + 1)
    ]


def test_dp_dominates_the_myopic_policy(solved):
    cfg, tables, solver, result = solved
    myopic_value = solver.evaluate(policy_actions(MyopicPolicy(cfg, tables), cfg))
    assert myopic_value[0, cfg.initial_inventory] < result.optimal_value
    # Optimality is stronger than beating myopic on average: it must hold state by state.
    assert np.all(myopic_value <= result.values + 1e-9)


def test_dp_value_matches_simulation(solved):
    """The decisive consistency check: the value the planner computes analytically
    must be the margin the simulator actually pays out. It fails if the demand pmf
    and the demand sampler describe different processes, or if the DP mishandles
    salvage or censoring."""
    cfg, tables, _, result = solved
    policy = DPPolicy(cfg, result)
    env = PricingEnv(cfg)
    episodes = run_episodes(env, policy, seeds=range(4000))

    margins = np.array([e.margin for e in episodes])
    stderr = margins.std(ddof=1) / np.sqrt(len(margins))
    assert abs(margins.mean() - result.optimal_value) < 4 * stderr


def test_constant_price_evaluation_matches_simulation(solved):
    """Same check for a fixed price, where the inventory path is driven purely by
    demand rather than by a state-dependent policy."""
    cfg, _, solver, _ = solved
    action = 12
    value = solver.value_of_constant_price(action)[0, cfg.initial_inventory]

    class Constant:
        name = "constant"

        def act(self, t, inventory):
            return action

    episodes = run_episodes(PricingEnv(cfg), Constant(), seeds=range(4000))
    margins = np.array([e.margin for e in episodes])
    stderr = margins.std(ddof=1) / np.sqrt(len(margins))
    assert abs(margins.mean() - value) < 4 * stderr


def test_unconstrained_config_is_refused(unconstrained_cfg):
    with pytest.raises(ValueError, match="finite inventory"):
        BackwardInduction(unconstrained_cfg)


def test_mismatched_tables_are_refused(seasonal_cfg):
    tables = SalesTables.build(seasonal_cfg, 50)
    with pytest.raises(ValueError, match="sales tables cover"):
        BackwardInduction(seasonal_cfg, tables)


def test_evaluate_rejects_wrong_shaped_actions(solved):
    cfg, _, solver, _ = solved
    with pytest.raises(ValueError, match="does not match"):
        solver.evaluate(np.zeros((cfg.horizon, 3), dtype=int))
