import dataclasses

import numpy as np
import pytest

from dynpricing.agents.baselines import MyopicPolicy, StaticPolicy
from dynpricing.agents.dp import BackwardInduction
from dynpricing.env.sales import SalesTables

CLOSED_FORM_UNCONSTRAINED = 8.0 * 2.2 / (2.2 - 1.0)  # c * e / (e - 1) = 14.67


def test_myopic_recovers_the_closed_form_price(unconstrained_cfg):
    """With no stock limit and no seasonality the greedy price is known exactly."""
    policy = MyopicPolicy(unconstrained_cfg)
    prices = unconstrained_cfg.price_grid.points()
    nearest = prices[int(np.abs(prices - CLOSED_FORM_UNCONSTRAINED).argmin())]
    for t in (0, 7, unconstrained_cfg.horizon - 1):
        assert prices[policy.act(t, 10**6)] == pytest.approx(nearest)


def test_static_recovers_the_closed_form_price(unconstrained_cfg):
    policy = StaticPolicy.fit(unconstrained_cfg)
    prices = unconstrained_cfg.price_grid.points()
    nearest = prices[int(np.abs(prices - CLOSED_FORM_UNCONSTRAINED).argmin())]
    assert policy.price == pytest.approx(nearest)


def test_myopic_prices_up_when_stock_is_scarce(seasonal_cfg):
    """Censoring makes cheap prices worthless once stock cannot cover the demand
    they would generate, so even a greedy rule raises price as stock runs down."""
    cfg = dataclasses.replace(seasonal_cfg, initial_inventory=200)
    policy = MyopicPolicy(cfg)
    prices = cfg.price_grid.points()
    assert prices[policy.act(0, 3)] > prices[policy.act(0, 200)]


def test_myopic_ignores_scarcity_relative_to_dp(seasonal_cfg):
    """The defining weakness of the greedy rule: with plenty of stock it prices for
    this period alone and so undercuts the optimal policy."""
    cfg = dataclasses.replace(seasonal_cfg, initial_inventory=200)
    tables = SalesTables.build(cfg, cfg.initial_inventory)
    myopic = MyopicPolicy(cfg, tables)
    optimal = BackwardInduction(cfg, tables).solve()
    full = cfg.initial_inventory
    assert myopic.act(0, full) < optimal.actions[0, full]


def test_static_is_the_best_constant_price(seasonal_cfg):
    cfg = dataclasses.replace(seasonal_cfg, initial_inventory=150)
    tables = SalesTables.build(cfg, cfg.initial_inventory)
    solver = BackwardInduction(cfg, tables)
    best = StaticPolicy.fit(cfg, tables)

    values = [
        solver.value_of_constant_price(a)[0, cfg.initial_inventory]
        for a in range(cfg.price_grid.n_points)
    ]
    assert best.action == int(np.argmax(values))
    assert best.value == pytest.approx(max(values))


def test_static_beats_myopic_but_not_dp(seasonal_cfg):
    cfg = dataclasses.replace(seasonal_cfg, initial_inventory=150)
    tables = SalesTables.build(cfg, cfg.initial_inventory)
    solver = BackwardInduction(cfg, tables)
    optimal = solver.solve().optimal_value
    static = StaticPolicy.fit(cfg, tables).value
    myopic_actions = np.stack(
        [
            [MyopicPolicy(cfg, tables).act(t, s) for s in range(cfg.initial_inventory + 1)]
            for t in range(cfg.horizon)
        ]
    )
    myopic = solver.evaluate(myopic_actions)[0, cfg.initial_inventory]
    assert myopic < static < optimal


def test_static_prices_above_the_myopic_price_under_scarcity(seasonal_cfg):
    """Holding one price all season, the best choice must ration stock, which means
    charging more than the greedy per-period price."""
    cfg = dataclasses.replace(seasonal_cfg, initial_inventory=150)
    tables = SalesTables.build(cfg, cfg.initial_inventory)
    assert StaticPolicy.fit(cfg, tables).action > MyopicPolicy(cfg, tables).act(0, 150)


def test_myopic_is_inventory_independent_when_unconstrained(unconstrained_cfg):
    policy = MyopicPolicy(unconstrained_cfg)
    assert policy.act(3, 50) == policy.act(3, 10**6)
