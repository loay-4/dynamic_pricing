"""Operations-research baselines.

Both are model-based oracles: they read the true demand parameters instead of
learning them, which makes them upper bounds on what their respective decision
rules can achieve rather than competitors to the learning agents. Their purpose
is to separate two different sources of loss -- not knowing the demand model, and
using a decision rule that ignores the future.

``MyopicPolicy``
    Maximises this period's expected margin. Knows the model exactly, so all of
    its regret comes from ignoring that stock sold today is unavailable later.

``StaticPolicy``
    The best single price for the whole season, again under full model knowledge.
    Optimal within the class of constant prices, so the gap between it and the DP
    optimum measures precisely what price adaptation is worth.
"""

from __future__ import annotations

import numpy as np

from dynpricing.config import EnvConfig
from dynpricing.env.demand import DemandModel
from dynpricing.env.sales import SalesTables


class MyopicPolicy:
    """One-step-ahead price optimisation under known demand.

    Expected sales are censored at remaining stock, so the policy is myopic in
    time without being blind to inventory -- the stronger and fairer reading of a
    greedy baseline. In the final period it also counts salvage value on unsold
    units, which makes it exactly optimal there and gives the test suite a state
    where myopic and DP decisions must coincide.
    """

    name = "myopic"

    def __init__(self, cfg: EnvConfig, tables: SalesTables | None = None) -> None:
        self.cfg = cfg
        self.prices = cfg.price_grid.points()
        self.max_stock = cfg.initial_inventory
        if self.max_stock is None:
            self._actions = self._unconstrained_actions()
        else:
            self._actions = self._constrained_actions(
                tables or SalesTables.build(cfg, self.max_stock)
            )

    def _unconstrained_actions(self) -> np.ndarray:
        """One price per period: stock never binds, so sales are uncensored."""
        demand = DemandModel(self.cfg.demand)
        rewards = np.stack(
            [
                (self.prices - self.cfg.unit_cost) * demand.expected_demand(self.prices, t)
                for t in range(self.cfg.horizon)
            ]
        )
        return rewards.argmax(axis=1)

    def _constrained_actions(self, tables: SalesTables) -> np.ndarray:
        """Greedy price per ``(period, stock)``, computed for all states at once."""
        cfg = self.cfg
        margins = (self.prices - cfg.unit_cost)[None, :, None]
        rewards = margins * tables.expected_sales
        # Only in the final period does unsold stock have a value the one-step
        # objective can see; including it makes myopic exactly optimal there.
        stock = np.arange(tables.max_stock + 1)
        rewards[cfg.horizon - 1] += cfg.salvage_value * (
            stock - tables.expected_sales[cfg.horizon - 1]
        )
        return rewards.argmax(axis=1)

    def act(self, t: int, inventory: int) -> int:
        if self.max_stock is None:
            return int(self._actions[t])
        if inventory <= 0:
            return 0
        return int(self._actions[t, min(inventory, self.max_stock)])


class StaticPolicy:
    """A single price held for the whole season, chosen optimally under the model.

    With finite inventory the best constant price is not the myopic one: it has to
    trade throughput against margin so that stock lasts. Found by exact policy
    evaluation of each candidate price rather than by simulation, so no Monte
    Carlo noise enters the reference.
    """

    name = "static"

    def __init__(self, cfg: EnvConfig, action: int, value: float) -> None:
        self.cfg = cfg
        self.action = action
        self.value = value

    @classmethod
    def fit(cls, cfg: EnvConfig, tables: SalesTables | None = None) -> StaticPolicy:
        """Select the best constant price for ``cfg``."""
        if cfg.initial_inventory is None:
            return cls(cfg, *_best_unconstrained_price(cfg))

        # Imported here: the unconstrained branch above must not require the DP
        # machinery, which refuses to run without a finite inventory.
        from dynpricing.agents.dp import BackwardInduction

        solver = BackwardInduction(cfg, tables)
        values = [
            solver.value_of_constant_price(a)[0, cfg.initial_inventory]
            for a in range(cfg.price_grid.n_points)
        ]
        best = int(np.argmax(values))
        return cls(cfg, best, float(values[best]))

    @property
    def price(self) -> float:
        return float(self.cfg.price_grid.points()[self.action])

    def act(self, t: int, inventory: int) -> int:
        return self.action


def _best_unconstrained_price(cfg: EnvConfig) -> tuple[int, float]:
    """Best constant price when stock never binds, summed over the season."""
    demand = DemandModel(cfg.demand)
    prices = cfg.price_grid.points()
    periods = np.arange(cfg.horizon)
    margins = (prices - cfg.unit_cost) * np.array(
        [demand.expected_demand(p, periods).sum() for p in prices]
    )
    best = int(np.argmax(margins))
    return best, float(margins[best])
