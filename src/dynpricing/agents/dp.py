"""Exact dynamic programming over the ``(period, inventory)`` state space.

Provides the optimal reference value against which every other method's regret
is measured, and -- through :meth:`BackwardInduction.evaluate` -- the exact
expected value of any tabular policy, with no Monte Carlo error.

The naive recursion loops over inventory levels and demand realisations, which is
quadratic in stock per period and action. Splitting the Bellman update into a
cumulative-sum term for revenue and a convolution term for the continuation value
removes that inner loop: expected continuation value across all inventory levels
is exactly the discrete convolution of the demand pmf with the next period's
value function.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dynpricing.config import EnvConfig
from dynpricing.env.sales import SalesTables


@dataclass(frozen=True)
class DPResult:
    """Output of a backward induction sweep.

    Attributes
    ----------
    values
        Expected remaining margin, shape ``(horizon + 1, inventory + 1)``, indexed
        ``[t, stock]``. Row ``horizon`` holds the terminal salvage value.
    actions
        Greedy price index per state, shape ``(horizon, inventory + 1)``. Column 0
        is meaningless -- with no stock there is no decision -- and is set to 0.
    """

    values: np.ndarray
    actions: np.ndarray

    @property
    def optimal_value(self) -> float:
        """Expected total margin of the optimal policy from a full season start."""
        return float(self.values[0, -1])


class BackwardInduction:
    """Solves and evaluates policies exactly for a finite-inventory pricing problem."""

    def __init__(self, cfg: EnvConfig, tables: SalesTables | None = None) -> None:
        if cfg.initial_inventory is None:
            raise ValueError(
                "backward induction needs a finite inventory; in the unconstrained "
                "regime periods decouple and the myopic price is optimal in closed form"
            )
        self.cfg = cfg
        self.prices = cfg.price_grid.points()
        self.margins = self.prices - cfg.unit_cost
        self.max_stock = cfg.initial_inventory
        self.tables = tables or SalesTables.build(cfg, self.max_stock)
        if self.tables.max_stock != self.max_stock:
            raise ValueError(
                f"sales tables cover {self.tables.max_stock} units, need {self.max_stock}"
            )

    def action_values(self, t: int, a: int, next_values: np.ndarray) -> np.ndarray:
        """Value of charging price ``a`` in period ``t``, for every inventory level.

        Parameters
        ----------
        t
            Period index.
        a
            Price index.
        next_values
            ``V[t + 1]`` over stock levels ``0..max_stock``.

        Returns
        -------
        numpy.ndarray
            Shape ``(max_stock + 1,)``; entry 0 is zero.
        """
        # conv[s] = sum_{k<=s} pmf[k] * V[t+1, s-k]. The k == s term contributes
        # nothing because a stocked-out state carries no remaining value, so this
        # is exactly the sum over k < s that the recursion calls for.
        conv = np.convolve(self.tables.pmf[t, a], next_values)[: self.max_stock + 1]

        values = self.margins[a] * self.tables.expected_sales[t, a] + conv
        values[0] = 0.0
        return values

    def q_values(self, t: int, next_values: np.ndarray) -> np.ndarray:
        """Action values for every ``(inventory, price)`` pair in period ``t``."""
        return np.stack(
            [self.action_values(t, a, next_values) for a in range(len(self.prices))], axis=1
        )

    def solve(self) -> DPResult:
        """Run backward induction to the optimal value function and greedy policy."""
        cfg = self.cfg
        stock = np.arange(self.max_stock + 1)
        values = np.zeros((cfg.horizon + 1, self.max_stock + 1))
        values[cfg.horizon] = cfg.salvage_value * stock
        actions = np.zeros((cfg.horizon, self.max_stock + 1), dtype=int)

        for t in reversed(range(cfg.horizon)):
            q = self.q_values(t, values[t + 1])
            actions[t] = q.argmax(axis=1)
            values[t] = q.max(axis=1)
            values[t, 0] = 0.0
        actions[:, 0] = 0
        return DPResult(values=values, actions=actions)

    def evaluate(self, actions: np.ndarray) -> np.ndarray:
        """Exact value function of a fixed policy.

        Only the prices the policy actually charges are evaluated, so a policy
        using few distinct prices -- a constant price, in the extreme -- costs a
        fraction of a full sweep.

        Parameters
        ----------
        actions
            Price indices with shape ``(horizon, max_stock + 1)``.

        Returns
        -------
        numpy.ndarray
            ``V`` with shape ``(horizon + 1, max_stock + 1)`` for that policy;
            ``V[0, max_stock]`` is its expected season margin.
        """
        cfg = self.cfg
        n_states = self.max_stock + 1
        if actions.shape != (cfg.horizon, n_states):
            raise ValueError(
                f"actions shape {actions.shape} does not match {(cfg.horizon, n_states)}"
            )

        values = np.zeros((cfg.horizon + 1, n_states))
        values[cfg.horizon] = cfg.salvage_value * np.arange(n_states)

        for t in reversed(range(cfg.horizon)):
            used = np.unique(actions[t])
            columns = np.stack([self.action_values(t, int(a), values[t + 1]) for a in used])
            row = np.searchsorted(used, actions[t])
            values[t] = columns[row, np.arange(n_states)]
            values[t, 0] = 0.0
        return values

    def value_of_constant_price(self, a: int) -> np.ndarray:
        """Exact value function of charging price ``a`` in every period."""
        actions = np.full((self.cfg.horizon, self.max_stock + 1), a, dtype=int)
        return self.evaluate(actions)


class DPPolicy:
    """Greedy policy of the exact solution.

    Model-based oracle: it is given the true demand parameters and therefore
    serves as the optimal reference, not as a competing learning method.
    """

    name = "dp"

    def __init__(self, cfg: EnvConfig, result: DPResult) -> None:
        self.cfg = cfg
        self.result = result

    @classmethod
    def fit(cls, cfg: EnvConfig, tables: SalesTables | None = None) -> DPPolicy:
        return cls(cfg, BackwardInduction(cfg, tables).solve())

    @property
    def optimal_value(self) -> float:
        return self.result.optimal_value

    def act(self, t: int, inventory: int) -> int:
        return int(self.result.actions[t, min(inventory, self.cfg.initial_inventory)])
