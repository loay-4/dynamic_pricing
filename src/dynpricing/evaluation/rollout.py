"""Running policies in the simulator.

Evaluation seeds are passed in rather than drawn here, so the same episode -- the
same demand shocks -- can be replayed for every method. Comparing methods on
shared randomness removes simulator noise from the differences between them and
leaves only the effect of the decisions, which is what the comparison is about.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from dynpricing.agents.base import Policy
from dynpricing.env.pricing_env import PricingEnv


@dataclass(frozen=True)
class Episode:
    """Per-period record of one season.

    Attributes
    ----------
    margin
        Total reward, including salvage on any unsold stock.
    prices, sales, demand
        Per-period series; ``demand`` is the latent draw before inventory
        censoring, so ``demand - sales`` is unmet demand.
    leftover
        Stock remaining when the season ended.
    stockout_period
        Period in which stock ran out, or ``None`` if it never did.
    """

    margin: float
    prices: np.ndarray
    sales: np.ndarray
    demand: np.ndarray
    leftover: int
    stockout_period: int | None

    @property
    def units_sold(self) -> int:
        return int(self.sales.sum())

    @property
    def lost_sales(self) -> int:
        return int((self.demand - self.sales).sum())


def run_episode(env: PricingEnv, policy: Policy, seed: int) -> Episode:
    """Run one season under ``policy``."""
    env.reset(seed=seed)
    prices, sales, demand = [], [], []
    margin = 0.0

    terminated = False
    while not terminated:
        t, inventory = env.state()
        _, reward, terminated, _, info = env.step(policy.act(t, inventory))
        margin += reward
        prices.append(info["price"])
        sales.append(info["sales"])
        demand.append(info["demand"])

    final_t, leftover = env.state()
    return Episode(
        margin=margin,
        prices=np.asarray(prices),
        sales=np.asarray(sales, dtype=int),
        demand=np.asarray(demand, dtype=int),
        leftover=leftover,
        stockout_period=final_t - 1 if leftover == 0 and env.constrained else None,
    )


def run_episodes(env: PricingEnv, policy: Policy, seeds: Sequence[int]) -> list[Episode]:
    """Run one season per seed."""
    return [run_episode(env, policy, int(s)) for s in seeds]
