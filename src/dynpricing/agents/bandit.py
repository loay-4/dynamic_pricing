"""Contextual bandit over a discretised state.

The context is the period paired with a coarse bucket of remaining stock, and each
price on the grid is an arm. Arm values are estimated by their sample mean of the
*immediate* margin, with a UCB bonus driving exploration.

This is a deliberately faithful bandit, which means it has no mechanism for credit
assignment across periods: it cannot represent the fact that selling a unit now
removes it from a later, better-priced period. Its achievable ceiling is therefore
the myopic policy, not the optimum. That limitation is the point of including it --
it isolates how much of the gap to optimal comes from lacking a model of the future
rather than from lacking knowledge of demand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dynpricing.config import EnvConfig
from dynpricing.env.pricing_env import PricingEnv


@dataclass(frozen=True)
class BanditConfig:
    """Hyperparameters of the contextual bandit.

    Attributes
    ----------
    total_timesteps
        Environment steps in a full training run.
    inventory_bins
        Number of buckets the stock level is discretised into. More bins sharpen
        the policy but spread the same data over more cells.
    exploration
        Multiplier on the UCB bonus. 0 gives pure greedy.
    """

    total_timesteps: int = 150_000
    inventory_bins: int = 10
    exploration: float = 1.0

    def __post_init__(self) -> None:
        if self.total_timesteps < 1:
            raise ValueError(f"total_timesteps must be positive, got {self.total_timesteps}")
        if self.inventory_bins < 1:
            raise ValueError(f"inventory_bins must be positive, got {self.inventory_bins}")
        if self.exploration < 0:
            raise ValueError(f"exploration must be non-negative, got {self.exploration}")


class BanditAgent:
    """UCB over prices, conditioned on a discretised ``(period, stock)`` context."""

    name = "bandit"

    def __init__(self, env_cfg: EnvConfig, seed: int, params: BanditConfig | None = None) -> None:
        self.cfg = env_cfg
        self.params = params or BanditConfig()
        self.env = PricingEnv(env_cfg)
        self.rng = np.random.default_rng(seed)

        bins = 1 if env_cfg.initial_inventory is None else self.params.inventory_bins
        shape = (env_cfg.horizon, bins, env_cfg.price_grid.n_points)
        self.counts = np.zeros(shape, dtype=int)
        self.sums = np.zeros(shape)
        self.sums_sq = np.zeros(shape)
        self.steps_seen = 0

    def _bucket(self, inventory: int) -> int:
        """Map remaining stock to its context bucket."""
        max_stock = self.cfg.initial_inventory
        if max_stock is None:
            return 0
        bins = self.counts.shape[1]
        return min(int(min(inventory, max_stock) / max_stock * bins), bins - 1)

    def _ucb_choice(self, t: int, bucket: int) -> int:
        counts = self.counts[t, bucket]
        unseen = np.flatnonzero(counts == 0)
        if unseen.size:
            return int(self.rng.choice(unseen))

        means = self.sums[t, bucket] / counts
        variance = np.maximum(self.sums_sq[t, bucket] / counts - means**2, 0.0)
        # The bonus is scaled by each arm's own observed spread rather than by a
        # fixed reward bound, which the agent has no way of knowing in advance.
        bonus = np.sqrt(variance) * np.sqrt(np.log(max(self.steps_seen, 2)) / counts)
        return int(np.argmax(means + self.params.exploration * bonus))

    def learn(self, steps: int) -> None:
        """Interact for roughly ``steps`` environment steps, updating arm estimates.

        The final episode is always played to its end, so the realised budget can
        overshoot slightly.
        """
        used = 0
        while used < steps:
            self.env.reset(seed=int(self.rng.integers(2**31)))
            terminated = False
            while not terminated:
                t, inventory = self.env.state()
                bucket = self._bucket(inventory)
                action = self._ucb_choice(t, bucket)
                _, reward, terminated, _, _ = self.env.step(action)

                self.counts[t, bucket, action] += 1
                self.sums[t, bucket, action] += reward
                self.sums_sq[t, bucket, action] += reward**2
                self.steps_seen += 1
                used += 1

    def act(self, t: int, inventory: int) -> int:
        """Greedy price for a state, ignoring the exploration bonus."""
        bucket = self._bucket(inventory)
        counts = self.counts[t, bucket]
        if not counts.any():
            # Nothing learned for this context yet; the middle of the grid is a
            # less arbitrary fallback than either extreme.
            return self.cfg.price_grid.n_points // 2
        means = np.where(counts > 0, self.sums[t, bucket] / np.maximum(counts, 1), -np.inf)
        return int(np.argmax(means))
