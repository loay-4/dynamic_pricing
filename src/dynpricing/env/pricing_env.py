"""Gymnasium environment for finite-horizon dynamic pricing.

The agent picks one of a fixed set of price points per period and observes the
realised sales. With a finite initial inventory the periods are coupled: units
sold cheaply early are not available for a later demand peak, which is what
makes the problem sequential rather than a repeated one-shot optimisation.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from dynpricing.config import EnvConfig
from dynpricing.env.demand import DemandModel

OBS_DIM = 4
"""Observation layout: [time remaining, inventory left, sin(season), cos(season)]."""


def encode_obs(cfg: EnvConfig, t: int, inventory: int, start_inventory: int) -> np.ndarray:
    """Map the Markov state ``(t, inventory)`` to the agent-facing observation.

    A free function rather than a method so that policies which need the encoded
    form -- a trained network queried outside a live episode, for instance -- use
    exactly the same mapping the environment applied during training.
    """
    phase = 2 * np.pi * (t + cfg.demand.season_phase) / cfg.demand.season_period
    return np.array(
        [
            1.0 - t / cfg.horizon,
            inventory / start_inventory,
            np.sin(phase),
            np.cos(phase),
        ],
        dtype=np.float32,
    )


class PricingEnv(gym.Env[np.ndarray, np.integer]):
    """Single-product pricing over a finite selling season.

    Observations are scaled to roughly unit range so that PPO's default network
    and advantage normalisation work without a separate wrapper. The seasonal
    position is encoded as a sin/cos pair rather than raw ``t`` so the encoding
    is continuous across cycle boundaries.

    Attributes
    ----------
    prices
        The admissible price points; ``action`` indexes into this array.
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig) -> None:
        self.cfg = cfg
        self.demand = DemandModel(cfg.demand)
        self.prices = cfg.price_grid.points()

        self.action_space = spaces.Discrete(cfg.price_grid.n_points)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, -1.0], dtype=np.float32),
            high=np.ones(OBS_DIM, dtype=np.float32),
            dtype=np.float32,
        )

        self.start_inventory = self._resolve_start_inventory()
        self._t = 0
        self._inventory = self.start_inventory
        self._done = False

    def _resolve_start_inventory(self) -> int:
        """Stock at the start of a season; a large finite stand-in when unconstrained.

        Keeping the field an ``int`` in both regimes avoids optional handling all
        through ``step``. The stand-in sits an order of magnitude above the largest
        cumulative demand the season can produce, so it never binds.
        """
        if self.cfg.initial_inventory is not None:
            return self.cfg.initial_inventory
        periods = np.arange(self.cfg.horizon)
        max_expected = self.demand.expected_demand(self.cfg.price_grid.low, periods).sum()
        return int(10 * float(max_expected) + 1000)

    @property
    def constrained(self) -> bool:
        """Whether the inventory constraint is active in this configuration."""
        return self.cfg.initial_inventory is not None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._t = 0
        self._inventory = self.start_inventory
        self._done = False
        return self._obs(), {"inventory": self._inventory}

    def step(self, action: np.integer) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        idx = int(action)
        if not self.action_space.contains(idx):
            raise ValueError(f"action {action!r} outside {self.action_space}")
        if self._done:
            # A stockout ends the season before the horizon, so the guard cannot key
            # on the period alone.
            raise RuntimeError("step called on a finished episode; call reset first")

        price = float(self.prices[idx])
        demand = self.demand.sample(price, self._t, self.np_random)
        sales = min(demand, self._inventory)
        reward = (price - self.cfg.unit_cost) * sales

        self._inventory -= sales
        self._t += 1

        # The horizon is part of the problem definition -- the selling season ends --
        # not an external time limit, so this is termination, not truncation. Marking
        # it truncated would tell RL algorithms to bootstrap a non-existent
        # continuation value past the end of the season.
        terminated = self._t >= self.cfg.horizon or self._inventory == 0
        if terminated:
            reward += self.cfg.salvage_value * self._inventory
            self._done = True

        info = {
            "price": price,
            "demand": demand,
            "sales": sales,
            "lost_sales": demand - sales,
            "inventory": self._inventory,
        }
        return self._obs(), reward, terminated, False, info

    def _obs(self) -> np.ndarray:
        return encode_obs(self.cfg, self._t, self._inventory, self.start_inventory)

    def state(self) -> tuple[int, int]:
        """Current ``(period, inventory)``.

        The Markov state of the underlying MDP, which the tabular agents and the
        DP reference index directly instead of decoding the scaled observation.
        """
        return self._t, self._inventory
