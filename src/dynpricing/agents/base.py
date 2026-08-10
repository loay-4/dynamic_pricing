"""Policy interface and the serialisable price table every agent exports.

Because the Markov state of this problem is the pair ``(period, inventory)`` and
both coordinates are finite, any policy -- tabular, bandit or neural -- can be
compiled into a lookup table of price decisions. That is what the serving layer
consumes: it needs numpy and the standard library, never PyTorch or an RL
framework. See the architecture section of the README for the reasoning.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from dynpricing.config import EnvConfig

MAX_TABLE_LEVELS = 4096
"""Cap on inventory levels stored in an exported table.

Above this the table is subsampled on a uniform grid and lookups snap to the
nearest level. The value function is smooth in inventory, so the loss from
snapping is negligible next to the payload and load-time savings.
"""


@runtime_checkable
class Policy(Protocol):
    """A mapping from Markov state to price index.

    Policies are queried by state rather than by encoded observation so that
    tabular and function-approximation agents share one interface; agents that
    need the encoded form call :func:`dynpricing.env.pricing_env.encode_obs`
    themselves.
    """

    name: str

    def act(self, t: int, inventory: int) -> int:
        """Return the index into the price grid to charge in period ``t``."""
        ...


@dataclass(frozen=True)
class PolicyTable:
    """Price decisions for every reachable ``(period, inventory)`` state.

    Attributes
    ----------
    prices
        The price grid; ``actions`` holds indices into it.
    inventory_levels
        Inventory values the columns of ``actions`` correspond to, ascending. A
        single level means the policy ignores inventory, as in the unconstrained
        regime.
    actions
        Integer price indices with shape ``(horizon, len(inventory_levels))``.
    """

    name: str
    prices: np.ndarray
    inventory_levels: np.ndarray
    actions: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        expected = (self.actions.shape[0], len(self.inventory_levels))
        if self.actions.shape != expected:
            raise ValueError(f"actions shape {self.actions.shape} does not match {expected}")
        if self.actions.min() < 0 or self.actions.max() >= len(self.prices):
            raise ValueError("actions contain indices outside the price grid")

    @property
    def horizon(self) -> int:
        return self.actions.shape[0]

    def price(self, t: int, inventory: int) -> float:
        """Look up the price for a state, snapping inventory to the nearest level."""
        if not 0 <= t < self.horizon:
            raise ValueError(f"period {t} outside the season [0, {self.horizon})")
        if inventory <= 0:
            raise ValueError("no price to set: inventory is empty")
        column = int(np.abs(self.inventory_levels - inventory).argmin())
        return float(self.prices[self.actions[t, column]])

    def save(self, path: Path | str) -> Path:
        """Write the table as JSON, readable without this package installed."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "name": self.name,
                    "prices": self.prices.tolist(),
                    "inventory_levels": self.inventory_levels.tolist(),
                    "actions": self.actions.tolist(),
                    "metadata": self.metadata,
                },
                indent=2,
            )
        )
        return path

    @classmethod
    def load(cls, path: Path | str) -> PolicyTable:
        raw = json.loads(Path(path).read_text())
        return cls(
            name=raw["name"],
            prices=np.asarray(raw["prices"], dtype=float),
            inventory_levels=np.asarray(raw["inventory_levels"], dtype=int),
            actions=np.asarray(raw["actions"], dtype=int),
            metadata=raw.get("metadata", {}),
        )


def build_table(
    policy: Policy,
    cfg: EnvConfig,
    *,
    metadata: dict[str, Any] | None = None,
    max_levels: int = MAX_TABLE_LEVELS,
) -> PolicyTable:
    """Compile a policy into a :class:`PolicyTable` by querying every state.

    Parameters
    ----------
    policy
        Any object satisfying :class:`Policy`.
    cfg
        Environment the policy was trained for; fixes the state space.
    metadata
        Extra fields to store alongside the table, e.g. training seed or the
        exact expected value of the policy.
    max_levels
        Upper bound on stored inventory levels.

    Returns
    -------
    PolicyTable
        Table covering periods ``0..horizon-1``.
    """
    levels = inventory_levels(cfg, max_levels)
    fast_path = getattr(policy, "action_table", None)
    if fast_path is not None:
        # Neural policies can answer every state in one batched pass; querying them
        # state by state is thousands of times slower for an identical result.
        actions = fast_path()
    else:
        actions = np.empty((cfg.horizon, len(levels)), dtype=int)
        for t in range(cfg.horizon):
            for j, inventory in enumerate(levels):
                actions[t, j] = policy.act(t, int(inventory))

    return PolicyTable(
        name=policy.name,
        prices=cfg.price_grid.points(),
        inventory_levels=levels,
        actions=actions,
        metadata={"env": _env_summary(cfg), **(metadata or {})},
    )


def dense_actions(table: PolicyTable, cfg: EnvConfig) -> np.ndarray:
    """Re-shape a table for exact policy evaluation.

    Backward induction indexes stock from 0, whereas a policy table starts at 1
    because an empty shelf offers no decision. This restores the leading column.
    """
    if cfg.initial_inventory is None:
        raise ValueError("exact evaluation applies only to a finite-inventory config")
    if len(table.inventory_levels) != cfg.initial_inventory:
        raise ValueError(
            "exact evaluation needs one column per stock level, but the table stores "
            f"{len(table.inventory_levels)} for {cfg.initial_inventory} levels"
        )
    return np.concatenate([np.zeros((cfg.horizon, 1), dtype=int), table.actions], axis=1)


def inventory_levels(cfg: EnvConfig, max_levels: int = MAX_TABLE_LEVELS) -> np.ndarray:
    """Inventory values a table stores for ``cfg``.

    Level 0 is excluded: with no stock there is no decision to make.
    """
    if cfg.initial_inventory is None:
        # Periods decouple, so the policy cannot depend on stock; one level suffices.
        return np.array([1], dtype=int)
    if cfg.initial_inventory <= max_levels:
        return np.arange(1, cfg.initial_inventory + 1, dtype=int)
    return np.unique(np.linspace(1, cfg.initial_inventory, max_levels).astype(int))


def _env_summary(cfg: EnvConfig) -> dict[str, Any]:
    """Fields the serving layer needs to validate a request against the table."""
    return {
        "horizon": cfg.horizon,
        "unit_cost": cfg.unit_cost,
        "initial_inventory": cfg.initial_inventory,
        "price_low": cfg.price_grid.low,
        "price_high": cfg.price_grid.high,
    }
