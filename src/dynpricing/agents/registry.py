"""Mapping from agent names to constructors.

Keeps the experiment runner free of any knowledge of individual agents: it asks for
a name and gets something with ``act``, plus a ``learn`` method if the agent trains.
"""

from __future__ import annotations

from typing import Any

from dynpricing import config
from dynpricing.agents.bandit import BanditAgent, BanditConfig
from dynpricing.agents.base import Policy
from dynpricing.agents.baselines import MyopicPolicy, StaticPolicy
from dynpricing.agents.dp import DPPolicy
from dynpricing.config import EnvConfig
from dynpricing.env.sales import SalesTables

ORACLES = ("myopic", "static", "dp")
"""Agents given the true demand model instead of learning it from interaction."""

LEARNERS = ("bandit", "ppo")


def build(
    name: str,
    env_cfg: EnvConfig,
    seed: int,
    params: dict[str, Any] | None = None,
    tables: SalesTables | None = None,
) -> Policy:
    """Construct an agent by name.

    Parameters
    ----------
    name
        One of :data:`ORACLES` or :data:`LEARNERS`.
    env_cfg
        Environment the agent is built for.
    seed
        Training seed; ignored by the oracles, which are deterministic.
    params
        Raw hyperparameters from the agent's YAML file.
    tables
        Precomputed sales tables, shared between oracles to avoid rebuilding them.
    """
    params = params or {}
    if name == "myopic":
        return MyopicPolicy(env_cfg, tables)
    if name == "static":
        return StaticPolicy.fit(env_cfg, tables)
    if name == "dp":
        return DPPolicy.fit(env_cfg, tables)
    if name == "bandit":
        return BanditAgent(env_cfg, seed, config.build(BanditConfig, params))
    if name == "ppo":
        # Imported lazily so that the oracles and the bandit stay usable without
        # PyTorch and Stable-Baselines3 installed.
        from dynpricing.agents.ppo import PPOAgent, PPOConfig

        return PPOAgent(env_cfg, seed, config.build(PPOConfig, params))
    raise KeyError(f"unknown agent {name!r}; expected one of {ORACLES + LEARNERS}")


def total_timesteps(name: str, params: dict[str, Any] | None = None) -> int:
    """Training budget of a learner, in environment steps."""
    params = params or {}
    if name == "bandit":
        return config.build(BanditConfig, params).total_timesteps
    if name == "ppo":
        from dynpricing.agents.ppo import PPOConfig

        return config.build(PPOConfig, params).total_timesteps
    raise KeyError(f"{name!r} is not a learner")
