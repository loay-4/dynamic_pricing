"""PPO agent, wrapping Stable-Baselines3.

Two settings deserve comment. The discount factor is 1.0 because the objective is
undiscounted margin over a fixed season -- discounting would optimise a different
problem than the one the baselines are solving, and would make the regret
comparison meaningless. Rewards are divided by a constant before training because a
per-period margin in the hundreds makes PPO's value loss dominate its policy loss;
scaling is a numerical convenience and leaves the optimal policy unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from gymnasium.wrappers import TransformReward
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from dynpricing.agents.base import inventory_levels
from dynpricing.config import EnvConfig
from dynpricing.env.pricing_env import PricingEnv, encode_obs


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for the PPO agent.

    Attributes
    ----------
    total_timesteps
        Environment steps in a full training run.
    reward_scale
        Divisor applied to rewards during training only.
    n_envs
        Parallel environment copies. Episodes here are only 26 steps, so per-step
        Python overhead dominates; batching several environments roughly doubles
        throughput at no cost to the algorithm.
    net_arch
        Hidden layer sizes shared by policy and value networks.
    """

    total_timesteps: int = 100_000
    learning_rate: float = 3e-4
    n_envs: int = 8
    n_steps: int = 128
    batch_size: int = 64
    n_epochs: int = 10
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    reward_scale: float = 100.0
    net_arch: tuple[int, ...] = field(default_factory=lambda: (64, 64))

    def __post_init__(self) -> None:
        if self.total_timesteps < 1:
            raise ValueError(f"total_timesteps must be positive, got {self.total_timesteps}")
        if self.reward_scale <= 0:
            raise ValueError(f"reward_scale must be positive, got {self.reward_scale}")


class PPOAgent:
    """Proximal Policy Optimisation on the pricing environment."""

    name = "ppo"

    def __init__(self, env_cfg: EnvConfig, seed: int, params: PPOConfig | None = None) -> None:
        self.cfg = env_cfg
        self.params = params or PPOConfig()
        scale = self.params.reward_scale
        venv = make_vec_env(
            lambda: TransformReward(PricingEnv(env_cfg), lambda r: r / scale),
            n_envs=self.params.n_envs,
            seed=seed,
        )
        self.model = PPO(
            "MlpPolicy",
            venv,
            learning_rate=self.params.learning_rate,
            n_steps=self.params.n_steps,
            batch_size=self.params.batch_size,
            n_epochs=self.params.n_epochs,
            gamma=1.0,
            gae_lambda=self.params.gae_lambda,
            ent_coef=self.params.ent_coef,
            policy_kwargs={"net_arch": list(self.params.net_arch)},
            seed=seed,
            verbose=0,
        )
        self._start_inventory = PricingEnv(env_cfg).start_inventory

    def learn(self, steps: int) -> None:
        """Continue training for ``steps`` environment steps."""
        self.model.learn(total_timesteps=steps, reset_num_timesteps=False)

    def act(self, t: int, inventory: int) -> int:
        obs = encode_obs(self.cfg, t, inventory, self._start_inventory)
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)

    def action_table(self) -> np.ndarray:
        """Greedy actions for every table state, in one batched forward pass.

        Exporting state by state would mean thousands of separate predict calls per
        checkpoint, which dominates runtime for no benefit.
        """
        levels = inventory_levels(self.cfg)
        obs = np.stack(
            [
                encode_obs(self.cfg, t, int(stock), self._start_inventory)
                for t in range(self.cfg.horizon)
                for stock in levels
            ]
        )
        actions, _ = self.model.predict(obs, deterministic=True)
        return np.asarray(actions, dtype=int).reshape(self.cfg.horizon, len(levels))
