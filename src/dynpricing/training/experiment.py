"""Running a full comparison and writing its results to disk.

Policies are scored by exact expected margin, obtained by evaluating the compiled
policy table with backward induction, rather than by averaging simulated episodes.
The state space is small enough to make this cheap, and it removes evaluation noise
entirely: the spread reported across runs is then attributable to training
randomness alone. Simulation is still used afterwards, to describe behaviour --
stockout rates, price paths -- where the realised distribution is the point.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from dynpricing import config, seeding
from dynpricing.agents import registry
from dynpricing.agents.base import build_table, dense_actions
from dynpricing.agents.dp import BackwardInduction
from dynpricing.config import EnvConfig, ExperimentConfig
from dynpricing.env.pricing_env import PricingEnv
from dynpricing.env.sales import SalesTables
from dynpricing.evaluation.rollout import run_episodes

SEED_TAG_TRAIN = 1
SEED_TAG_EVAL = 2


def run(exp: ExperimentConfig, root: Path | None = None) -> dict[str, Any]:
    """Execute every agent in ``exp`` and write results under its output directory.

    Parameters
    ----------
    exp
        Experiment protocol, naming the environment and the agents to compare.
    root
        Base directory for outputs; defaults to ``exp.output_dir``.

    Returns
    -------
    dict
        The results document, also written as ``results.json``.
    """
    env_cfg = config.load_named(EnvConfig, "env", exp.env)
    if env_cfg.initial_inventory is None:
        raise ValueError(
            f"experiment {exp.name!r} needs a finite-inventory environment for exact "
            "evaluation and a dynamic-programming reference"
        )

    tables = SalesTables.build(env_cfg, env_cfg.initial_inventory)
    solver = BackwardInduction(env_cfg, tables)
    optimum = solver.solve()
    out_dir = (root or Path(exp.output_dir)) / exp.name
    out_dir.mkdir(parents=True, exist_ok=True)

    document: dict[str, Any] = {
        "experiment": asdict(exp),
        "env": config.to_dict(env_cfg),
        "optimal_value": optimum.optimal_value,
        "prices": env_cfg.price_grid.points().tolist(),
        "agents": {},
    }

    for name in exp.agents:
        params = config.load_raw("agent", name)
        # The file name labels the column in the results; `kind` selects the
        # implementation, so a reduced variant can reuse an agent under a new name.
        kind = params.pop("kind", name)
        is_learner = kind in registry.LEARNERS
        print(f"[{name}] {'training' if is_learner else 'solving'}...", flush=True)

        if is_learner:
            record = _run_learner(kind, params, env_cfg, exp, solver, optimum.optimal_value)
        else:
            record = _run_oracle(kind, params, env_cfg, exp, solver, tables, optimum.optimal_value)
        record["kind_name"] = kind

        document["agents"][name] = record
        best = record["curve"][-1]["value_mean"]
        print(f"[{name}] exact value {best:.1f} = {100 * best / optimum.optimal_value:.1f}% "
              f"of optimal", flush=True)

    (out_dir / "results.json").write_text(json.dumps(document, indent=2))
    return document


def _exact_value(policy, env_cfg: EnvConfig, solver: BackwardInduction) -> tuple[float, np.ndarray]:
    """Expected season margin of a policy, plus its compiled action table."""
    table = build_table(policy, env_cfg)
    values = solver.evaluate(dense_actions(table, env_cfg))
    return float(values[0, env_cfg.initial_inventory]), table.actions


def _run_oracle(
    kind: str,
    params: dict[str, Any],
    env_cfg: EnvConfig,
    exp: ExperimentConfig,
    solver: BackwardInduction,
    tables: SalesTables,
    optimal: float,
) -> dict[str, Any]:
    """Score a model-based baseline once; it has no seed dependence."""
    policy = registry.build(kind, env_cfg, seed=exp.base_seed, params=params, tables=tables)
    value, actions = _exact_value(policy, env_cfg, solver)
    return {
        "kind": "oracle",
        "params": params,
        "curve": [
            {
                "steps": 0,
                "value_mean": value,
                "value_low": value,
                "value_high": value,
                "values": [value],
                "regret_mean": optimal - value,
            }
        ],
        "final_values": [value],
        "actions": actions.tolist(),
        "behaviour": _describe(policy, env_cfg, exp),
    }


def _run_learner(
    kind: str,
    params: dict[str, Any],
    env_cfg: EnvConfig,
    exp: ExperimentConfig,
    solver: BackwardInduction,
    optimal: float,
) -> dict[str, Any]:
    """Train a learner over several seeds, scoring it at fixed step budgets."""
    from dynpricing.evaluation.stats import summarise

    budget = registry.total_timesteps(kind, params)
    checkpoints = np.linspace(budget / exp.checkpoints, budget, exp.checkpoints).astype(int)
    seeds = seeding.derive(exp.base_seed, exp.n_runs, tag=SEED_TAG_TRAIN)

    # curve[c] collects one value per run at checkpoint c.
    curve: list[list[float]] = [[] for _ in checkpoints]
    last_policy = None
    last_actions = None

    for run_index, seed in enumerate(seeds):
        seeding.seed_libraries(seed)
        policy = registry.build(kind, env_cfg, seed=seed, params=params)
        spent = 0
        for c, target in enumerate(checkpoints):
            policy.learn(int(target) - spent)
            spent = int(target)
            value, actions = _exact_value(policy, env_cfg, solver)
            curve[c].append(value)
        print(f"  run {run_index + 1}/{exp.n_runs} (seed {seed}): {curve[-1][-1]:.1f}", flush=True)
        last_policy, last_actions = policy, actions

    points = []
    for steps, values in zip(checkpoints, curve, strict=True):
        summary = summarise(values)
        points.append(
            {
                "steps": int(steps),
                "value_mean": summary.mean,
                "value_low": summary.low,
                "value_high": summary.high,
                "values": values,
                "regret_mean": optimal - summary.mean,
            }
        )

    return {
        "kind": "learner",
        "params": params,
        "curve": points,
        "final_values": curve[-1],
        "actions": last_actions.tolist(),
        "behaviour": _describe(last_policy, env_cfg, exp),
    }


def _describe(policy, env_cfg: EnvConfig, exp: ExperimentConfig) -> dict[str, Any]:
    """Simulated behaviour of a final policy, for plots and sanity checking.

    Every agent sees the same evaluation seeds, so differences in the reported
    behaviour reflect the decisions rather than the demand draws.
    """
    seeds = seeding.derive(exp.base_seed, exp.n_rollout_episodes, tag=SEED_TAG_EVAL)
    episodes = run_episodes(PricingEnv(env_cfg), policy, seeds)

    # Episodes that stock out early are shorter, so the price path is averaged only
    # over seasons still running in a given period. A policy that always sells out
    # leaves the tail periods with no observations at all, reported as null.
    padded = np.array(
        [
            np.pad(e.prices, (0, env_cfg.horizon - len(e.prices)), constant_values=np.nan)
            for e in episodes
        ]
    )
    live = (~np.isnan(padded)).sum(axis=0)
    mean_price = np.where(live > 0, np.nansum(padded, axis=0) / np.maximum(live, 1), np.nan)

    return {
        "margin_mean": float(np.mean([e.margin for e in episodes])),
        "units_sold_mean": float(np.mean([e.units_sold for e in episodes])),
        "leftover_mean": float(np.mean([e.leftover for e in episodes])),
        "stockout_rate": float(np.mean([e.stockout_period is not None for e in episodes])),
        "mean_price_path": [None if np.isnan(p) else float(p) for p in mean_price],
        "episodes_running": live.tolist(),
    }
