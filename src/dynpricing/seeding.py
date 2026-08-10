"""Central seed handling.

All randomness in an experiment descends from a single integer in the experiment
config. Per-run and per-episode seeds are derived through ``SeedSequence``
spawning rather than by arithmetic such as ``base_seed + i``: consecutive
integers can produce correlated streams for some generators, which would couple
runs that the statistics treat as independent.
"""

from __future__ import annotations

import random

import numpy as np

_UINT32_MAX = 2**32 - 1


def derive(base_seed: int, n: int, *, tag: int = 0) -> list[int]:
    """Derive ``n`` independent seeds from ``base_seed``.

    Parameters
    ----------
    base_seed
        Root seed of the experiment.
    n
        Number of seeds to derive.
    tag
        Distinguishes seed families sharing a root, e.g. training vs evaluation,
        so that adding an evaluation stream cannot shift the training stream.

    Returns
    -------
    list of int
        Seeds usable with ``make_rng`` or ``env.reset(seed=...)``.
    """
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    root = np.random.SeedSequence(entropy=base_seed, spawn_key=(tag,))
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in root.spawn(n)]


def make_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    """Return a generator, passing through one that already exists."""
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def seed_libraries(seed: int) -> None:
    """Seed the global RNGs of libraries that offer no explicit generator.

    Only needed for third-party code with hidden global state (PyTorch
    initialisation, ``random`` inside Stable-Baselines3). Project code takes an
    explicit ``Generator`` instead.
    """
    seed = int(seed) & _UINT32_MAX
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeding legacy global state is the point here
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
