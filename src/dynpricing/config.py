"""Typed configuration objects and a strict YAML loader.

Configs are frozen dataclasses validated at construction time. The loader
rejects unknown keys so that a typo in a YAML file fails loudly instead of
silently falling back to a default.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, TypeVar, Union, get_args, get_origin

import numpy as np
import yaml

T = TypeVar("T")

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"


@dataclass(frozen=True)
class PriceGrid:
    """Admissible price points, uniformly spaced on ``[low, high]``.

    A discrete grid rather than a continuous action range: it keeps the
    dynamic-programming reference tractable, matches how retailers actually
    operate (a handful of price points), and lets bandit and PPO agents share
    one action space.
    """

    low: float
    high: float
    n_points: int

    def __post_init__(self) -> None:
        if self.low <= 0:
            raise ValueError(f"price grid low must be positive, got {self.low}")
        if self.high <= self.low:
            raise ValueError(f"price grid high must exceed low, got {self.high} <= {self.low}")
        if self.n_points < 2:
            raise ValueError(f"price grid needs at least 2 points, got {self.n_points}")

    def points(self) -> np.ndarray:
        """Return the price points, ascending."""
        return np.linspace(self.low, self.high, self.n_points)


@dataclass(frozen=True)
class DemandConfig:
    r"""Parameters of the constant-elasticity demand model.

    Attributes
    ----------
    base_demand
        Expected demand per period at ``ref_price`` with no seasonal effect.
    elasticity
        Price elasticity :math:`\varepsilon > 1`. Values at or below 1 leave the
        margin-maximising price unbounded above, so the pricing problem would be
        ill-posed.
    ref_price
        Anchor price at which expected demand equals ``base_demand``.
    season_amplitude
        Relative swing of the seasonal multiplier, in ``[0, 1)``. Kept below 1 so
        the multiplier stays strictly positive.
    season_period
        Length of one seasonal cycle in periods.
    season_phase
        Phase offset in periods, so a season need not start at its trough.
    noise_scale
        Log-scale of the multiplicative demand shock. 0 disables the shock and
        leaves Poisson sampling noise only.
    """

    base_demand: float
    elasticity: float
    ref_price: float
    season_amplitude: float = 0.0
    season_period: int = 52
    season_phase: float = 0.0
    noise_scale: float = 0.0

    def __post_init__(self) -> None:
        if self.base_demand <= 0:
            raise ValueError(f"base_demand must be positive, got {self.base_demand}")
        if self.elasticity <= 1:
            raise ValueError(
                f"elasticity must exceed 1 for a finite optimal price, got {self.elasticity}"
            )
        if self.ref_price <= 0:
            raise ValueError(f"ref_price must be positive, got {self.ref_price}")
        if not 0 <= self.season_amplitude < 1:
            raise ValueError(
                f"season_amplitude must lie in [0, 1), got {self.season_amplitude}"
            )
        if self.season_period < 1:
            raise ValueError(f"season_period must be at least 1, got {self.season_period}")
        if self.noise_scale < 0:
            raise ValueError(f"noise_scale must be non-negative, got {self.noise_scale}")


@dataclass(frozen=True)
class EnvConfig:
    """Definition of one pricing problem instance.

    ``initial_inventory=None`` removes the stock constraint. In that regime
    periods decouple and the myopic price is optimal, which the test suite uses
    as an analytic reference.
    """

    horizon: int
    unit_cost: float
    price_grid: PriceGrid
    demand: DemandConfig
    initial_inventory: int | None = None
    salvage_value: float = 0.0

    def __post_init__(self) -> None:
        if self.horizon < 1:
            raise ValueError(f"horizon must be at least 1, got {self.horizon}")
        if self.unit_cost < 0:
            raise ValueError(f"unit_cost must be non-negative, got {self.unit_cost}")
        if self.unit_cost >= self.price_grid.high:
            raise ValueError(
                "no profitable price exists: unit_cost "
                f"{self.unit_cost} >= highest price {self.price_grid.high}"
            )
        if self.initial_inventory is not None and self.initial_inventory < 1:
            raise ValueError(
                f"initial_inventory must be at least 1 or null, got {self.initial_inventory}"
            )
        if not 0 <= self.salvage_value < self.price_grid.low:
            # Salvage at or above the cheapest price would make withholding stock
            # weakly better than selling it, which is not the intended problem.
            raise ValueError(
                f"salvage_value must lie in [0, {self.price_grid.low}), got {self.salvage_value}"
            )


@dataclass(frozen=True)
class ExperimentConfig:
    """Evaluation protocol shared by every agent in a comparison.

    ``n_runs`` are independent training runs (each with its own seed stream);
    ``n_eval_episodes`` are evaluation episodes per run. Confidence intervals are
    taken over runs, since runs are the independent unit -- episodes within a run
    share a trained policy and are not exchangeable across it.
    """

    name: str
    env: str
    agents: tuple[str, ...]
    base_seed: int = 20240501
    n_runs: int = 6
    checkpoints: int = 6
    n_rollout_episodes: int = 300
    output_dir: str = "results"

    def __post_init__(self) -> None:
        if not self.agents:
            raise ValueError("experiment must reference at least one agent config")
        if self.n_runs < 2:
            raise ValueError(
                f"need at least 2 runs to quantify across-run spread, got {self.n_runs}"
            )
        if self.checkpoints < 1:
            raise ValueError(f"checkpoints must be positive, got {self.checkpoints}")
        if self.n_rollout_episodes < 1:
            raise ValueError(
                f"n_rollout_episodes must be positive, got {self.n_rollout_episodes}"
            )


def load(cls: type[T], path: Path | str) -> T:
    """Load and validate a YAML file into a config dataclass.

    Parameters
    ----------
    cls
        Target dataclass type.
    path
        Path to the YAML file.

    Returns
    -------
    T
        Validated instance of ``cls``.
    """
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    if not isinstance(raw, Mapping):
        raise TypeError(f"{path}: expected a mapping at the top level, got {type(raw).__name__}")
    try:
        return build(cls, raw)
    except (ValueError, TypeError) as exc:
        raise type(exc)(f"{path}: {exc}") from exc


def load_named(cls: type[T], group: str, name: str, root: Path | None = None) -> T:
    """Load ``<root>/<group>/<name>.yaml``, the layout used by the CLI."""
    root = root or CONFIG_ROOT
    return load(cls, root / group / f"{name}.yaml")


def load_raw(group: str, name: str, root: Path | None = None) -> dict[str, Any]:
    """Load a config file as a plain mapping.

    Used for agent hyperparameters, where the target dataclass is only known once
    the agent has been resolved by name.
    """
    root = root or CONFIG_ROOT
    path = root / group / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no {group} config named {name!r} at {path}")
    return yaml.safe_load(path.read_text()) or {}


def build(cls: type[T], data: Mapping[str, Any]) -> T:
    """Recursively construct a config dataclass from a plain mapping."""
    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")

    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(
            f"unknown key(s) for {cls.__name__}: {', '.join(sorted(unknown))}; "
            f"expected any of {', '.join(sorted(known))}"
        )

    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        kwargs[name] = _coerce(known[name].type, value, f"{cls.__name__}.{name}")
    return cls(**kwargs)


def _coerce(annotation: Any, value: Any, where: str) -> Any:
    """Convert a YAML scalar or mapping to the annotated type."""
    if isinstance(annotation, str):
        # `from __future__ import annotations` turns annotations into strings;
        # resolve against this module's namespace, which holds every config type.
        annotation = eval(annotation, globals())  # noqa: S307 - trusted, module-local

    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if value is None:
            return None
        if len(args) != 1:
            raise TypeError(f"{where}: unions of several types are not supported")
        return _coerce(args[0], value, where)

    if origin in (tuple, list):
        if isinstance(value, str | bytes) or not hasattr(value, "__iter__"):
            raise TypeError(f"{where}: expected a sequence, got {value!r}")
        (item_type, *rest) = get_args(annotation) or (Any,)
        if rest == [Ellipsis] or not rest:
            items = [_coerce(item_type, v, where) for v in value]
        else:
            items = list(value)
        return tuple(items) if origin is tuple else items

    if is_dataclass(annotation):
        if not isinstance(value, Mapping):
            raise TypeError(f"{where}: expected a mapping, got {type(value).__name__}")
        return build(annotation, value)

    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{where}: expected a number, got {value!r}")
        return float(value)

    if annotation is int:
        # Reject 3.5 but accept 3.0, which YAML may produce for an integer field.
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{where}: expected an integer, got {value!r}")
        if float(value) != int(value):
            raise TypeError(f"{where}: expected an integer, got {value!r}")
        return int(value)

    if annotation is str and not isinstance(value, str):
        raise TypeError(f"{where}: expected a string, got {value!r}")

    return value


def apply_overrides(data: dict[str, Any], overrides: Mapping[str, str]) -> dict[str, Any]:
    """Apply ``dotted.key=value`` overrides to a raw config mapping.

    Values are parsed as YAML, so ``null``, numbers and lists work as expected.
    Only existing leaves may be overridden -- creating a key this way is almost
    always a typo.
    """
    out = copy.deepcopy(dict(data))
    for key, raw in overrides.items():
        parts = key.split(".")
        cursor: Any = out
        for part in parts[:-1]:
            if not isinstance(cursor, dict) or part not in cursor:
                raise KeyError(f"override {key!r}: no such config section {part!r}")
            cursor = cursor[part]
        if not isinstance(cursor, dict) or parts[-1] not in cursor:
            raise KeyError(f"override {key!r}: no such config key")
        cursor[parts[-1]] = yaml.safe_load(raw)
    return out


def to_dict(cfg: Any) -> dict[str, Any]:
    """Serialise a config back to plain types, for storing run metadata."""
    return dataclasses.asdict(cfg)
