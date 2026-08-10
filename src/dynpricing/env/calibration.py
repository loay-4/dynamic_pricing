r"""Fitting demand parameters to observed price and sales data.

Optional. The synthetic environment runs standalone, and nothing else in the
package imports this module -- it only produces a :class:`DemandConfig` that can be
written to a YAML file and used like any other.

The estimator is ordinary least squares on logs, which is exactly the right
functional form for constant-elasticity demand:

.. math:: \log q = \log D_0 - \varepsilon \log(p / p_{ref}) + \epsilon

One caveat is worth stating rather than hiding. Observational pricing data is
endogenous: prices are usually set in response to expected demand, so the residual
correlates with the regressor and the elasticity estimate is biased -- typically
towards zero. Recovering a causal elasticity needs an instrument or price
experimentation. The fit here is a descriptive starting point for a simulator, not
a causal claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dynpricing.config import DemandConfig


@dataclass(frozen=True)
class Calibration:
    """Demand parameters estimated from data, with fit diagnostics."""

    base_demand: float
    elasticity: float
    ref_price: float
    noise_scale: float
    r_squared: float
    n_observations: int

    def to_demand_config(
        self,
        season_amplitude: float = 0.0,
        season_period: int = 52,
        season_phase: float = 0.0,
    ) -> DemandConfig:
        """Convert the fit into a usable config.

        Seasonality is not estimated here -- separating a seasonal index from a price
        response needs more structure than a two-parameter regression -- so it is
        passed in explicitly.
        """
        return DemandConfig(
            base_demand=self.base_demand,
            elasticity=self.elasticity,
            ref_price=self.ref_price,
            season_amplitude=season_amplitude,
            season_period=season_period,
            season_phase=season_phase,
            noise_scale=self.noise_scale,
        )


def fit(
    frame: pd.DataFrame,
    price_col: str = "price",
    quantity_col: str = "quantity",
    ref_price: float | None = None,
) -> Calibration:
    """Estimate constant-elasticity demand from a table of prices and quantities.

    Parameters
    ----------
    frame
        Observations, one row per price-quantity pair.
    price_col, quantity_col
        Column names to read.
    ref_price
        Anchor price. Defaults to the median observed price, which keeps the
        intercept interpretable and near the data rather than extrapolated to 1.

    Returns
    -------
    Calibration
        Fitted parameters and diagnostics.

    Raises
    ------
    ValueError
        If fewer than three usable observations remain, or the observed prices show
        no variation to identify an elasticity from.
    """
    missing = {price_col, quantity_col} - set(frame.columns)
    if missing:
        raise ValueError(f"missing column(s): {', '.join(sorted(missing))}")

    # Logs are undefined at zero, and a period with no sales carries no information
    # about the elasticity under this functional form.
    usable = frame[(frame[price_col] > 0) & (frame[quantity_col] > 0)]
    if len(usable) < 3:
        raise ValueError(f"need at least 3 usable observations, got {len(usable)}")

    price = usable[price_col].to_numpy(dtype=float)
    quantity = usable[quantity_col].to_numpy(dtype=float)
    if np.ptp(price) == 0:
        raise ValueError("prices show no variation, so elasticity is not identified")

    anchor = float(np.median(price)) if ref_price is None else float(ref_price)
    x = np.log(price / anchor)
    y = np.log(quantity)
    design = np.column_stack([np.ones_like(x), x])
    (intercept, slope), *_ = np.linalg.lstsq(design, y, rcond=None)

    residuals = y - design @ np.array([intercept, slope])
    total = float(((y - y.mean()) ** 2).sum())
    return Calibration(
        base_demand=float(np.exp(intercept)),
        elasticity=float(-slope),
        ref_price=anchor,
        # Residual spread in logs is exactly the scale of the model's multiplicative
        # shock, though it also absorbs the Poisson sampling noise.
        noise_scale=float(residuals.std(ddof=2)),
        r_squared=1.0 - float((residuals**2).sum()) / total if total > 0 else float("nan"),
        n_observations=len(usable),
    )


def fit_csv(path: Path | str, **kwargs) -> Calibration:
    """Fit from a CSV file with price and quantity columns."""
    return fit(pd.read_csv(path), **kwargs)
