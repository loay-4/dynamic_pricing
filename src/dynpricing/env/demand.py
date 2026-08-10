r"""Price-dependent demand model.

Expected demand is constant-elasticity in price, scaled by a seasonal factor:

.. math::
    \lambda(p, t) = D_0 \, (p / p_{ref})^{-\varepsilon} \, s(t),
    \qquad s(t) = 1 + a \sin\!\big(2\pi (t + \phi) / T\big)

Realised demand is Poisson around a log-normally perturbed rate. The two noise
sources model different things and are both wanted: Poisson captures the
integer, arrival-like nature of unit sales, while the log-normal shock adds the
overdispersion that retail series show in practice and that a pure Poisson
model understates.

The class exposes both a sampler (for the simulator) and an exact pmf (for the
dynamic-programming reference), so the two never drift apart.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from dynpricing.config import DemandConfig

QUAD_NODES = 21
"""Gauss-Hermite nodes used to integrate out the log-normal shock.

21 nodes hold the pmf error near machine precision for the shock scales used
here (<= 0.5), while keeping the DP transition build cheap.
"""


class DemandModel:
    """Constant-elasticity demand with seasonality and multiplicative noise."""

    def __init__(self, cfg: DemandConfig, quad_nodes: int = QUAD_NODES) -> None:
        self.cfg = cfg
        if cfg.noise_scale > 0:
            nodes, weights = np.polynomial.hermite.hermgauss(quad_nodes)
            # Change of variables from the Hermite weight exp(-x^2) to a standard
            # normal: z = sqrt(2) x, weights normalised by sqrt(pi).
            self._shock = np.exp(np.sqrt(2) * cfg.noise_scale * nodes - 0.5 * cfg.noise_scale**2)
            self._quad_weights = weights / np.sqrt(np.pi)
        else:
            self._shock = np.ones(1)
            self._quad_weights = np.ones(1)

    def seasonal_factor(self, t: int | np.ndarray) -> np.ndarray:
        """Seasonal multiplier at period ``t``."""
        cfg = self.cfg
        phase = 2 * np.pi * (np.asarray(t, dtype=float) + cfg.season_phase) / cfg.season_period
        return 1.0 + cfg.season_amplitude * np.sin(phase)

    def expected_demand(self, price: float | np.ndarray, t: int | np.ndarray) -> np.ndarray:
        """Expected demand, before any inventory censoring.

        The log-normal shock is mean-one by construction, so it does not enter
        here -- which is exactly why the shock carries the ``-sigma^2/2``
        correction in :meth:`sample`.
        """
        cfg = self.cfg
        price = np.asarray(price, dtype=float)
        if np.any(price <= 0):
            raise ValueError("prices must be positive")
        relative = price / cfg.ref_price
        return cfg.base_demand * relative**-cfg.elasticity * self.seasonal_factor(t)

    def sample(self, price: float, t: int, rng: np.random.Generator) -> int:
        """Draw realised demand for one period."""
        rate = float(self.expected_demand(price, t))
        if self.cfg.noise_scale > 0:
            shock = rng.lognormal(mean=-0.5 * self.cfg.noise_scale**2, sigma=self.cfg.noise_scale)
            rate *= shock
        return int(rng.poisson(rate))

    def demand_pmf(self, price: float, t: int, max_units: int) -> np.ndarray:
        r"""Exact pmf of demand on ``0..max_units``, with the tail folded in.

        The final entry holds :math:`P(D \ge max\_units)`. Used by the DP
        reference, where demand beyond remaining stock is indistinguishable from
        exactly depleting it.

        Parameters
        ----------
        price
            Price charged this period.
        t
            Period index, entering through the seasonal factor.
        max_units
            Largest distinguishable demand, typically remaining inventory.

        Returns
        -------
        numpy.ndarray
            Probabilities of length ``max_units + 1`` summing to 1.
        """
        if max_units < 0:
            raise ValueError(f"max_units must be non-negative, got {max_units}")
        rates = float(self.expected_demand(price, t)) * self._shock
        units = np.arange(max_units)
        # Rows are shock realisations, columns unit counts; the quadrature weights
        # collapse the mixture over shocks.
        per_shock = stats.poisson.pmf(units[None, :], rates[:, None])
        pmf = np.empty(max_units + 1)
        pmf[:max_units] = self._quad_weights @ per_shock
        # Taking the tail as a residual keeps the pmf normalised despite quadrature
        # and floating-point error.
        pmf[max_units] = max(0.0, 1.0 - pmf[:max_units].sum())
        return pmf
