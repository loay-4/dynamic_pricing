"""Precomputed sales distributions for planning.

Demand depends on period and price but not on stock, so the pmf can be built once
per ``(period, price)`` and reused across every inventory level. Sales are demand
censored at remaining stock, and the expected value of that censored quantity
follows from the same pmf by a cumulative sum.

Both the dynamic-programming reference and the myopic baseline read these tables,
which keeps their transition model identical by construction rather than by
convention.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dynpricing.config import EnvConfig
from dynpricing.env.demand import DemandModel


@dataclass(frozen=True)
class SalesTables:
    """Sales distribution and its mean over ``(period, price, stock)``.

    Attributes
    ----------
    pmf
        Demand pmf with shape ``(horizon, n_prices, max_stock + 1)``; the last
        entry along the stock axis holds the folded upper tail.
    expected_sales
        ``E[min(demand, stock)]`` with the same shape, indexed by stock in the
        last axis.
    max_stock
        Largest inventory level covered.
    """

    pmf: np.ndarray
    expected_sales: np.ndarray
    max_stock: int

    @classmethod
    def build(cls, cfg: EnvConfig, max_stock: int) -> SalesTables:
        """Build the tables for ``cfg`` up to ``max_stock`` units."""
        if max_stock < 1:
            raise ValueError(f"max_stock must be at least 1, got {max_stock}")

        demand = DemandModel(cfg.demand)
        prices = cfg.price_grid.points()
        stock = np.arange(max_stock + 1)

        pmf = np.stack(
            [
                np.stack([demand.demand_pmf(p, t, max_stock) for p in prices])
                for t in range(cfg.horizon)
            ]
        )

        # E[min(D, s)] = sum_{k<s} k p(k) + s P(D >= s). Both terms come from
        # cumulative sums shifted by one, since the k == s case belongs to the tail.
        sold_below = np.concatenate(
            [np.zeros(pmf.shape[:2] + (1,)), np.cumsum(pmf * stock, axis=-1)[..., :-1]], axis=-1
        )
        prob_below = np.concatenate(
            [np.zeros(pmf.shape[:2] + (1,)), np.cumsum(pmf, axis=-1)[..., :-1]], axis=-1
        )
        expected_sales = sold_below + (1.0 - prob_below) * stock

        return cls(pmf=pmf, expected_sales=expected_sales, max_stock=max_stock)
