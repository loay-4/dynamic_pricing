import numpy as np
import pytest

from dynpricing.config import DemandConfig
from dynpricing.env.demand import DemandModel

BASE = DemandConfig(base_demand=40.0, elasticity=2.2, ref_price=18.0)


def test_expected_demand_matches_reference_price():
    model = DemandModel(BASE)
    assert model.expected_demand(BASE.ref_price, 0) == pytest.approx(BASE.base_demand)


def test_demand_falls_with_price():
    model = DemandModel(BASE)
    prices = np.linspace(10, 30, 25)
    demand = model.expected_demand(prices, 0)
    assert np.all(np.diff(demand) < 0)


def test_elasticity_is_the_log_log_slope():
    """A constant-elasticity model must show -elasticity as d log q / d log p."""
    model = DemandModel(BASE)
    prices = np.array([15.0, 22.0])
    q = model.expected_demand(prices, 0)
    slope = np.diff(np.log(q)) / np.diff(np.log(prices))
    assert slope[0] == pytest.approx(-BASE.elasticity)


def test_seasonal_factor_averages_to_one_over_a_cycle():
    cfg = DemandConfig(**{**vars(BASE), "season_amplitude": 0.4, "season_period": 26})
    model = DemandModel(cfg)
    factors = model.seasonal_factor(np.arange(cfg.season_period))
    assert factors.mean() == pytest.approx(1.0, abs=1e-12)
    assert np.all(factors > 0)


def test_seasonal_phase_shifts_the_peak():
    cfg = DemandConfig(**{**vars(BASE), "season_amplitude": 0.4, "season_period": 26,
                          "season_phase": -6.5})
    model = DemandModel(cfg)
    factors = model.seasonal_factor(np.arange(cfg.season_period))
    assert int(np.argmax(factors)) == 13
    assert factors[0] == pytest.approx(1.0 - cfg.season_amplitude)


def test_zero_noise_leaves_pure_poisson_sampling():
    model = DemandModel(BASE)
    rng = np.random.default_rng(0)
    draws = np.array([model.sample(18.0, 0, rng) for _ in range(20_000)])
    # Poisson has variance equal to its mean; the log-normal shock would inflate it.
    assert draws.mean() == pytest.approx(BASE.base_demand, rel=0.02)
    assert draws.var() == pytest.approx(BASE.base_demand, rel=0.06)


def test_shock_is_mean_preserving_but_overdispersed():
    """The -sigma^2/2 correction must keep realised demand unbiased."""
    cfg = DemandConfig(**{**vars(BASE), "noise_scale": 0.3})
    model = DemandModel(cfg)
    rng = np.random.default_rng(1)
    draws = np.array([model.sample(18.0, 0, rng) for _ in range(50_000)])
    assert draws.mean() == pytest.approx(cfg.base_demand, rel=0.02)
    assert draws.var() > 1.5 * cfg.base_demand


@pytest.mark.parametrize("noise_scale", [0.0, 0.25, 0.5])
def test_pmf_is_normalised(noise_scale):
    cfg = DemandConfig(**{**vars(BASE), "noise_scale": noise_scale})
    model = DemandModel(cfg)
    pmf = model.demand_pmf(14.0, 3, max_units=400)
    assert pmf.sum() == pytest.approx(1.0)
    assert np.all(pmf >= 0)


@pytest.mark.parametrize("noise_scale", [0.0, 0.3])
def test_pmf_agrees_with_the_sampler(noise_scale):
    """The DP transition model and the simulator must describe the same process."""
    cfg = DemandConfig(**{**vars(BASE), "noise_scale": noise_scale})
    model = DemandModel(cfg)
    rng = np.random.default_rng(2)
    draws = np.array([model.sample(14.0, 5, rng) for _ in range(200_000)])

    max_units = 200
    pmf = model.demand_pmf(14.0, 5, max_units=max_units)
    empirical = np.bincount(np.minimum(draws, max_units), minlength=max_units + 1) / draws.size

    assert np.abs(pmf - empirical).max() < 5e-3
    assert (pmf * np.arange(max_units + 1)).sum() == pytest.approx(draws.mean(), rel=0.02)


def test_pmf_tail_folds_into_the_last_entry():
    model = DemandModel(BASE)
    pmf = model.demand_pmf(18.0, 0, max_units=5)
    assert pmf[-1] > 0.99  # mean demand is 40, so nearly all mass exceeds 5 units


def test_closed_form_optimum_maximises_expected_margin():
    """Constant elasticity gives p* = c * e / (e - 1); the numeric optimum must agree."""
    model = DemandModel(BASE)
    cost = 8.0
    prices = np.linspace(9.0, 40.0, 20_001)
    margin = (prices - cost) * model.expected_demand(prices, 0)
    closed_form = cost * BASE.elasticity / (BASE.elasticity - 1)
    assert prices[int(np.argmax(margin))] == pytest.approx(closed_form, abs=1e-2)


def test_nonpositive_price_is_rejected():
    model = DemandModel(BASE)
    with pytest.raises(ValueError, match="positive"):
        model.expected_demand(0.0, 0)
