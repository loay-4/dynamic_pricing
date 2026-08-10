import numpy as np
import pytest

from dynpricing.evaluation.stats import compare, summarise


def test_summary_brackets_the_mean():
    summary = summarise([10.0, 12.0, 14.0, 11.0, 13.0])
    assert summary.mean == pytest.approx(12.0)
    assert summary.low < summary.mean < summary.high
    assert summary.n == 5


def test_identical_values_give_a_zero_width_interval():
    summary = summarise([7.0] * 4)
    assert (summary.low, summary.high, summary.sd) == (7.0, 7.0, 0.0)


def test_single_value_is_reported_without_an_interval():
    summary = summarise([3.5])
    assert summary.mean == summary.low == summary.high == 3.5
    assert summary.n == 1


def test_interval_narrows_as_runs_accumulate():
    rng = np.random.default_rng(0)
    draws = rng.normal(100, 5, size=200)
    wide = summarise(draws[:5])
    narrow = summarise(draws)
    assert (narrow.high - narrow.low) < (wide.high - wide.low)


def test_clearly_separated_groups_are_significant():
    result = compare("a", "b", [100.0, 101.0, 99.0, 100.5], [80.0, 81.0, 79.5, 80.2])
    assert result.difference == pytest.approx(20.05, abs=0.5)
    assert result.significant
    assert result.cohens_d > 2


def test_overlapping_groups_are_not_significant():
    result = compare("a", "b", [100.0, 90.0, 110.0, 95.0], [98.0, 92.0, 108.0, 97.0])
    assert not result.significant


def test_comparison_is_antisymmetric():
    a, b = [5.0, 6.0, 7.0], [1.0, 2.0, 3.0]
    forward, backward = compare("a", "b", a, b), compare("b", "a", b, a)
    assert forward.difference == pytest.approx(-backward.difference)
    assert forward.p_value == pytest.approx(backward.p_value)
