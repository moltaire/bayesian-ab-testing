"""Tests for CUPED variance reduction."""

import numpy as np
import pytest

from src.bayesian_ab import bayesian, cuped, simulation


class TestCupedTheta:
    """Tests for theta computation."""

    def test_positive_for_positive_correlation(self):
        rng = np.random.default_rng(42)
        x = rng.random(1000)
        y = x + rng.normal(0, 0.1, 1000)
        assert cuped.cuped_theta(y, x) > 0

    def test_near_zero_for_independent(self):
        rng = np.random.default_rng(42)
        x = rng.random(1000)
        y = rng.random(1000)
        assert abs(cuped.cuped_theta(y, x)) < 0.2

    def test_zero_variance_covariate(self):
        """Constant covariate returns theta=0."""
        y = np.array([1.0, 2.0, 3.0])
        x = np.array([5.0, 5.0, 5.0])
        assert cuped.cuped_theta(y, x) == 0.0


class TestVarianceReduction:
    """Tests for variance_reduction diagnostic."""

    def test_bounded_between_zero_and_one(self):
        rng = np.random.default_rng(42)
        x = rng.random(1000)
        y = 0.5 * x + rng.normal(0, 0.5, 1000)
        vr = cuped.variance_reduction(y, x)
        assert 0 < vr < 1

    def test_high_correlation_high_reduction(self):
        rng = np.random.default_rng(42)
        x = rng.random(1000)
        y = x + rng.normal(0, 0.01, 1000)  # nearly perfect correlation
        assert cuped.variance_reduction(y, x) > 0.9


class TestSimulateWithCovariate:
    """Tests for simulate_ab_test_with_covariate."""

    def test_shape(self):
        data = simulation.simulate_ab_test_with_covariate(
            n_days=3, daily_n=50, seed=42
        )
        assert len(data) == 3 * 50 * 2

    def test_columns(self):
        data = simulation.simulate_ab_test_with_covariate(n_days=2, seed=42)
        assert set(data.columns) == {
            "user_id", "day", "variant", "converted", "pre_converted",
        }

    def test_reproducible(self):
        d1 = simulation.simulate_ab_test_with_covariate(n_days=3, seed=123)
        d2 = simulation.simulate_ab_test_with_covariate(n_days=3, seed=123)
        assert d1["converted"].tolist() == d2["converted"].tolist()

    def test_covariate_correlated(self):
        data = simulation.simulate_ab_test_with_covariate(
            n_days=10, daily_n=500, correlation=0.5, seed=42
        )
        corr = data["converted"].corr(data["pre_converted"])
        assert corr > 0.05


class TestCupedAdjust:
    """Tests for cuped_adjust."""

    def test_output_format(self):
        user_data = simulation.simulate_ab_test_with_covariate(
            n_days=3, daily_n=100, seed=42
        )
        adjusted = cuped.cuped_adjust(user_data)
        assert set(adjusted.columns) >= {"day", "variant", "conversions", "n"}

    def test_preserves_shape(self):
        user_data = simulation.simulate_ab_test_with_covariate(
            n_days=5, daily_n=100, seed=42
        )
        adjusted = cuped.cuped_adjust(user_data)
        assert len(adjusted) == 10  # 5 days x 2 variants

    def test_valid_counts(self):
        user_data = simulation.simulate_ab_test_with_covariate(
            n_days=5, daily_n=200, seed=42
        )
        adjusted = cuped.cuped_adjust(user_data)
        assert (adjusted["conversions"] >= 0).all()
        assert (adjusted["conversions"] <= adjusted["n"]).all()

    def test_compatible_with_sequential_analysis(self):
        user_data = simulation.simulate_ab_test_with_covariate(
            n_days=5, daily_n=100, seed=42
        )
        adjusted = cuped.cuped_adjust(user_data)
        result = bayesian.sequential_analysis(adjusted, seed=42)
        assert len(result.results) == 5
        assert "prob_b_better" in result.results.columns
