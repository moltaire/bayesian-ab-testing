"""Tests for group sequential testing."""

import numpy as np
import pytest

from src.bayesian_ab import frequentist, simulation


class TestSpendingFunctions:
    """Tests for alpha-spending functions."""

    def test_obrien_fleming_conservative_early(self):
        """OBF spends very little alpha early."""
        a = frequentist._obrien_fleming_alpha(0.2, 0.05)
        assert a < 0.005

    def test_obrien_fleming_full_at_end(self):
        a = frequentist._obrien_fleming_alpha(1.0, 0.05)
        assert abs(a - 0.05) < 1e-6

    def test_pocock_full_at_end(self):
        a = frequentist._pocock_alpha(1.0, 0.05)
        assert abs(a - 0.05) < 1e-6

    def test_pocock_more_liberal_early(self):
        """Pocock spends more alpha early than OBF."""
        obf = frequentist._obrien_fleming_alpha(0.3, 0.05)
        poc = frequentist._pocock_alpha(0.3, 0.05)
        assert poc > obf


class TestGroupSequentialAnalysis:
    """Tests for group_sequential_analysis."""

    def test_returns_result_object(self):
        data = simulation.simulate_ab_test(n_days=7, seed=42)
        result = frequentist.group_sequential_analysis(data)
        assert isinstance(result, frequentist.GroupSequentialResult)
        assert result.alpha == 0.05
        assert result.spending == "obrien_fleming"
        assert len(result.results) == 7

    def test_output_columns(self):
        data = simulation.simulate_ab_test(n_days=5, seed=42)
        result = frequentist.group_sequential_analysis(data)
        expected = {
            "day", "z_statistic", "p_value", "cumulative_alpha",
            "boundary_alpha", "rejected", "rate_a", "rate_b", "n_a", "n_b",
        }
        assert set(result.results.columns) == expected

    def test_no_effect_no_rejection(self):
        """Under null (p_a == p_b), should rarely reject."""
        data = simulation.simulate_ab_test(
            n_days=10, daily_n=200, p_a=0.10, p_b=0.10, seed=42
        )
        result = frequentist.group_sequential_analysis(data)
        assert not result.stopped
        assert result.stopped_at is None

    def test_large_effect_detects(self):
        """With a large effect and many samples, should reject."""
        data = simulation.simulate_ab_test(
            n_days=14, daily_n=5000, p_a=0.10, p_b=0.15, seed=42
        )
        result = frequentist.group_sequential_analysis(data)
        assert result.stopped
        assert result.stopped_at is not None

    def test_pocock_spending(self):
        data = simulation.simulate_ab_test(n_days=5, seed=42)
        result = frequentist.group_sequential_analysis(data, spending="pocock")
        assert result.spending == "pocock"
        assert len(result.results) == 5

    def test_cumulative_alpha_monotonic(self):
        data = simulation.simulate_ab_test(n_days=10, seed=42)
        result = frequentist.group_sequential_analysis(data)
        alphas = result.results["cumulative_alpha"].tolist()
        assert alphas == sorted(alphas)

    def test_works_with_cuped_adjusted_data(self):
        """CUPED-adjusted data should also work."""
        from src.bayesian_ab import cuped

        user_data = simulation.simulate_ab_test_with_covariate(
            n_days=5, daily_n=200, seed=42
        )
        adjusted = cuped.cuped_adjust(user_data)
        result = frequentist.group_sequential_analysis(adjusted)
        assert len(result.results) == 5
