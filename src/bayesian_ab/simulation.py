"""Minimal A/B test data simulation."""

import numpy as np
import pandas as pd


def simulate_ab_test(
    n_days: int = 14,
    daily_n: int = 100,
    p_a: float = 0.10,
    p_b: float = 0.12,
    seed: int = None,
) -> pd.DataFrame:
    """
    Simulate A/B test data.
    
    Parameters
    ----------
    n_days : int
        Number of days
    daily_n : int
        Sample size per variant per day
    p_a : float
        True conversion rate for variant A
    p_b : float
        True conversion rate for variant B
    seed : int
        Random seed
        
    Returns
    -------
    pd.DataFrame
        Columns: day, variant, conversions, n
    """
    if seed is not None:
        np.random.seed(seed)
    
    data = []
    for day in range(1, n_days + 1):
        for variant, p in [('A', p_a), ('B', p_b)]:
            conversions = np.random.binomial(daily_n, p)
            data.append({
                'day': day,
                'variant': variant,
                'conversions': conversions,
                'n': daily_n,
            })
    
    return pd.DataFrame(data)


def _theoretical_correlation(p: float, concentration: float, pre_days: int) -> float:
    """Compute theoretical Corr(X, Y) in control group.

    Given the latent variable model:
        q ~ Beta(p*c, (1-p)*c)
        X = Binomial(pre_days, q) / pre_days
        Y ~ Bernoulli(q)

    The correlation is:
        Corr(X, Y) = Var(q) / sqrt(Var(X) * Var(Y))

    where:
        Var(q) = p(1-p) / (c+1)
        Var(X) = p(1-p)/n + Var(q)*(1 - 1/n)
        Var(Y) = p(1-p)
    """
    var_q = p * (1 - p) / (concentration + 1)
    var_x = p * (1 - p) / pre_days + var_q * (1 - 1 / pre_days)
    var_y = p * (1 - p)
    cov_xy = var_q
    return cov_xy / np.sqrt(var_x * var_y)


def simulate_ab_test_with_covariate(
    n_days: int = 14,
    daily_n: int = 100,
    p_a: float = 0.10,
    p_b: float = 0.12,
    pre_days: int = 7,
    correlation: float = 0.5,
    seed: int = None,
) -> pd.DataFrame:
    """Simulate A/B test data with a pre-experiment covariate for CUPED.

    Models the realistic CUPED workflow:

    1. **Pre-experiment**: All users are drawn from a single population with
       latent propensity ``q_i ~ Beta(p_a * c, (1 - p_a) * c)``. Each user's
       pre-experiment covariate is ``X_i = Binomial(pre_days, q_i) / pre_days``.

    2. **Randomization**: Users are randomly assigned to variant A or B.

    3. **Experiment**: Control (A) users convert with probability ``q_i``.
       Treatment (B) users convert with probability ``q_i + (p_b - p_a)``,
       clipped to [0, 1].

    This ensures ``E[X|A] = E[X|B]`` (covariate is independent of assignment).

    Parameters
    ----------
    n_days : int
        Number of experiment days.
    daily_n : int
        Users per variant per day (total users per day = 2 * daily_n).
    p_a, p_b : float
        True conversion rates for variants A (control) and B (treatment).
    pre_days : int
        Number of pre-experiment trials used to form the covariate.
        More trials → less noise in X → higher correlation with Y.
    correlation : float
        Approximate target correlation between pre-experiment covariate (X)
        and post-experiment outcome (Y) in the control group. Controls
        the concentration of the latent Beta distribution via
        ``concentration = 1/correlation - 1``. The actual achieved
        correlation depends on ``p_a`` and ``pre_days``.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        User-level data with columns:
        user_id, day, variant, converted, pre_converted

    Notes
    -----
    The ``correlation`` parameter is an approximate target. The actual
    theoretical correlation in the control group is:

        ρ = Var(q) / sqrt(Var(X) * Var(Y))

    where Var(q) = p(1-p)/(c+1), and depends on ``p_a`` and ``pre_days``.
    Use ``check_achieved_correlation()`` to see the theoretical and
    empirical correlations for a given simulation.
    """
    rng = np.random.default_rng(seed)
    concentration = max(1.0 / max(correlation, 1e-6) - 1.0, 0.1)

    # Beta parameters for latent propensity (based on control rate)
    alpha = p_a * concentration
    beta = (1 - p_a) * concentration
    treatment_effect = p_b - p_a

    rows = []
    uid = 0

    for day in range(1, n_days + 1):
        # 1. PRE-EXPERIMENT: Generate all users for this day from pooled population
        n_total = 2 * daily_n
        q = rng.beta(alpha, beta, size=n_total)
        pre = rng.binomial(pre_days, q) / pre_days

        # 2. RANDOMIZATION: Randomly assign half to A, half to B
        indices = rng.permutation(n_total)
        idx_a, idx_b = indices[:daily_n], indices[daily_n:]

        # 3. EXPERIMENT: Generate outcomes
        # Control group (A): convert with probability q
        post_a = rng.binomial(1, q[idx_a])
        # Treatment group (B): convert with probability q + treatment_effect
        post_b = rng.binomial(1, np.clip(q[idx_b] + treatment_effect, 0, 1))

        # Build rows for this day
        for i, idx in enumerate(idx_a):
            rows.append({
                "user_id": uid,
                "day": day,
                "variant": "A",
                "converted": int(post_a[i]),
                "pre_converted": float(pre[idx]),
            })
            uid += 1

        for i, idx in enumerate(idx_b):
            rows.append({
                "user_id": uid,
                "day": day,
                "variant": "B",
                "converted": int(post_b[i]),
                "pre_converted": float(pre[idx]),
            })
            uid += 1

    return pd.DataFrame(rows)


def check_achieved_correlation(
    df: pd.DataFrame,
    p_a: float = 0.10,
    correlation: float = 0.5,
    pre_days: int = 7,
) -> dict:
    """Check the theoretical and empirical correlation for simulated data.

    Parameters
    ----------
    df : pd.DataFrame
        Output from ``simulate_ab_test_with_covariate``.
    p_a : float
        Control conversion rate used in simulation.
    correlation : float
        The ``correlation`` parameter used in simulation.
    pre_days : int
        The ``pre_days`` parameter used in simulation.

    Returns
    -------
    dict
        Contains:
        - correlation_param: the input correlation parameter
        - concentration: the derived Beta concentration
        - theoretical_corr: expected correlation from the model
        - empirical_corr_control: measured correlation in control group
        - empirical_corr_treatment: measured correlation in treatment group
        - empirical_corr_pooled: measured correlation across all users
    """
    concentration = max(1.0 / max(correlation, 1e-6) - 1.0, 0.1)
    theoretical = _theoretical_correlation(p_a, concentration, pre_days)

    control = df[df["variant"] == "A"]
    treatment = df[df["variant"] == "B"]

    corr_control = np.corrcoef(
        control["pre_converted"], control["converted"]
    )[0, 1]
    corr_treatment = np.corrcoef(
        treatment["pre_converted"], treatment["converted"]
    )[0, 1]
    corr_pooled = np.corrcoef(
        df["pre_converted"], df["converted"]
    )[0, 1]

    return {
        "correlation_param": correlation,
        "concentration": concentration,
        "theoretical_corr": theoretical,
        "empirical_corr_control": corr_control,
        "empirical_corr_treatment": corr_treatment,
        "empirical_corr_pooled": corr_pooled,
    }
