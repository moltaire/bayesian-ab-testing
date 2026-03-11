"""CUPED variance reduction for A/B testing.

Controlled-experiment Using Pre-Experiment Data (Deng et al., 2013).
Adjusts post-experiment metrics using a pre-experiment covariate to
reduce variance without introducing bias.

    Y_cuped = Y - θ(X - E[X])
    θ = Cov(Y, X) / Var(X)
"""

import numpy as np
import pandas as pd


def cuped_theta(y, x):
    """Compute the CUPED adjustment coefficient θ = Cov(Y,X) / Var(X)."""
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    var_x = np.var(x, ddof=1)
    if var_x == 0:
        return 0.0
    return float(np.cov(y, x, ddof=1)[0, 1] / var_x)


def variance_reduction(y, x):
    """Estimate the fraction of variance reduced by CUPED.

    Returns 1 - Var(Y_cuped) / Var(Y), which equals ρ² (the squared
    Pearson correlation between Y and X).
    """
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    corr = np.corrcoef(y, x)[0, 1]
    return float(corr**2)


def cuped_adjust(user_data, value_col="converted", covariate_col="pre_converted",
                 group_cols=None, inflate_n=True):
    """Apply CUPED variance reduction and return adjusted aggregates.

    Computes Y_cuped = Y - θ(X - E[X]) for each user, then aggregates
    to daily counts compatible with ``sequential_analysis``.

    Parameters
    ----------
    user_data : pd.DataFrame
        User-level data with at least ``day``, ``variant``, a value column
        (binary outcome), and a covariate column.
    value_col : str
        Column name for the experiment-period outcome.
    covariate_col : str
        Column name for the pre-experiment covariate.
    group_cols : list[str] or None
        Columns to group by for aggregation. Default: ``["day", "variant"]``.
    inflate_n : bool
        If True (default), inflate the sample size to reflect the variance
        reduction from CUPED. This ensures downstream methods that use
        binomial variance (SE = sqrt(p(1-p)/n)) correctly account for the
        reduced variance. The effective n is: n_eff = n / (1 - ρ²), where
        ρ² is the squared correlation between Y and X.

    Returns
    -------
    pd.DataFrame
        Columns: day, variant, conversions, n — same format as
        ``simulate_ab_test`` output. If inflate_n=True, n reflects the
        effective sample size after variance reduction.
    """
    if group_cols is None:
        group_cols = ["day", "variant"]

    y = user_data[value_col].values
    x = user_data[covariate_col].values

    theta = cuped_theta(y, x)
    x_mean = np.mean(x)
    y_adjusted = y - theta * (x - x_mean)

    # Compute variance reduction factor
    vr = variance_reduction(y, x)
    n_multiplier = 1.0 / (1.0 - vr) if (inflate_n and vr < 1.0) else 1.0

    df = user_data.copy()
    df["_y_adj"] = y_adjusted

    agg = (
        df.groupby(group_cols, sort=True)["_y_adj"]
        .agg(["mean", "count"])
        .reset_index()
    )
    agg.columns = list(group_cols) + ["_rate", "n"]

    # Inflate n to reflect effective sample size
    agg["n"] = (agg["n"] * n_multiplier).astype(int)
    agg["conversions"] = np.clip(np.round(agg["_rate"] * agg["n"]).astype(int),
                                 0, agg["n"])
    return agg[list(group_cols) + ["conversions", "n"]]
