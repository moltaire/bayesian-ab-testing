# TODO: CUPED + Method Comparison Blog Post

Branch: `feature/cuped-comparison`

## Goal

A follow-up blog post comparing five A/B testing approaches on identical simulated data,
with a focus on how CUPED variance reduction interacts with both frequentist and Bayesian
sequential methods.

## What's been built

### Package additions (all on this branch)

- **`src/bayesian_ab/cuped.py`** — CUPED variance reduction
  - `cuped_theta(y, x)` — computes θ = Cov(Y,X)/Var(X)
  - `variance_reduction(y, x)` — returns ρ² (fraction of variance reduced)
  - `cuped_adjust(user_data, ...)` — adjusts user-level data and aggregates to daily
    counts compatible with `sequential_analysis`. Uses `inflate_n=True` by default
    (see known issues below).

- **`src/bayesian_ab/simulation.py`** — two new functions
  - `simulate_ab_test_with_covariate(...)` — user-level data with a pre-experiment
    covariate via a Beta-Binomial latent variable model. Correlation between covariate
    and outcome is controlled via a `concentration` parameter derived from a target ρ.
  - `check_achieved_correlation(...)` — diagnostic comparing theoretical vs. empirical ρ.

- **`src/bayesian_ab/frequentist.py`** — two additions
  - `ProportionTestResult` now includes `post_hoc_power`
  - `group_sequential_analysis(data, alpha, spending)` — group sequential test with
    O'Brien-Fleming or Pocock alpha-spending functions.

- **`src/bayesian_ab/bayesian/conjugate.py`**
  - `sequential_analysis` now returns a `SequentialAnalysisResult` dataclass
    (`.results` DataFrame + `.rope` float) instead of a bare DataFrame.
  - Plotting updated to accept either the new type or a plain DataFrame.

### Notebook

`notebooks/comparison.ipynb` — compares all five approaches on one simulated dataset:
1. Fixed-horizon frequentist
2. Group sequential (O'Brien-Fleming)
3. Bayesian sequential
4. CUPED + Group sequential
5. CUPED + Bayesian

Has cached outputs. CUPED + group sequential detects one day earlier (day 6 vs 7) for
that seed. The Bayesian comparison is less convincing (see issues below).

All 50 tests pass (`pytest tests/`).

---

## Known issues / open questions

### 1. The `inflate_n` approximation is conceptually shaky

`cuped_adjust` encodes variance reduction as an inflated effective n before feeding into
the Beta-Binomial model:

```
n_eff = n / (1 - ρ²)
```

This is a pragmatic hack: it makes the binomial SE match the CUPED-adjusted SE, but it
is not a principled Bayesian treatment. The Beta-Binomial posterior then tightens as if
there were more observations, rather than reflecting a proper likelihood for the adjusted
outcome. This is probably **the main reason** the Bayesian + CUPED comparison looks
unconvincing: the benefit is numerically present but small and not well-motivated.

**Possible fix**: derive a proper Bayesian model that incorporates the pre-experiment
covariate directly (e.g., a regression adjustment inside the likelihood, or a hierarchical
model with individual-level latent rates).

### 2. Potential bug: `cuped_adjust` computes θ on pooled data

`cuped_theta` and `variance_reduction` are called on the full `user_data` (both variants
combined). θ should ideally be estimated on control only (or separately per variant) to
avoid the treatment effect biasing the covariance estimate. In practice the bias is small
when the effect is small, but it's not correct.

**Fix**: estimate θ from the control group (`variant == 'A'`) only, then apply the same
θ to both groups.

### 3. Comparison notebook needs a clearer "so what"

The summary table compares methods but doesn't highlight the key story:
- Does CUPED allow earlier stopping? (Yes, by 1 day in the example — but is that robust?)
- How does CUPED interact with the Bayesian metrics over time (not just the final day)?
- A simulation study across many seeds would make the comparison more credible than a
  single lucky/unlucky run.

### 4. The `correlation` parameter in `simulate_ab_test_with_covariate` is approximate

The docstring warns that the actual achieved ρ depends on `p_a` and `pre_days`. This is
fine for illustration but worth being explicit about in the post. `check_achieved_correlation`
exists for this purpose — use it prominently.

---

## Next steps (suggested order)

- [ ] Fix the θ estimation bug: compute θ on control group only in `cuped_adjust`
- [ ] Evaluate whether `inflate_n` is good enough or whether a proper model is needed
      (try both and compare the posterior widths vs. a ground-truth simulation)
- [ ] Add a multi-seed simulation study to the notebook: run N experiments, compare
      detection rates and days-to-decision across all five methods
- [ ] Clean up the notebook narrative (intro, section headers, "so what" framing)
- [ ] Decide on blog post angle: "CUPED for Bayesians" vs. "method comparison" vs. both
- [ ] Update `README.md` and `index.ipynb` to mention the comparison post (once it exists)
