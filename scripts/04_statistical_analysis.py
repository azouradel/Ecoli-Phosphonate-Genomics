
#!/usr/bin/env python3

"""
E. coli Phosphonate Genomics

Representative statistical procedures:
- Monte Carlo contingency-table analysis
- Cramer's V effect size
- Exact 2 x 3 tests
- Fisher's exact tests
- Benjamini-Hochberg correction
- Phylogroup-adjusted logistic regression
- Stratified CMH analysis
- ARG-associated replicon selection
"""

import warnings
from collections import Counter

import numpy as np
import pandas as pd

from scipy.stats import (
    random_table,
    fisher_exact,
    multivariate_hypergeom
)

from scipy.special import logsumexp
from scipy.stats.contingency import odds_ratio

from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import (
    StratifiedTable
)

import statsmodels.api as sm
import statsmodels.formula.api as smf


# 1. Monte Carlo test and effect size

def monte_carlo_test(observed, B=100000, seed=42):

    observed = np.asarray(observed, dtype=int)

    rows = observed.sum(axis=1)
    cols = observed.sum(axis=0)
    N = observed.sum()

    if np.any(rows == 0) or np.any(cols == 0):
        raise ValueError("Empty contingency-table margins")

    expected = np.outer(rows, cols) / N

    statistic = np.sum(
        (observed - expected)**2 / expected
    )

    r, c = observed.shape

    cramers_v = np.sqrt(
        statistic / (N * min(r - 1, c - 1))
    )

    rng = np.random.default_rng(seed)

    extreme = 0
    batch_size = 250

    for start in range(0, B, batch_size):

        size = min(batch_size, B - start)

        simulated = random_table.rvs(
            rows,
            cols,
            size=size,
            random_state=rng
        )

        simulated_statistics = np.sum(
            (simulated - expected)**2 / expected,
            axis=(1, 2)
        )

        extreme += np.count_nonzero(
            simulated_statistics >= statistic - 1e-10
        )

    return {
        "Chi_square": statistic,
        "Degrees_of_freedom": (r - 1) * (c - 1),
        "Cramers_V": cramers_v,
        "P_Monte_Carlo": (extreme + 1) / (B + 1)
    }


# 2. Exact 2 x 3 test

def exact_2x3(observed, totals):

    observed = np.asarray(observed, dtype=int)
    totals = np.asarray(totals, dtype=int)

    n = int(observed.sum())

    log_observed = multivariate_hypergeom.logpmf(
        observed, totals, n
    )

    possible = []

    for partial in range(min(n, totals[1]) + 1):

        absent_min = max(
            0, n - partial - totals[0]
        )

        absent_max = min(
            totals[2], n - partial
        )

        for absent in range(
            absent_min, absent_max + 1
        ):

            complete = n - partial - absent

            possible.append([
                complete, partial, absent
            ])

    log_probs = multivariate_hypergeom.logpmf(
        np.asarray(possible, dtype=int),
        totals,
        n
    )

    selected = log_probs <= log_observed + 1e-10

    return min(
        1.0,
        float(np.exp(logsumexp(log_probs[selected])))
    )


# 3. Fisher exact test and conditional odds ratio

def fisher_association(table):

    table = np.asarray(table, dtype=int)

    if (
        np.any(table.sum(axis=0) == 0)
        or np.any(table.sum(axis=1) == 0)
    ):

        return {
            "OR": np.nan,
            "P_raw": 1.0,
            "Status": "No variation"
        }

    fisher = fisher_exact(
        table,
        alternative="two-sided"
    )

    estimate = odds_ratio(
        table,
        kind="conditional"
    )

    ci = estimate.confidence_interval(
        confidence_level=0.95
    )

    return {
        "OR": estimate.statistic,
        "Sample_OR": fisher.statistic,
        "CI95_low": ci.low,
        "CI95_high": ci.high,
        "P_raw": fisher.pvalue
    }


# 4. Multiple-testing correction

def adjust_fdr(pvalues):

    pvalues = np.asarray(pvalues, dtype=float)

    valid = np.isfinite(pvalues)

    # Retain the complete testing family.
    adjusted = multipletests(
        np.where(valid, pvalues, 1.0),
        method="fdr_bh"
    )[1]

    adjusted[~valid] = np.nan

    return adjusted


# 5. Normalize sequence type assignments

def normalize_ST(values):

    normalized = (
        values.astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"^ST\s*", "", regex=True)
    )

    assigned = normalized.str.fullmatch(
        r"[1-9]\d*"
    )

    return normalized.where(assigned)


# 6. Phylogroup-adjusted logistic regression

def adjusted_logistic(data, outcome, exposure):

    formula = (
        f"{outcome} ~ {exposure} + C(Phylogroup)"
    )

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        model = smf.glm(
            formula,
            data=data,
            family=sm.families.Binomial()
        ).fit(
            maxiter=200,
            cov_type="HC0"
        )

    beta = model.params[exposure]
    ci = model.conf_int().loc[exposure]

    valid = (
        model.converged
        and np.isfinite(beta)
        and np.isfinite(ci).all()
        and np.isfinite(model.bse).all()
        and not caught
    )

    return {
        "OR": np.exp(beta) if valid else np.nan,
        "CI95_low": np.exp(ci.iloc[0]) if valid else np.nan,
        "CI95_high": np.exp(ci.iloc[1]) if valid else np.nan,
        "P_raw": model.pvalues[exposure] if valid else np.nan,
        "N_used": int(model.nobs),
        "Status": "OK" if valid else "Unstable estimate"
    }


# 7. Stratified CMH analysis

def stratified_association(
    data, outcome, exposure, strata
):

    tables = []
    n_used = 0

    for _, group in data.groupby(strata):

        table = pd.crosstab(
            group[outcome],
            group[exposure]
        ).reindex(
            index=[1, 0],
            columns=[1, 0],
            fill_value=0
        ).to_numpy()

        informative = (
            np.all(table.sum(axis=0) > 0)
            and np.all(table.sum(axis=1) > 0)
        )

        if informative:

            tables.append(table)
            n_used += len(group)

    if not tables:

        return {
            "Status": "No informative strata",
            "N_used": 0,
            "N_strata": 0
        }

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter("always")

        model = StratifiedTable(
            tables,
            shift_zeros=False
        )

        pooled_or = model.oddsratio_pooled
        low, high = model.oddsratio_pooled_confint()

        p = model.test_null_odds(
            correction=False
        ).pvalue

    stable = (
        np.isfinite([pooled_or, low, high, p]).all()
        and pooled_or > 0
    )

    status = "OK"

    if not stable:
        status = "Sparse or boundary estimate"

    elif len(tables) == 1:
        status = "Single informative stratum"

    elif caught:
        status = "Check model warnings"

    return {
        "OR": pooled_or,
        "CI95_low": low,
        "CI95_high": high,
        "P_raw": p,
        "N_used": n_used,
        "N_strata": len(tables),
        "Status": status
    }


# 8. ARG-associated replicon selection

def select_replicons(replicon_lists, minimum=20):

    counts = Counter()

    for value in replicon_lists:

        if pd.isna(value):
            continue

        replicons = {
            r.strip()
            for r in str(value).split(";")
            if r.strip()
        }

        counts.update(replicons)

    return sorted(
        replicon
        for replicon, count in counts.items()
        if count >= minimum
    )
