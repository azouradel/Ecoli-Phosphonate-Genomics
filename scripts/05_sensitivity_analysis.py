
#!/usr/bin/env python3

"""
E. coli Phosphonate Genomics

Representative sensitivity analysis procedures.

Includes:
- Lineage-specific sensitivity analyses
- Assembly quality sensitivity analyses
- Kruskal-Wallis and Mann-Whitney U tests
- Effect size estimation
- Sensitivity analysis excluding mdf(A)
- ST-stratified conditional Poisson regression
- Benjamini-Hochberg correction
"""

import numpy as np
import pandas as pd

from scipy.stats import (
    kruskal,
    mannwhitneyu,
    norm
)

from scipy.optimize import brentq
from scipy.special import expit

from statsmodels.stats.multitest import multipletests


PROFILES = ["complete", "partial", "absent"]

OUTCOMES = [
    "ARG_hit_count",
    "unique_ARG_count",
    "chromosomal_ARG_hit_count",
    "plasmid_ARG_hit_count",
    "ARG_associated_replicon_count"
]


# 1. Prepare sequence type assignments

def prepare_dataset(data):

    data = data.copy()

    data["ST_normalized"] = (
        data["ST"].astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"^ST\s*", "", regex=True)
    )

    data["ST_assigned"] = (
        data["ST_normalized"]
        .str.fullmatch(r"[1-9]\d*")
    )

    return data


# 2. Define sensitivity populations

def sensitivity_populations(data):

    data = prepare_dataset(data)

    st48 = data["ST_normalized"] == "48"
    st10 = data["ST_normalized"] == "10"

    assigned = data["ST_assigned"]

    return {

        "Full_dataset": data,

        "Exclude_ST48":
            data.loc[~st48],

        "Exclude_ST10":
            data.loc[~st10],

        "Exclude_ST48_ST10":
            data.loc[~(st48 | st10)],

        "Assigned_ST_only":
            data.loc[assigned],

        "Assigned_ST_exclude_ST48_ST10":
            data.loc[assigned & ~(st48 | st10)],

        "Exclude_recovered_assemblies":
            data.loc[
                data["Assembly_source"] == "Original"
            ],

        "Historical_QC_PASS":
            data.loc[
                data["Historical_Combined_QC"] == "PASS"
            ]
    }


# 3. Descriptive statistics

def descriptive_statistics(values):

    x = np.asarray(values, dtype=float)

    if len(x) == 0:
        raise ValueError("Empty comparison group")

    return {
        "N": len(x),
        "Mean": np.mean(x),
        "SD": np.std(x, ddof=1),
        "Median": np.median(x),
        "Q1": np.quantile(x, 0.25),
        "Q3": np.quantile(x, 0.75),
        "Positive_N": int((x > 0).sum())
    }


# 4. Global Kruskal-Wallis test

def global_comparison(groups):

    arrays = [
        np.asarray(groups[g], dtype=float)
        for g in PROFILES
    ]

    if any(len(x) == 0 for x in arrays):
        raise ValueError("Empty comparison group")

    pooled = np.concatenate(arrays)

    if np.all(pooled == pooled[0]):

        H, p = 0.0, 1.0

    else:

        H, p = kruskal(*arrays)

    n = len(pooled)
    k = len(arrays)

    eta_squared_H = (
        max(0.0, (H - k + 1) / (n - k))
        if n > k else np.nan
    )

    return {
        "Kruskal_Wallis_H": H,
        "P_raw": p,
        "Eta_squared_H": eta_squared_H
    }


# 5. Pairwise comparisons

def pairwise_comparison(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) == 0 or len(y) == 0:
        raise ValueError("Empty comparison group")

    U, p = mannwhitneyu(
        x,
        y,
        alternative="two-sided",
        method="asymptotic"
    )

    rank_biserial = (
        2 * U / (len(x) * len(y)) - 1
    )

    return {
        "N_1": len(x),
        "N_2": len(y),
        "Mean_1": np.mean(x),
        "Mean_2": np.mean(y),
        "Mean_difference": np.mean(x) - np.mean(y),
        "Median_1": np.median(x),
        "Median_2": np.median(y),
        "Mann_Whitney_U": U,
        "P_raw": p,
        "Rank_biserial": rank_biserial
    }


# 6. Sensitivity analysis excluding mdf(A)

def mdfa_sensitivity(data):

    global_results = []
    pairwise_results = []

    comparisons = [
        ("complete", "partial"),
        ("complete", "absent"),
        ("partial", "absent")
    ]

    for analysis, suffix in [
        ("Original", ""),
        ("Without_mdfA", "_without_mdfA")
    ]:

        for outcome in OUTCOMES:

            column = outcome + suffix

            groups = {
                profile: data.loc[
                    data["phn_operon_status"] == profile,
                    column
                ].to_numpy(dtype=float)
                for profile in PROFILES
            }

            if any(
                not np.isfinite(x).all()
                for x in groups.values()
            ):
                raise ValueError("Invalid outcome values")

            global_results.append({
                "Analysis": analysis,
                "Outcome": outcome,
                **global_comparison(groups)
            })

            for g1, g2 in comparisons:

                pairwise_results.append({
                    "Analysis": analysis,
                    "Outcome": outcome,
                    "Group_1": g1,
                    "Group_2": g2,
                    **pairwise_comparison(
                        groups[g1], groups[g2]
                    )
                })

    global_results = pd.DataFrame(global_results)
    pairwise_results = pd.DataFrame(pairwise_results)

    for table in [global_results, pairwise_results]:

        table["P_FDR"] = (
            table.groupby("Analysis")["P_raw"]
            .transform(
                lambda p: multipletests(
                    p,
                    method="fdr_bh"
                )[1]
            )
        )

    return global_results, pairwise_results


# 7. Validated ST-conditional Poisson regression

def conditional_poisson(data, outcome, term):

    if term not in ["partial", "absent"]:
        raise ValueError("Invalid comparison")

    data = prepare_dataset(data)

    subset = data.loc[
        data["ST_assigned"]
        & data["phn_operon_status"].isin(
            ["complete", term]
        )
    ]

    groups = []

    for _, group in subset.groupby("ST_normalized"):

        x = (
            group["phn_operon_status"] == term
        ).to_numpy()

        y = group[outcome].to_numpy(dtype=float)

        if (
            not np.isfinite(y).all()
            or np.any(y < 0)
            or np.any(y % 1 != 0)
        ):
            raise ValueError("Invalid count outcome")

        n1 = int(x.sum())
        n0 = len(x) - n1

        if n0 == 0 or n1 == 0:
            continue

        total = y.sum()

        if total == 0:
            continue

        groups.append([
            n0, n1, total, y[x].sum()
        ])

    g = len(groups)

    result = {
        "Outcome": outcome,
        "Comparison": term + "_vs_complete",
        "N_ST": g,
        "N_used": 0
    }

    if g < 2:

        result["Status"] = (
            "Insufficient informative STs"
        )

        return result

    n0, n1, total, y1 = np.asarray(groups).T

    result["N_used"] = int((n0 + n1).sum())

    if y1.sum() == 0 or y1.sum() == total.sum():

        result["Status"] = "Boundary estimate"

        return result

    log_ratio = np.log(n1 / n0)

    def score(beta):

        p = expit(beta + log_ratio)

        return np.sum(y1 - total * p)

    try:

        beta = brentq(
            score,
            -40,
            40,
            xtol=1e-12
        )

    except ValueError:

        result["Status"] = "Non-estimable model"

        return result

    p = expit(beta + log_ratio)

    scores = y1 - total * p

    information = np.sum(
        total * p * (1 - p)
    )

    if information <= 0:

        result["Status"] = "Invalid information"

        return result

    variance = (
        np.sum(scores**2)
        / information**2
        * g / (g - 1)
    )

    se = np.sqrt(variance)

    if not np.isfinite(se) or se <= 0:

        result["Status"] = "Invalid robust SE"

        return result

    result.update({

        "Mean_count_ratio": np.exp(beta),

        "CI95_low": np.exp(beta - 1.96 * se),

        "CI95_high": np.exp(beta + 1.96 * se),

        "P_raw": 2 * norm.sf(abs(beta / se)),

        "Status": (
            "OK" if g >= 30
            else "CHECK: few informative ST clusters"
        )
    })

    return result


# 8. FDR correction for adjusted models

def adjust_model_family(results):

    results = results.copy()

    valid = (
        results["P_raw"].notna()
        & np.isfinite(results["P_raw"])
        & results["Status"].eq("OK")
    )

    pvalues = results["P_raw"].where(
        valid, 1.0
    ).fillna(1.0)

    adjusted = multipletests(
        pvalues,
        method="fdr_bh"
    )[1]

    results["P_FDR"] = np.nan

    results.loc[
        valid, "P_FDR"
    ] = adjusted[valid.to_numpy()]

    return results
