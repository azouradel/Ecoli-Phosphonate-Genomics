
#!/usr/bin/env python3

"""
E. coli Phosphonate Genomics

Representative visualization procedures for Figures 1-7
of the revised manuscript.

Requirements:
    numpy, pandas, matplotlib

Figures are generated from validated genome-level
datasets and statistical results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


GENES = [
    "aroA", "phnG", "phnH", "phnI",
    "phnJ", "phnK", "phnL", "phnM"
]

PROFILES = [
    "complete", "partial", "absent"
]

CLASSICAL_PHYLOGROUPS = [
    "A", "B1", "B2", "C",
    "D", "E", "F", "G"
]

OUTCOMES = {
    "ARG_hit_count": "Total ARG hits",
    "unique_ARG_count": "Distinct ARGs",
    "chromosomal_ARG_hit_count": "Chromosomal ARG hits",
    "plasmid_ARG_hit_count": "Plasmid-associated ARG hits",
    "ARG_associated_replicon_count": "ARG-associated replicons"
}


# General figure export

def save_figure(fig, output):

    output = Path(output)

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    fig.tight_layout()

    for extension in ["png", "pdf", "svg", "tiff"]:

        fig.savefig(
            output.with_suffix("." + extension),
            dpi=600,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)


# Prepare gene detection profiles

def prepare_profiles(data):

    data = data.copy()

    if not data[GENES].isin([0, 1]).all().all():
        raise ValueError("Invalid binary gene matrix")

    data["Pattern"] = (
        data[GENES]
        .astype(str)
        .agg("".join, axis=1)
    )

    data["Status"] = (
        data[GENES[1:]]
        .sum(axis=1)
        .map(
            lambda n:
            "complete" if n == 7
            else "absent" if n == 0
            else "partial"
        )
    )

    return data


# Figure 1: Individual gene prevalence

def figure1(data, output):

    data = prepare_profiles(data)

    counts = data[GENES].sum()

    percentages = (
        100 * counts / len(data)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(
        GENES, percentages
    )

    for bar, count, percentage in zip(
        bars, counts, percentages
    ):

        ax.text(
            bar.get_x() + bar.get_width()/2,
            percentage + 1,
            f"{count:,}\n({percentage:.2f}%)",
            ha="center",
            fontsize=9
        )

    ax.set_ylim(0, 112)
    ax.set_ylabel("Genomes with detected gene (%)")
    ax.set_xlabel("Target gene")

    save_figure(fig, output)


# Figure 2: Binary gene detection patterns

def figure2(data, output):

    data = prepare_profiles(data)

    patterns = data["Pattern"].value_counts()

    dominant = patterns.get("11111111", 0)

    alternatives = patterns.drop(
        "11111111", errors="ignore"
    )

    top = alternatives.head(9).copy()

    remaining = alternatives.iloc[9:].sum()

    if remaining > 0:
        top.loc["Other rare patterns"] = remaining

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 6)
    )

    counts = [
        dominant,
        len(data) - dominant
    ]

    axes[0].bar(
        ["All eight targets", "Alternative profiles"],
        100 * np.asarray(counts) / len(data)
    )

    axes[0].set_ylabel("Percentage of all genomes")
    axes[0].set_title("A. Overall distribution")

    axes[1].barh(
        top.index, top.values
    )

    axes[1].invert_yaxis()
    axes[1].set_xlabel("Number of genomes")
    axes[1].set_title("B. Alternative detection profiles")

    save_figure(fig, output)


# Figure 3: Phylogroup distribution

def figure3(data, output):

    data = prepare_profiles(data)

    grouped = data["Phylogroup"].where(
        data["Phylogroup"].isin(CLASSICAL_PHYLOGROUPS),
        "Unknown / unresolved"
    )

    counts = pd.crosstab(
        grouped, data["Status"]
    ).reindex(
        index=CLASSICAL_PHYLOGROUPS +
        ["Unknown / unresolved"],
        columns=PROFILES,
        fill_value=0
    )

    percentages = (
        counts.div(counts.sum(axis=1), axis=0)
        * 100
    )

    ax = percentages.plot(
        kind="bar",
        stacked=True,
        figsize=(12, 6)
    )

    ax.set_ylim(0, 100)
    ax.set_ylabel("Genomes (%)")
    ax.set_xlabel("Phylogroup")

    save_figure(ax.figure, output)


# Figure 4: Top 25 sequence types

def figure4(st_results, output):

    data = st_results.copy()

    data["ST_numeric"] = (
        pd.to_numeric(data["ST"], errors="raise")
    )

    data = data.sort_values(
        ["Total", "ST_numeric"],
        ascending=[False, True]
    ).head(25)

    labels = [
        f"ST{row.ST} (n={row.Total:,})" +
        (" *" if row.P_exact_2x3_FDR < 0.05 else "")
        for row in data.itertuples()
    ]

    fig, ax = plt.subplots(figsize=(10, 10))

    left = np.zeros(len(data))

    for status in PROFILES:

        values = data[
            status.capitalize() + "_percent"
        ].to_numpy()

        ax.barh(
            labels,
            values,
            left=left,
            label=status.capitalize()
        )

        left += values

    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Genomes (%)")
    ax.set_ylabel("Sequence type")
    ax.legend()

    fig.text(
        0.5, 0.01,
        "* FDR-adjusted P < 0.05 across all assigned STs",
        ha="center"
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    save_figure(fig, output)


# Figure 5: pks carriage and phn profiles

def figure5(data, output):

    counts = pd.crosstab(
        data["phn_operon_status"],
        data["Pks_presence"]
    ).reindex(
        index=PROFILES,
        columns=[0, 1],
        fill_value=0
    )

    percentages = (
        counts.div(counts.sum(axis=0), axis=1)
        * 100
    )

    labels = [
        "pks-negative",
        "pks-positive"
    ]

    fig, axes = plt.subplots(
        1, 2, figsize=(10, 5)
    )

    axes[0].bar(
        labels,
        percentages.loc["complete"]
    )

    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Genomes (%)")
    axes[0].set_title("A. Complete profiles")

    percentages.loc[
        ["partial", "absent"]
    ].T.set_axis(labels).plot(
        kind="bar",
        ax=axes[1]
    )

    axes[1].set_ylabel("Genomes (%)")
    axes[1].set_title("B. Partial and absent profiles")

    save_figure(fig, output)


# General forest plot

def draw_forest(
    ax, estimates, lower, upper,
    labels, xlabel
):

    estimates = np.asarray(estimates, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if not np.all(
        np.isfinite([estimates, lower, upper])
    ):
        raise ValueError("Invalid confidence intervals")

    if np.any(lower <= 0):
        raise ValueError("Non-positive confidence limits")

    y = np.arange(len(estimates))

    ax.errorbar(
        estimates,
        y,
        xerr=[
            estimates - lower,
            upper - estimates
        ],
        fmt="o",
        capsize=4
    )

    ax.axvline(
        1, linestyle="--", color="gray"
    )

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel(xlabel)


# Figure 6: ARG burden and adjusted associations

def figure6(data, model_results, output):

    fig, axes = plt.subplots(
        2, 2, figsize=(14, 10)
    )

    panels = [
        ("A", "ARG_hit_count"),
        ("B", "plasmid_ARG_hit_count"),
        ("C", "chromosomal_ARG_hit_count")
    ]

    for ax, (panel, outcome) in zip(
        axes.flat, panels
    ):

        values = [
            data.loc[
                data["phn_operon_status"] == status,
                outcome
            ].to_numpy()
            for status in PROFILES
        ]

        ax.boxplot(
            values,
            showmeans=True,
            showfliers=True
        )

        ax.set_xticks(
            [1, 2, 3],
            [s.capitalize() for s in PROFILES]
        )

        ax.set_ylabel(
            OUTCOMES[outcome] + " per genome"
        )

        ax.set_title(panel)
        ax.set_ylim(bottom=0)

    adjusted = model_results.loc[
        model_results["Population"].eq("Full_dataset")
        & model_results["Model"].eq("Conditional_Poisson_ST")
        & model_results["Comparison"].eq("partial_vs_complete")
    ].set_index("Outcome").reindex(
        list(OUTCOMES)
    )

    if not adjusted["Status"].eq("OK").all():
        raise ValueError("Unvalidated model estimates")

    draw_forest(
        axes[1, 1],
        adjusted["Mean_count_ratio"],
        adjusted["CI95_low"],
        adjusted["CI95_high"],
        list(OUTCOMES.values()),
        "Mean count ratio (95% CI)"
    )

    axes[1, 1].set_title(
        "D. ST-adjusted associations"
    )

    save_figure(fig, output)


# Figure 7: IncFIB(K) associations

def figure7(
    replicon_results,
    exact_results,
    output
):

    data = replicon_results.loc[
        replicon_results["Population"].eq("Full_dataset")
        & replicon_results["Replicon"].eq("IncFIB(K)")
    ].copy()

    exact = exact_results.loc[
        exact_results["Population"].eq("Full_dataset")
        & exact_results["Replicon"].eq("IncFIB(K)")
    ]

    data = data.merge(
        exact[
            [
                "Population", "Replicon",
                "Model", "P_exact_FDR"
            ]
        ],
        on=["Population", "Replicon", "Model"],
        how="left",
        validate="one_to_one"
    )

    data["P_final_FDR"] = np.where(
        data["Model"].eq("Crude_Fisher"),
        data["P_FDR"],
        data["P_exact_FDR"]
    )

    models = [
        "Crude_Fisher",
        "CMH_Phylogroup",
        "CMH_ST"
    ]

    data = data.set_index("Model").reindex(models)

    model_labels = [
        "Unadjusted",
        "Phylogroup-stratified",
        "ST-stratified"
    ]

    labels = [
        f"{label} (FDR P={p:.3g})"
        for label, p in zip(
            model_labels,
            data["P_final_FDR"]
        )
    ]

    fig, ax = plt.subplots(figsize=(10, 4))

    draw_forest(
        ax,
        data["OR"],
        data["CI95_low"],
        data["CI95_high"],
        labels,
        "Odds ratio (95% CI)"
    )

    ax.set_title(
        "IncFIB(K) and complete phnG-phnM profiles"
    )

    save_figure(fig, output)
