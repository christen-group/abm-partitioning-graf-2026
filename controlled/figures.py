from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .config import (
    DISRUPTION_START,
    FIGURE_FOLDER,
    NON_INTERVENTION_SCENARIOS,
    PARTITIONING_SCHEME_COLORS,
    PARTITIONING_SCHEME_LABELS,
    PARTITIONING_SCHEMES,
    TIME_AXIS_TICKS,
    TIME_STEPS,
)

SCENARIO_AXIS_LABELS = {
    "local_high_persistence": "High persistence",
    "local_low_persistence": "Low persistence",
    "global_high_persistence": "High persistence",
    "global_low_persistence": "Low persistence",
}


def create_average_cross_share_figure(run_average_results: pd.DataFrame) -> None:
    """Plot cross-partition transaction percentages for the 2 × 2 design."""
    average_summary = (
        run_average_results.groupby(
            ["scenario", "partitioning_scheme"],
            as_index=False,
        )["cross_partition_share"]
        .agg(["mean", "std"])
        .reset_index()
    )

    scenario_names = NON_INTERVENTION_SCENARIOS
    positions = list(range(len(scenario_names)))
    bar_width = 0.24
    centre_offset = (len(PARTITIONING_SCHEMES) - 1) / 2

    Path(FIGURE_FOLDER).mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10.5, 6.2))

    for scheme_index, scheme_name in enumerate(PARTITIONING_SCHEMES):
        scheme_rows = (
            average_summary[
                average_summary["partitioning_scheme"] == scheme_name
            ]
            .set_index("scenario")
            .reindex(scenario_names)
        )
        means = scheme_rows["mean"].astype(float).tolist()
        offsets = [
            position + (scheme_index - centre_offset) * bar_width
            for position in positions
        ]

        axis.bar(
            offsets,
            means,
            width=bar_width,
            color=PARTITIONING_SCHEME_COLORS[scheme_name],
            label=PARTITIONING_SCHEME_LABELS[scheme_name],
        )

    axis.axvline(1.5, linewidth=0.9, color="black", alpha=0.35)
    axis.text(
        0.5,
        0.97,
        "Local interactions",
        ha="center",
        va="top",
        fontweight="bold",
        transform=axis.get_xaxis_transform(),
    )
    axis.text(
        2.5,
        0.97,
        "Global interactions",
        ha="center",
        va="top",
        fontweight="bold",
        transform=axis.get_xaxis_transform(),
    )
    axis.set_xticks(
        positions,
        [SCENARIO_AXIS_LABELS[name] for name in scenario_names],
    )
    axis.set_ylim(0.0, 1.0)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axis.set_ylabel("Cross-partition transactions (%)")
    axis.set_title("Cross-partition transactions by scenario")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="Partitioning scheme")

    figure.tight_layout()
    output_path = Path(FIGURE_FOLDER) / "average_cross_partition_share.png"
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def create_intervention_figure(
    intervention_time_series: pd.DataFrame,
) -> None:
    """Plot cross-partition transaction percentages during the disruption."""
    required_columns = {
        "time_step",
        "seed",
        "partitioning_scheme",
        "cross_partition_share",
    }
    missing_columns = required_columns.difference(intervention_time_series.columns)
    if missing_columns:
        raise ValueError(
            "Intervention figure input is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    intervention_summary = (
        intervention_time_series.groupby(
            ["time_step", "partitioning_scheme"],
            as_index=False,
        )["cross_partition_share"]
        .mean()
    )
    Path(FIGURE_FOLDER).mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10.5, 6.2))

    for scheme_name in PARTITIONING_SCHEMES:
        scheme_data = intervention_summary[
            intervention_summary["partitioning_scheme"] == scheme_name
        ]

        axis.plot(
            scheme_data["time_step"],
            scheme_data["cross_partition_share"].astype(float),
            color=PARTITIONING_SCHEME_COLORS[scheme_name],
            linewidth=1.4,
            label=PARTITIONING_SCHEME_LABELS[scheme_name],
        )

    axis.axvline(
        DISRUPTION_START,
        linestyle="--",
        color="black",
        linewidth=1.2,
    )
    axis.annotate(
        "Country B suppliers removed",
        xy=(DISRUPTION_START, 0.96),
        xycoords=("data", "axes fraction"),
        xytext=(6, 0),
        textcoords="offset points",
        ha="left",
        va="top",
    )
    axis.set_xlim(0, TIME_STEPS)
    axis.set_xticks(TIME_AXIS_TICKS)
    axis.set_ylim(0.0, 0.55)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axis.set_xlabel("Timestep")
    axis.set_ylabel("Cross-partition transactions (%)")
    axis.set_title("Cross-partition transactions during supply disruption")
    axis.grid(alpha=0.25)
    axis.legend(title="Partitioning scheme", fontsize=8.5)

    figure.tight_layout()
    output_path = (
        Path(FIGURE_FOLDER)
        / "regional_supply_disruption_time_series.png"
    )
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def create_figures(
    run_average_results: pd.DataFrame,
    intervention_time_series: pd.DataFrame,
) -> None:
    """Create the factorial comparison and intervention figures."""
    create_average_cross_share_figure(run_average_results)
    create_intervention_figure(intervention_time_series)
