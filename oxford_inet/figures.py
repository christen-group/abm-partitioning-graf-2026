from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .config import (
    AVERAGE_CROSS_SHARE_FIGURE_FILE,
    HORIZON_CROSS_SHARE_FIGURE_FILE,
    PARTITIONING_SCHEME_COLORS,
    PARTITIONING_SCHEME_LABELS,
    PARTITIONING_SCHEMES,
)


def create_aggregate_partitioning_scheme_figure(
    aggregate_summary_rows: list[dict[str, object]],
) -> None:
    """Plot cross-partition purchase quantity by partitioning scheme."""
    mean_field = "mean_of_seed_mean_cross_partition_share"
    rows_by_scheme = {
        str(summary_row["partitioning_scheme"]): summary_row
        for summary_row in aggregate_summary_rows
    }
    labels = [
        PARTITIONING_SCHEME_LABELS[scheme_name]
        for scheme_name in PARTITIONING_SCHEMES
    ]
    means = [
        float(rows_by_scheme[scheme_name][mean_field])
        for scheme_name in PARTITIONING_SCHEMES
    ]
    colors = [
        PARTITIONING_SCHEME_COLORS[scheme_name]
        for scheme_name in PARTITIONING_SCHEMES
    ]

    AVERAGE_CROSS_SHARE_FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 6))
    positions = list(range(len(labels)))
    axis.bar(positions, means, color=colors)

    axis.set_xticks(positions, labels)
    axis.set_ylim(0.0, 1.0)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axis.set_ylabel("Cross-partition purchase quantity (%)")
    axis.set_title("Oxford/INET: cross-partition purchase quantity")
    axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()
    figure.savefig(
        AVERAGE_CROSS_SHARE_FIGURE_FILE,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def create_horizon_figure(
    horizon_summary_rows: list[dict[str, object]],
) -> None:
    """Plot cumulative cross-partition purchase quantity by horizon."""
    mean_field = "mean_cumulative_cross_partition_share"

    HORIZON_CROSS_SHARE_FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 6))

    for scheme_name in PARTITIONING_SCHEMES:
        selected_rows = sorted(
            (
                summary_row
                for summary_row in horizon_summary_rows
                if str(summary_row["partitioning_scheme"]) == scheme_name
            ),
            key=lambda candidate_row: int(candidate_row["checkpoint"]),
        )
        checkpoints = [
            int(summary_row["checkpoint"])
            for summary_row in selected_rows
        ]
        means = [
            float(summary_row[mean_field])
            for summary_row in selected_rows
        ]

        axis.plot(
            checkpoints,
            means,
            marker="o",
            color=PARTITIONING_SCHEME_COLORS[scheme_name],
            label=PARTITIONING_SCHEME_LABELS[scheme_name],
        )

    axis_checkpoints = sorted({
        int(summary_row["checkpoint"])
        for summary_row in horizon_summary_rows
    })

    axis.set_xticks(axis_checkpoints)
    axis.set_ylim(0.0, 1.0)
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axis.set_xlabel("Simulation horizon (timesteps)")
    axis.set_ylabel("Cross-partition purchase quantity (%)")
    axis.set_title(
        "Oxford/INET: cross-partition purchase quantity by horizon"
    )
    axis.grid(alpha=0.25)
    axis.legend(title="Partitioning scheme")

    figure.tight_layout()
    figure.savefig(
        HORIZON_CROSS_SHARE_FIGURE_FILE,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(figure)


def create_figures(
    aggregate_summary_rows: list[dict[str, object]],
    horizon_summary_rows: list[dict[str, object]],
) -> None:
    """Create the aggregate comparison and cumulative horizon figures."""
    create_aggregate_partitioning_scheme_figure(aggregate_summary_rows)
    create_horizon_figure(horizon_summary_rows)
