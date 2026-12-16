from __future__ import annotations

from .config import (
    HORIZON_ROBUSTNESS_FILE,
    PARTITIONING_SCHEME_LABELS,
    PARTITIONING_SCHEME_RESULTS_SUMMARY_FILE,
    PARTITIONING_SCHEMES,
    PRIMARY_BOUNDARY_THRESHOLD,
)
from .indicators import threshold_tag
from .outputs import write_csv

ResultRow = dict[str, object]

MEAN_CROSS_SHARE_FIELD = "mean_of_seed_mean_cross_partition_share"
SEED_SD_FIELD = "standard_deviation_of_seed_mean_cross_partition_share"
HORIZON_MEAN_FIELD = "mean_cumulative_cross_partition_share"

SCHEME_LABEL = "Partitioning scheme"
CROSS_QUANTITY_LABEL = "Cross-partition purchase quantity (%)"
SEED_VARIATION_LABEL = "Seed variation (percentage points)"
MATERIAL_BOUNDARY_LABEL = (
    "Groups with ≥10% cross-partition purchase quantity (%)"
)
MEAN_GROUP_CROSS_LABEL = (
    "Average cross-partition purchase quantity per group (%)"
)
FIRST_RANK_LABEL = "Seeds ranked first"
HORIZON_LABEL = "Horizon (timesteps)"


def create_aggregate_partitioning_scheme_table(
    aggregate_summary_rows: list[ResultRow],
) -> list[ResultRow]:
    """Create the compact aggregate table with reader-facing percentages."""
    rows_by_scheme = {
        str(summary_record["partitioning_scheme"]): summary_record
        for summary_record in aggregate_summary_rows
    }
    primary_tag = threshold_tag(PRIMARY_BOUNDARY_THRESHOLD)
    boundary_field = f"mean_material_boundary_node_share_model_{primary_tag}"
    table_rows: list[ResultRow] = []

    for scheme_name in PARTITIONING_SCHEMES:
        source_record = rows_by_scheme[scheme_name]
        seed_count = int(source_record["simulation_seed_count"])
        first_rank_count = int(source_record["first_rank_seed_count"])

        table_rows.append({
            SCHEME_LABEL: PARTITIONING_SCHEME_LABELS[scheme_name],
            CROSS_QUANTITY_LABEL: round(
                100.0 * float(source_record[MEAN_CROSS_SHARE_FIELD]),
                2,
            ),
            SEED_VARIATION_LABEL: round(
                100.0 * float(source_record[SEED_SD_FIELD]),
                2,
            ),
            MATERIAL_BOUNDARY_LABEL: round(
                100.0 * float(source_record[boundary_field]),
                2,
            ),
            MEAN_GROUP_CROSS_LABEL: round(
                100.0 * float(source_record["mean_node_cross_share_model"]),
                2,
            ),
            FIRST_RANK_LABEL: f"{first_rank_count} of {seed_count}",
        })

    return table_rows


def create_horizon_table(horizon_summary_rows: list[ResultRow]) -> list[ResultRow]:
    """Create a wide horizon table with reader-facing percentages."""
    checkpoints = sorted({
        int(horizon_record["checkpoint"])
        for horizon_record in horizon_summary_rows
    })
    records_by_checkpoint = {
        (
            int(horizon_record["checkpoint"]),
            str(horizon_record["partitioning_scheme"]),
        ): horizon_record
        for horizon_record in horizon_summary_rows
    }
    table_rows: list[ResultRow] = []

    for checkpoint in checkpoints:
        table_row: ResultRow = {HORIZON_LABEL: checkpoint}

        for scheme_name in PARTITIONING_SCHEMES:
            source_record = records_by_checkpoint[(checkpoint, scheme_name)]
            table_row[PARTITIONING_SCHEME_LABELS[scheme_name]] = round(
                100.0 * float(source_record[HORIZON_MEAN_FIELD]),
                2,
            )

        table_rows.append(table_row)

    return table_rows


def write_summary_tables(
    aggregate_summary_rows: list[ResultRow],
    horizon_summary_rows: list[ResultRow],
) -> tuple[list[ResultRow], list[ResultRow]]:
    """Create and save the aggregate and horizon CSV results."""
    aggregate_table_rows = create_aggregate_partitioning_scheme_table(
        aggregate_summary_rows
    )
    horizon_table_rows = create_horizon_table(horizon_summary_rows)

    aggregate_fieldnames = [
        SCHEME_LABEL,
        CROSS_QUANTITY_LABEL,
        SEED_VARIATION_LABEL,
        MATERIAL_BOUNDARY_LABEL,
        MEAN_GROUP_CROSS_LABEL,
        FIRST_RANK_LABEL,
    ]
    horizon_fieldnames = [
        HORIZON_LABEL,
        *(
            PARTITIONING_SCHEME_LABELS[scheme_name]
            for scheme_name in PARTITIONING_SCHEMES
        ),
    ]

    write_csv(
        PARTITIONING_SCHEME_RESULTS_SUMMARY_FILE,
        aggregate_table_rows,
        aggregate_fieldnames,
    )
    write_csv(
        HORIZON_ROBUSTNESS_FILE,
        horizon_table_rows,
        horizon_fieldnames,
    )

    return aggregate_table_rows, horizon_table_rows
