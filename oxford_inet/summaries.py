from __future__ import annotations
from statistics import mean, stdev

from .config import (
    BOUNDARY_THRESHOLDS,
    HORIZON_CHECKPOINTS,
    PARTITIONING_SCHEMES,
    SIMULATION_SEEDS,
    TIME_STEPS,
)
from .indicators import threshold_tag

ResultRow = dict[str, object]


def _mean_float(records: list[ResultRow], field_name: str) -> float:
    """Return the mean of one numeric result field."""
    return mean(float(record[field_name]) for record in records)


def _assign_dense_ranks(
        records: list[ResultRow],
        value_field: str,
        rank_field: str,
) -> None:
    """Assign ascending dense ranks while preserving genuine ties."""
    ranked_records = sorted(
        records,
        key=lambda candidate_record: (
            float(candidate_record[value_field]),
            str(candidate_record["partitioning_scheme"]),
        ),
    )

    previous_value: float | None = None
    current_rank = 0

    for ranked_record in ranked_records:
        current_value = float(ranked_record[value_field])

        if previous_value is None or current_value != previous_value:
            current_rank += 1
            previous_value = current_value

        ranked_record[rank_field] = current_rank


def create_seed_summary_rows(partitioning_scheme_rows: list[ResultRow]) -> list[ResultRow]:
    """Create one summary row for each simulation seed and partitioning scheme."""
    seed_summary_rows: list[ResultRow] = []

    for simulation_seed in SIMULATION_SEEDS:
        per_seed_rows: list[ResultRow] = []

        for partitioning_scheme_name in PARTITIONING_SCHEMES:
            selected_rows = [
                partitioning_scheme_record
                for partitioning_scheme_record in partitioning_scheme_rows
                if (
                        partitioning_scheme_record["simulation_seed"] == simulation_seed
                        and partitioning_scheme_record["partitioning_scheme"]
                        == partitioning_scheme_name
                )
            ]

            if len(selected_rows) != TIME_STEPS:
                raise AssertionError(
                    f"Seed {simulation_seed}, partitioning scheme "
                    f"{partitioning_scheme_name}: expected "
                    f"{TIME_STEPS} rows, received {len(selected_rows)}."
                )

            summary_row: ResultRow = {
                "simulation_seed": simulation_seed,
                "partitioning_scheme": partitioning_scheme_name,
                "time_steps": len(selected_rows),
                "mean_cross_partition_share": _mean_float(
                    selected_rows,
                    "cross_partition_share",
                ),
                "minimum_cross_partition_share": min(
                    float(partitioning_scheme_record["cross_partition_share"])
                    for partitioning_scheme_record in selected_rows
                ),
                "maximum_cross_partition_share": max(
                    float(partitioning_scheme_record["cross_partition_share"])
                    for partitioning_scheme_record in selected_rows
                ),
                "mean_binary_boundary_node_share_all": _mean_float(
                    selected_rows,
                    "binary_boundary_node_share_all",
                ),
                "mean_binary_boundary_node_share_model": _mean_float(
                    selected_rows,
                    "binary_boundary_node_share_model",
                ),
                "mean_node_cross_share_all": _mean_float(
                    selected_rows,
                    "mean_node_cross_share_all",
                ),
                "mean_node_cross_share_model": _mean_float(
                    selected_rows,
                    "mean_node_cross_share_model",
                ),
                "mean_node_cross_share_row": _mean_float(
                    selected_rows,
                    "mean_node_cross_share_row",
                ),
            }

            for boundary_threshold in BOUNDARY_THRESHOLDS:
                tag = threshold_tag(boundary_threshold)

                for scope_name in ("all", "model", "row"):
                    field_name = f"material_boundary_node_share_{scope_name}_{tag}"
                    summary_row[f"mean_{field_name}"] = _mean_float(
                        selected_rows,
                        field_name,
                    )

            per_seed_rows.append(summary_row)

        _assign_dense_ranks(
            per_seed_rows,
            "mean_cross_partition_share",
            "cross_partition_rank",
        )

        seed_summary_rows.extend(per_seed_rows)

    return seed_summary_rows


def create_aggregate_summary_rows(
        seed_summary_rows: list[ResultRow],
        partitioning_scheme_rows: list[ResultRow],
) -> list[ResultRow]:
    """Aggregate the seed-level summaries across simulation seeds."""
    aggregate_rows: list[ResultRow] = []

    for partitioning_scheme_name in PARTITIONING_SCHEMES:
        selected_seed_rows = [
            seed_record
            for seed_record in seed_summary_rows
            if seed_record["partitioning_scheme"] == partitioning_scheme_name
        ]

        if len(selected_seed_rows) != len(SIMULATION_SEEDS):
            raise AssertionError(
                f"Partitioning scheme {partitioning_scheme_name}: expected {len(SIMULATION_SEEDS)} "
                f"seed summaries, received {len(selected_seed_rows)}."
            )

        selected_partitioning_scheme_rows = [
            partitioning_scheme_record
            for partitioning_scheme_record in partitioning_scheme_rows
            if partitioning_scheme_record["partitioning_scheme"] == partitioning_scheme_name
        ]
        seed_mean_cross_shares = [
            float(seed_record["mean_cross_partition_share"])
            for seed_record in selected_seed_rows
        ]
        observed_cross_shares = [
            float(partitioning_scheme_record["cross_partition_share"])
            for partitioning_scheme_record in selected_partitioning_scheme_rows
        ]
        first_rank_count = sum(
            int(seed_record["cross_partition_rank"]) == 1
            for seed_record in selected_seed_rows
        )

        aggregate_row: ResultRow = {
            "partitioning_scheme": partitioning_scheme_name,
            "simulation_seed_count": len(selected_seed_rows),
            "time_steps_per_seed": TIME_STEPS,
            "total_partitioning_scheme_observations": len(selected_partitioning_scheme_rows),
            "mean_of_seed_mean_cross_partition_share": mean(seed_mean_cross_shares),
            "standard_deviation_of_seed_mean_cross_partition_share": (
                stdev(seed_mean_cross_shares)
                if len(seed_mean_cross_shares) > 1
                else 0.0
            ),
            "minimum_seed_mean_cross_partition_share": min(seed_mean_cross_shares),
            "maximum_seed_mean_cross_partition_share": max(seed_mean_cross_shares),
            "minimum_observed_cross_partition_share": min(observed_cross_shares),
            "maximum_observed_cross_partition_share": max(observed_cross_shares),
            "mean_binary_boundary_node_share_all": _mean_float(
                selected_seed_rows,
                "mean_binary_boundary_node_share_all",
            ),
            "mean_binary_boundary_node_share_model": _mean_float(
                selected_seed_rows,
                "mean_binary_boundary_node_share_model",
            ),
            "mean_node_cross_share_all": _mean_float(
                selected_seed_rows,
                "mean_node_cross_share_all",
            ),
            "mean_node_cross_share_model": _mean_float(
                selected_seed_rows,
                "mean_node_cross_share_model",
            ),
            "mean_node_cross_share_row": _mean_float(
                selected_seed_rows,
                "mean_node_cross_share_row",
            ),
            "mean_cross_partition_rank": mean(
                int(seed_record["cross_partition_rank"])
                for seed_record in selected_seed_rows
            ),
            "first_rank_seed_count": first_rank_count,
            "first_rank_seed_share": first_rank_count / len(selected_seed_rows),
        }

        for boundary_threshold in BOUNDARY_THRESHOLDS:
            tag = threshold_tag(boundary_threshold)

            for scope_name in ("all", "model", "row"):
                field_name = f"mean_material_boundary_node_share_{scope_name}_{tag}"
                aggregate_row[field_name] = _mean_float(
                    selected_seed_rows,
                    field_name,
                )

        aggregate_rows.append(aggregate_row)

    return aggregate_rows


def create_horizon_seed_rows(partitioning_scheme_rows: list[ResultRow]) -> list[ResultRow]:
    """Calculate cumulative partitioning-scheme results at each horizon checkpoint."""
    horizon_rows: list[ResultRow] = []

    for simulation_seed in SIMULATION_SEEDS:
        previous_means: dict[str, float] = {}

        for checkpoint in HORIZON_CHECKPOINTS:
            checkpoint_rows: list[ResultRow] = []

            for partitioning_scheme_name in PARTITIONING_SCHEMES:
                selected_rows = [
                    partitioning_scheme_record
                    for partitioning_scheme_record in partitioning_scheme_rows
                    if (
                            partitioning_scheme_record["simulation_seed"] == simulation_seed
                            and partitioning_scheme_record["partitioning_scheme"]
                            == partitioning_scheme_name
                            and int(partitioning_scheme_record["time_step"]) < checkpoint
                    )
                ]

                if len(selected_rows) != checkpoint:
                    raise AssertionError(
                        f"Seed {simulation_seed}, partitioning scheme "
                        f"{partitioning_scheme_name}, checkpoint "
                        f"{checkpoint}: expected {checkpoint} rows, "
                        f"received {len(selected_rows)}."
                    )

                cumulative_mean = _mean_float(
                    selected_rows,
                    "cross_partition_share",
                )
                previous_mean = previous_means.get(partitioning_scheme_name)
                absolute_change = (
                    None
                    if previous_mean is None
                    else abs(cumulative_mean - previous_mean)
                )

                checkpoint_row: ResultRow = {
                    "simulation_seed": simulation_seed,
                    "checkpoint": checkpoint,
                    "partitioning_scheme": partitioning_scheme_name,
                    "cumulative_mean_cross_partition_share": cumulative_mean,
                    "absolute_change_from_previous_checkpoint": absolute_change,
                }

                checkpoint_rows.append(checkpoint_row)
                previous_means[partitioning_scheme_name] = cumulative_mean

            _assign_dense_ranks(
                checkpoint_rows,
                "cumulative_mean_cross_partition_share",
                "cross_partition_rank",
            )

            horizon_rows.extend(checkpoint_rows)

    return horizon_rows


def create_horizon_summary_rows(
        horizon_seed_rows: list[ResultRow],
) -> list[ResultRow]:
    """Summarise cumulative checkpoint results across simulation seeds."""
    summary_rows: list[ResultRow] = []

    for checkpoint in HORIZON_CHECKPOINTS:
        checkpoint_summary_rows: list[ResultRow] = []

        for partitioning_scheme_name in PARTITIONING_SCHEMES:
            selected_rows = [
                horizon_record
                for horizon_record in horizon_seed_rows
                if (
                        horizon_record["checkpoint"] == checkpoint
                        and horizon_record["partitioning_scheme"] == partitioning_scheme_name
                )
            ]

            if len(selected_rows) != len(SIMULATION_SEEDS):
                raise AssertionError(
                    f"Checkpoint {checkpoint}, partitioning scheme "
                    f"{partitioning_scheme_name}: expected "
                    f"{len(SIMULATION_SEEDS)} seed rows, "
                    f"received {len(selected_rows)}."
                )

            cumulative_means = [
                float(
                    horizon_record[
                        "cumulative_mean_cross_partition_share"
                    ]
                )
                for horizon_record in selected_rows
            ]
            checkpoint_changes = [
                float(
                    horizon_record[
                        "absolute_change_from_previous_checkpoint"
                    ]
                )
                for horizon_record in selected_rows
                if (
                        horizon_record[
                            "absolute_change_from_previous_checkpoint"
                        ]
                        is not None
                )
            ]
            first_rank_count = sum(
                int(horizon_record["cross_partition_rank"]) == 1
                for horizon_record in selected_rows
            )

            checkpoint_summary_rows.append({
                "checkpoint": checkpoint,
                "partitioning_scheme": partitioning_scheme_name,
                "simulation_seed_count": len(selected_rows),
                "mean_cumulative_cross_partition_share": mean(
                    cumulative_means
                ),
                "standard_deviation_cumulative_cross_partition_share": (
                    stdev(cumulative_means)
                    if len(cumulative_means) > 1
                    else 0.0
                ),
                "minimum_cumulative_cross_partition_share": min(
                    cumulative_means
                ),
                "maximum_cumulative_cross_partition_share": max(
                    cumulative_means
                ),
                "mean_absolute_change_from_previous_checkpoint": (
                    mean(checkpoint_changes)
                    if checkpoint_changes
                    else None
                ),
                "first_rank_seed_count": first_rank_count,
                "first_rank_seed_share": first_rank_count / len(selected_rows),
            })

        _assign_dense_ranks(
            checkpoint_summary_rows,
            "mean_cumulative_cross_partition_share",
            "partitioning_scheme_rank",
        )

        summary_rows.extend(checkpoint_summary_rows)

    return summary_rows
