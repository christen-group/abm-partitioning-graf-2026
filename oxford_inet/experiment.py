from __future__ import annotations

import numpy as np

from .config import (
    AVERAGE_CROSS_SHARE_FIGURE_FILE,
    BOUNDARY_THRESHOLDS,
    DATA_SEED,
    HORIZON_CROSS_SHARE_FIGURE_FILE,
    HORIZON_ROBUSTNESS_FILE,
    PARTITIONING_SCHEME_RESULTS_SUMMARY_FILE,
    PARTITIONING_SCHEMES,
    PRIMARY_BOUNDARY_THRESHOLD,
    SIMULATION_SEEDS,
    TIME_STEPS,
)
from .data import ensure_cached_datawrapper, load_fresh_cached_datawrapper
from .figures import create_figures
from .indicators import threshold_tag
from .outputs import clear_previous_outputs
from .runner import run_simulation_seed
from .summaries import (
    create_aggregate_summary_rows,
    create_horizon_seed_rows,
    create_horizon_summary_rows,
    create_seed_summary_rows,
)
from .tables import write_summary_tables


def _rank_groups(
        records: list[dict[str, object]],
        rank_field: str,
) -> tuple[tuple[str, ...], ...]:
    """Return partitioning-scheme names grouped by their dense rank."""
    grouped: dict[int, list[str]] = {}

    for record in records:
        rank = int(record[rank_field])
        grouped.setdefault(rank, []).append(str(record["partitioning_scheme"]))

    return tuple(
        tuple(sorted(grouped[rank]))
        for rank in sorted(grouped)
    )


def _format_rank_groups(rank_groups: tuple[tuple[str, ...], ...]) -> str:
    """Format dense-rank groups with equality and ordering symbols."""
    return " < ".join(" = ".join(group) for group in rank_groups)


def run_dependency_analysis() -> None:
    """
    Run the Oxford/INET dependency analysis for the configured simulation seeds.

    The DataWrapper is prepared once with DATA_SEED and reloaded from the same
    cache for each simulation seed. This holds the prepared input data fixed
    while varying seed-dependent processes in the wider model. Aggregate and
    horizon summaries and their corresponding figures are written after all
    runs complete.
    """
    clear_previous_outputs()
    ensure_cached_datawrapper()

    all_timestep_rows: list[dict[str, object]] = []
    all_partitioning_scheme_rows: list[dict[str, object]] = []
    reference_industries: set[str] | None = None

    for simulation_seed in SIMULATION_SEEDS:
        seed_datawrapper = load_fresh_cached_datawrapper()
        seed_results = run_simulation_seed(seed_datawrapper, simulation_seed)
        timestep_rows, partitioning_scheme_rows, industry_universe = seed_results

        if reference_industries is None:
            reference_industries = industry_universe
        elif industry_universe != reference_industries:
            raise AssertionError(
                "Industry definitions differ across simulation seeds."
            )

        all_timestep_rows.extend(timestep_rows)
        all_partitioning_scheme_rows.extend(partitioning_scheme_rows)

    expected_timestep_count = len(SIMULATION_SEEDS) * TIME_STEPS
    expected_partitioning_scheme_count = expected_timestep_count * len(PARTITIONING_SCHEMES)

    if len(all_timestep_rows) != expected_timestep_count:
        raise AssertionError(
            f"Expected {expected_timestep_count} total timestep rows, "
            f"received {len(all_timestep_rows)}."
        )
    if len(all_partitioning_scheme_rows) != expected_partitioning_scheme_count:
        raise AssertionError(
            f"Expected {expected_partitioning_scheme_count} total partitioning-scheme rows, "
            f"received {len(all_partitioning_scheme_rows)}."
        )

    for timestep_row in all_timestep_rows:
        simulation_seed = int(timestep_row["simulation_seed"])
        time_step = int(timestep_row["time_step"])
        edge_count = int(timestep_row["edge_count"])
        total_quantity = float(timestep_row["total_quantity"])
        edge_density = float(timestep_row["edge_density"])

        if edge_count <= 0:
            raise RuntimeError(
                f"Seed {simulation_seed}, timestep {time_step} "
                "contains no active dependency edges."
            )

        if total_quantity <= 0.0:
            raise RuntimeError(
                f"Seed {simulation_seed}, timestep {time_step} "
                "contains no positive purchase quantity."
            )

        if not 0.0 <= edge_density <= 1.0:
            raise RuntimeError(
                f"Seed {simulation_seed}, timestep {time_step} "
                f"has an invalid edge density: {edge_density}."
            )

        edge_retention = timestep_row["edge_retention"]

        if edge_retention is not None:
            edge_retention_value = float(edge_retention)

            if not 0.0 <= edge_retention_value <= 1.0:
                raise RuntimeError(
                    f"Seed {simulation_seed}, timestep {time_step} "
                    "has an invalid edge-retention share: "
                    f"{edge_retention_value}."
                )

    share_fields = [
        "binary_boundary_node_share_all",
        "binary_boundary_node_share_model",
        "mean_node_cross_share_all",
        "mean_node_cross_share_model",
        "mean_node_cross_share_row",
    ]

    for threshold in BOUNDARY_THRESHOLDS:
        tag = threshold_tag(threshold)

        for scope_name in ("all", "model", "row"):
            share_fields.append(
                f"material_boundary_node_share_{scope_name}_{tag}"
            )

    for partitioning_scheme_row in all_partitioning_scheme_rows:
        simulation_seed = int(partitioning_scheme_row["simulation_seed"])
        time_step = int(partitioning_scheme_row["time_step"])
        partitioning_scheme_name = str(partitioning_scheme_row["partitioning_scheme"])
        cross_share = float(partitioning_scheme_row["cross_partition_share"])
        internal_share = float(partitioning_scheme_row["internal_share"])

        if not 0.0 <= cross_share <= 1.0:
            raise RuntimeError(
                f"Seed {simulation_seed}, timestep {time_step}, "
                f"partitioning scheme {partitioning_scheme_name} has an invalid "
                f"cross-partition share: {cross_share}."
            )

        if not 0.0 <= internal_share <= 1.0:
            raise RuntimeError(
                f"Seed {simulation_seed}, timestep {time_step}, "
                f"partitioning scheme {partitioning_scheme_name} has an invalid "
                f"internal share: {internal_share}."
            )

        if not np.isclose(cross_share + internal_share, 1.0):
            raise RuntimeError(
                f"Seed {simulation_seed}, timestep {time_step}, "
                f"partitioning scheme {partitioning_scheme_name} has cross-partition and "
                "internal shares that do not sum to one."
            )

        for field_name in share_fields:
            share_value = float(partitioning_scheme_row[field_name])

            if not 0.0 <= share_value <= 1.0:
                raise RuntimeError(
                    f"Seed {simulation_seed}, timestep {time_step}, "
                    f"partitioning scheme {partitioning_scheme_name} has an invalid value "
                    f"for {field_name}: {share_value}."
                )

    seed_summary_rows = create_seed_summary_rows(all_partitioning_scheme_rows)
    aggregate_rows = create_aggregate_summary_rows(
        seed_summary_rows,
        all_partitioning_scheme_rows,
    )
    horizon_seed_rows = create_horizon_seed_rows(all_partitioning_scheme_rows)
    horizon_rows = create_horizon_summary_rows(horizon_seed_rows)

    write_summary_tables(aggregate_rows, horizon_rows)
    create_figures(aggregate_rows, horizon_rows)

    generated_files = (
        PARTITIONING_SCHEME_RESULTS_SUMMARY_FILE,
        HORIZON_ROBUSTNESS_FILE,
        AVERAGE_CROSS_SHARE_FIGURE_FILE,
        HORIZON_CROSS_SHARE_FIGURE_FILE,
    )

    missing_files = [
        path
        for path in generated_files
        if not path.exists() or path.stat().st_size <= 0
    ]

    if missing_files:
        missing_text = ", ".join(str(path) for path in missing_files)
        raise RuntimeError(
            "The analysis completed, but one or more output files were not "
            f"created correctly: {missing_text}"
        )

    orders_by_seed: dict[int, tuple[tuple[str, ...], ...]] = {}

    for simulation_seed in SIMULATION_SEEDS:
        rows_for_seed = [
            row
            for row in seed_summary_rows
            if row["simulation_seed"] == simulation_seed
        ]
        orders_by_seed[simulation_seed] = _rank_groups(
            rows_for_seed,
            "cross_partition_rank",
        )

    order_is_consistent = len(set(orders_by_seed.values())) == 1
    total_edge_observations = sum(
        int(row["edge_count"])
        for row in all_timestep_rows
    )

    print("\nOxford/INET multi-seed dependency analysis completed.")
    print(f"Data preparation seed: {DATA_SEED}")
    print(f"Simulation seeds: {list(SIMULATION_SEEDS)}")
    print(f"Total timestep observations: {len(all_timestep_rows)}")
    print(f"Total partitioning-scheme observations: {len(all_partitioning_scheme_rows)}")
    print(
        "Total active dependency-edge observations: "
        f"{total_edge_observations}"
    )
    print(f"Partitioning-scheme results summary: {PARTITIONING_SCHEME_RESULTS_SUMMARY_FILE}")
    print(f"Horizon robustness results: {HORIZON_ROBUSTNESS_FILE}")
    print(f"Average cross-share figure: {AVERAGE_CROSS_SHARE_FIGURE_FILE}")
    print(f"Cumulative horizon figure: {HORIZON_CROSS_SHARE_FIGURE_FILE}")

    print("\nRanking of partitioning schemes by simulation seed:")

    for simulation_seed, partitioning_scheme_ranking in orders_by_seed.items():
        print(f"Seed {simulation_seed}: {_format_rank_groups(partitioning_scheme_ranking)}")

    print(f"Ranking consistent across seeds: {order_is_consistent}")
    print("\nAggregate partitioning-scheme results across simulation seeds:")

    primary_tag = threshold_tag(PRIMARY_BOUNDARY_THRESHOLD)
    boundary_field = (
        f"mean_material_boundary_node_share_model_{primary_tag}"
    )

    for aggregate_row in aggregate_rows:
        partitioning_scheme_name = aggregate_row["partitioning_scheme"]
        mean_cross_share = float(
            aggregate_row["mean_of_seed_mean_cross_partition_share"]
        )
        seed_standard_deviation = float(
            aggregate_row["standard_deviation_of_seed_mean_cross_partition_share"]
        )
        boundary_share = float(aggregate_row[boundary_field])
        node_cross_share = float(
            aggregate_row["mean_node_cross_share_model"]
        )
        first_rank_count = int(
            aggregate_row["first_rank_seed_count"]
        )
        seed_count = int(aggregate_row["simulation_seed_count"])

        print(
            f"{partitioning_scheme_name}: "
            f"mean cross share={mean_cross_share:.6f}, "
            f"standard deviation across seeds={seed_standard_deviation:.6f}, "
            f"10% material boundary-node share={boundary_share:.6f}, "
            f"mean node cross-partition share={node_cross_share:.6f}, "
            f"seeds with lowest cross-partition quantity share="
            f"{first_rank_count} of {seed_count}"
        )

    print("\nCumulative horizon results across simulation seeds:")

    checkpoints = sorted({
        int(row["checkpoint"])
        for row in horizon_rows
    })

    for checkpoint in checkpoints:
        checkpoint_rows = [
            row
            for row in horizon_rows
            if int(row["checkpoint"]) == checkpoint
        ]
        checkpoint_rows.sort(
            key=lambda candidate: (
                int(candidate["partitioning_scheme_rank"]),
                str(candidate["partitioning_scheme"]),
            )
        )
        partitioning_scheme_ranking = _format_rank_groups(
            _rank_groups(checkpoint_rows, "partitioning_scheme_rank")
        )

        print(f"Checkpoint {checkpoint}: {partitioning_scheme_ranking}")

        for checkpoint_row in checkpoint_rows:
            change = checkpoint_row["mean_absolute_change_from_previous_checkpoint"]
            change_text = (
                "not applicable"
                if change is None
                else f"{float(change):.6f}"
            )
            mean_cross_share = float(
                checkpoint_row["mean_cumulative_cross_partition_share"]
            )
            seed_standard_deviation = float(
                checkpoint_row["standard_deviation_cumulative_cross_partition_share"]
            )

            print(
                f"  {checkpoint_row['partitioning_scheme']}: "
                f"mean cumulative cross share={mean_cross_share:.6f}, "
                f"standard deviation across seeds={seed_standard_deviation:.6f}, "
                "mean absolute seed-level change from previous "
                f"checkpoint={change_text}"
            )
