from __future__ import annotations

import math

import pandas as pd

from .config import (
    BASELINE_SCENARIO,
    FACTORIAL_CONTRASTS,
    INTERVENTION_SCENARIO,
    PARTITIONING_SCHEMES,
    ROBUSTNESS_CHECKPOINTS,
    ROBUSTNESS_INTERVENTION_WINDOWS,
    ROBUSTNESS_TIME_STEPS,
    SCENARIOS,
    SCENARIO_LABELS,
)

ResultRow = dict[str, object]

RUN_AVERAGE_COLUMNS = [
    "cross_partition_share",
    "binary_boundary_node_share",
    "material_boundary_node_share_10pct",
    "mean_node_cross_share",
    "step_to_step_cross_share_change",
    "cross_partition_edge_retention_share",
]

SCENARIO_CHECK_COLUMNS = [
    "domestic_transaction_share",
    "same_industry_transaction_share",
    "previous_supplier_retention_share",
    "previous_supplier_eligibility_share",
    "average_active_dependency_edges",
    "average_active_dependency_edge_share",
    "average_edge_retention_share",
]

INTERVENTION_BEHAVIOUR_COLUMNS = [
    "disrupted_country_supplier_share",
    "disrupted_country_buyer_foreign_supplier_share",
    "domestic_transaction_share",
    "same_industry_transaction_share",
    "previous_supplier_retention_share",
    "previous_supplier_eligibility_share",
    "active_dependency_edges",
    "edge_retention_share",
]

COUNTERFACTUAL_BEHAVIOUR_METRICS = [
    "domestic_transaction_share",
    "same_industry_transaction_share",
    "previous_supplier_retention_share",
    "previous_supplier_eligibility_share",
    "active_dependency_edges",
    "edge_retention_share",
]


def _mean_std_aggregations(column_names: list[str]) -> dict[str, tuple[str, str]]:
    """Return Pandas named aggregations for means and standard deviations."""
    return {
        f"{column_name}_{statistic}": (column_name, statistic)
        for column_name in column_names
        for statistic in ("mean", "std")
    }


def _difference_counts(differences: pd.Series) -> dict[str, int]:
    """Count positive, negative, and numerically zero paired differences."""
    tolerance = 1e-12
    numeric = differences.to_numpy(dtype=float)

    return {
        "positive_difference_runs": int((numeric > tolerance).sum()),
        "negative_difference_runs": int((numeric < -tolerance).sum()),
        "zero_difference_runs": int((abs(numeric) <= tolerance).sum()),
        "total_runs": int(len(numeric)),
    }


def build_scenario_configuration_table() -> pd.DataFrame:
    """Return a self-contained table of scenario factors and parameters."""
    rows: list[ResultRow] = []

    for scenario_name, scenario_config in SCENARIOS.items():
        rows.append({
            "scenario": scenario_name,
            "scenario_label": SCENARIO_LABELS[scenario_name],
            "analysis_role": (
                "paired_intervention"
                if scenario_name == INTERVENTION_SCENARIO
                else "factorial_non_intervention"
            ),
            "interaction_locality": scenario_config["interaction_locality"],
            "supplier_persistence_level": scenario_config["supplier_persistence_level"],
            "domestic_preference": scenario_config["domestic_preference"],
            "same_industry_demand_probability": scenario_config[
                "same_industry_demand_probability"
            ],
            "foreign_market_access": scenario_config["foreign_market_access"],
            "supplier_persistence_probability": scenario_config["supplier_persistence_probability"],
            "uniform_choice_weight": scenario_config["uniform_choice_weight"],
            "price_importance": scenario_config["price_importance"],
            "disruption_start": scenario_config["disruption_start"],
        })

    return pd.DataFrame(rows)


def calculate_run_average_results(partitioning_scheme_results: pd.DataFrame) -> pd.DataFrame:
    """Average partitioning-scheme indicators over time for every scenario and seed."""
    return (
        partitioning_scheme_results.groupby(
            [
                "scenario",
                "interaction_locality",
                "supplier_persistence_level",
                "seed",
                "partitioning_scheme",
            ],
            as_index=False,
        )[RUN_AVERAGE_COLUMNS]
        .mean()
    )


def calculate_average_results_summary(
    run_average_results: pd.DataFrame,
) -> pd.DataFrame:
    """Create a compact partitioning-scheme summary across repeated seeds."""
    return run_average_results.groupby(
        ["scenario", "interaction_locality", "supplier_persistence_level", "partitioning_scheme"],
        as_index=False,
    ).agg(**_mean_std_aggregations(RUN_AVERAGE_COLUMNS))


def calculate_scenario_check_summary(run_checks: pd.DataFrame) -> pd.DataFrame:
    """Create a compact non-intervention scenario summary across seeds."""
    return run_checks.groupby(
        ["scenario", "interaction_locality", "supplier_persistence_level"],
        as_index=False,
    ).agg(**_mean_std_aggregations(SCENARIO_CHECK_COLUMNS))


def calculate_factorial_contrast_summary(
    run_average_results: pd.DataFrame,
    run_checks: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate seed-paired contrasts that change exactly one design factor.

    Partitioning-scheme metrics are compared within each scheme. Behaviour metrics are compared
    at scenario level. Positive differences mean comparison minus reference.
    """
    rows: list[ResultRow] = []

    for contrast_name, contrast_config in FACTORIAL_CONTRASTS.items():
        reference_scenario = str(contrast_config["reference_scenario"])
        comparison_scenario = str(contrast_config["comparison_scenario"])
        common_fields = {
            "contrast": contrast_name,
            "contrast_label": contrast_config["label"],
            "factor": contrast_config["factor"],
            "reference_scenario": reference_scenario,
            "comparison_scenario": comparison_scenario,
        }

        reference_partitioning_scheme = run_average_results.loc[
            run_average_results["scenario"] == reference_scenario,
            ["seed", "partitioning_scheme", *RUN_AVERAGE_COLUMNS],
        ]
        comparison_partitioning_scheme = run_average_results.loc[
            run_average_results["scenario"] == comparison_scenario,
            ["seed", "partitioning_scheme", *RUN_AVERAGE_COLUMNS],
        ]
        paired_partitioning_scheme = reference_partitioning_scheme.merge(
            comparison_partitioning_scheme,
            on=["seed", "partitioning_scheme"],
            suffixes=("_reference", "_comparison"),
            validate="one_to_one",
        )

        for partitioning_scheme_name in PARTITIONING_SCHEMES:
            partitioning_scheme_pairs = paired_partitioning_scheme.loc[
                paired_partitioning_scheme["partitioning_scheme"] == partitioning_scheme_name
            ]

            for metric_name in RUN_AVERAGE_COLUMNS:
                reference_values = partitioning_scheme_pairs[
                    f"{metric_name}_reference"
                ].astype(float)
                comparison_values = partitioning_scheme_pairs[
                    f"{metric_name}_comparison"
                ].astype(float)
                differences = comparison_values - reference_values
                rows.append({
                    **common_fields,
                    "metric_category": "partitioning_scheme_indicator",
                    "partitioning_scheme": partitioning_scheme_name,
                    "metric": metric_name,
                    "reference_mean": float(reference_values.mean()),
                    "comparison_mean": float(comparison_values.mean()),
                    "mean_paired_difference": float(differences.mean()),
                    "paired_difference_std": float(differences.std()),
                    **_difference_counts(differences),
                })

        reference_checks = run_checks.loc[
            run_checks["scenario"] == reference_scenario,
            ["seed", *SCENARIO_CHECK_COLUMNS],
        ]
        comparison_checks = run_checks.loc[
            run_checks["scenario"] == comparison_scenario,
            ["seed", *SCENARIO_CHECK_COLUMNS],
        ]
        paired_checks = reference_checks.merge(
            comparison_checks,
            on="seed",
            suffixes=("_reference", "_comparison"),
            validate="one_to_one",
        )

        for metric_name in SCENARIO_CHECK_COLUMNS:
            reference_values = paired_checks[f"{metric_name}_reference"].astype(float)
            comparison_values = paired_checks[f"{metric_name}_comparison"].astype(float)
            differences = comparison_values - reference_values
            rows.append({
                **common_fields,
                "metric_category": "scenario_check",
                "partitioning_scheme": "not_applicable",
                "metric": metric_name,
                "reference_mean": float(reference_values.mean()),
                "comparison_mean": float(comparison_values.mean()),
                "mean_paired_difference": float(differences.mean()),
                "paired_difference_std": float(differences.std()),
                **_difference_counts(differences),
            })

    return pd.DataFrame(rows)


def calculate_robustness_checkpoint_values(
    partitioning_scheme_results: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate cumulative means for one non-intervention scenario."""
    checkpoint_rows: list[ResultRow] = []
    checkpoints = [
        checkpoint
        for checkpoint in ROBUSTNESS_CHECKPOINTS
        if checkpoint <= ROBUSTNESS_TIME_STEPS
    ]
    checkpoint_set = set(checkpoints)
    grouped_results = partitioning_scheme_results.groupby(
        ["scenario", "seed", "partitioning_scheme"],
        sort=False,
    )

    for group_key, group_frame in grouped_results:
        scenario_name, simulation_seed, partitioning_scheme_name = group_key

        if scenario_name == INTERVENTION_SCENARIO:
            raise ValueError(
                "The intervention scenario must use fixed-window analysis."
            )

        cross_shares = (
            group_frame.sort_values("time_step")["cross_partition_share"]
            .astype(float)
            .tolist()
        )

        if len(cross_shares) < max(checkpoints):
            raise ValueError(
                "Robustness results do not cover the final checkpoint."
            )

        running_sum = 0.0

        for step_count, cross_share in enumerate(cross_shares, start=1):
            running_sum += cross_share

            if step_count in checkpoint_set:
                checkpoint_rows.append({
                    "scenario": scenario_name,
                    "seed": simulation_seed,
                    "partitioning_scheme": partitioning_scheme_name,
                    "checkpoint": step_count,
                    "cumulative_mean_cross_partition_share": (
                        running_sum / step_count
                    ),
                })

            if step_count >= ROBUSTNESS_TIME_STEPS:
                break

    return pd.DataFrame(checkpoint_rows)


def summarise_robustness_checkpoints(
    robustness_by_run: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise non-intervention checkpoint estimates across seeds."""
    checkpoint_summary = (
        robustness_by_run.groupby(
            ["scenario", "partitioning_scheme", "checkpoint"],
            as_index=False,
        )
        .agg(
            cumulative_mean_cross_partition_share_mean=(
                "cumulative_mean_cross_partition_share",
                "mean",
            )
        )
    )
    checkpoint_summary["partitioning_scheme_rank"] = (
        checkpoint_summary.groupby(["scenario", "checkpoint"])[
            "cumulative_mean_cross_partition_share_mean"
        ]
        .rank(method="dense", ascending=True)
        .astype(int)
    )

    return checkpoint_summary


def calculate_robustness_change_summary(
    robustness_by_run: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate mean absolute changes between successive checkpoints."""
    sort_columns = ["scenario", "seed", "partitioning_scheme", "checkpoint"]
    group_columns = ["scenario", "seed", "partitioning_scheme"]
    change_rows = robustness_by_run.sort_values(sort_columns).copy()
    grouped_changes = change_rows.groupby(group_columns, sort=False)

    change_rows["from_checkpoint"] = grouped_changes["checkpoint"].shift(1)
    change_rows["absolute_change"] = grouped_changes[
        "cumulative_mean_cross_partition_share"
    ].diff().abs()
    change_rows = change_rows.dropna(
        subset=["from_checkpoint", "absolute_change"]
    ).copy()
    change_rows["from_checkpoint"] = change_rows["from_checkpoint"].astype(int)
    change_rows["to_checkpoint"] = change_rows["checkpoint"].astype(int)

    return (
        change_rows.groupby(
            ["scenario", "partitioning_scheme", "from_checkpoint", "to_checkpoint"],
            as_index=False,
        )
        .agg(absolute_change_mean=("absolute_change", "mean"))
    )


def assign_intervention_window(time_step: int) -> str | None:
    """Return the fixed intervention window containing one timestep."""
    for window_name, (window_start, window_end) in ROBUSTNESS_INTERVENTION_WINDOWS.items():
        if window_start <= time_step < window_end:
            return window_name

    return None


def calculate_fixed_window_values(
    partitioning_scheme_results: pd.DataFrame,
    behaviour_results: pd.DataFrame,
    behaviour_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate configured fixed-window values for one scenario and seed."""
    partitioning_scheme_data = partitioning_scheme_results.copy()
    partitioning_scheme_data["window"] = partitioning_scheme_data[
        "time_step"
    ].map(assign_intervention_window)
    partitioning_scheme_data = partitioning_scheme_data.dropna(subset=["window"])
    partitioning_scheme_by_run = (
        partitioning_scheme_data.groupby(
            ["scenario", "seed", "partitioning_scheme", "window"],
            as_index=False,
        )["cross_partition_share"]
        .mean()
    )

    missing_behaviour_columns = set(behaviour_columns).difference(behaviour_results.columns)
    if missing_behaviour_columns:
        raise ValueError(
            "Fixed-window behaviour input is missing: "
            f"{sorted(missing_behaviour_columns)}"
        )

    behaviour_data = behaviour_results.copy()
    behaviour_data["window"] = behaviour_data["time_step"].map(assign_intervention_window)
    behaviour_data = behaviour_data.dropna(subset=["window"])
    behaviour_by_run = (
        behaviour_data.groupby(
            ["scenario", "seed", "window"],
            as_index=False,
        )[behaviour_columns]
        .mean()
    )

    expected_partitioning_scheme_rows = (
        len(PARTITIONING_SCHEMES) * len(ROBUSTNESS_INTERVENTION_WINDOWS)
    )

    if len(partitioning_scheme_by_run) != expected_partitioning_scheme_rows:
        raise ValueError(
            "Fixed-window output does not contain every partitioning-scheme/window pair."
        )
    if len(behaviour_by_run) != len(ROBUSTNESS_INTERVENTION_WINDOWS):
        raise ValueError(
            "Fixed-window output does not contain every behaviour window."
        )

    return partitioning_scheme_by_run, behaviour_by_run


def calculate_intervention_window_values(
    partitioning_scheme_results: pd.DataFrame,
    behaviour_results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate fixed-window intervention values for one repeated run."""
    intervention_partitioning_scheme = partitioning_scheme_results.loc[
        partitioning_scheme_results["scenario"] == INTERVENTION_SCENARIO
    ]
    intervention_behaviour = behaviour_results.loc[
        behaviour_results["scenario"] == INTERVENTION_SCENARIO
    ]
    return calculate_fixed_window_values(
        intervention_partitioning_scheme,
        intervention_behaviour,
        INTERVENTION_BEHAVIOUR_COLUMNS,
    )


def calculate_baseline_window_values(
    partitioning_scheme_results: pd.DataFrame,
    behaviour_results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate matched local high-persistence counterfactual values in the same windows."""
    baseline_partitioning_scheme = partitioning_scheme_results.loc[
        partitioning_scheme_results["scenario"] == BASELINE_SCENARIO
    ]
    baseline_behaviour = behaviour_results.loc[
        behaviour_results["scenario"] == BASELINE_SCENARIO
    ]
    return calculate_fixed_window_values(
        baseline_partitioning_scheme,
        baseline_behaviour,
        COUNTERFACTUAL_BEHAVIOUR_METRICS,
    )


def summarise_intervention_windows(
    partitioning_scheme_by_run: pd.DataFrame,
    behaviour_by_run: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarise fixed-window intervention values across repeated seeds."""
    partitioning_scheme_summary = (
        partitioning_scheme_by_run.groupby(
            ["scenario", "partitioning_scheme", "window"],
            as_index=False,
        )
        .agg(cross_partition_share_mean=("cross_partition_share", "mean"))
    )
    partitioning_scheme_summary["partitioning_scheme_rank"] = (
        partitioning_scheme_summary.groupby(["scenario", "window"])[
            "cross_partition_share_mean"
        ]
        .rank(method="dense", ascending=True)
        .astype(int)
    )

    aggregations = {
        f"{metric_name}_mean": (metric_name, "mean")
        for metric_name in INTERVENTION_BEHAVIOUR_COLUMNS
    }
    behaviour_summary = (
        behaviour_by_run.groupby(["scenario", "window"], as_index=False)
        .agg(**aggregations)
    )

    return partitioning_scheme_summary, behaviour_summary


def build_counterfactual_comparison_summary(
    baseline_partitioning_scheme_by_run: pd.DataFrame,
    baseline_behaviour_by_run: pd.DataFrame,
    intervention_partitioning_scheme_by_run: pd.DataFrame,
    intervention_behaviour_by_run: pd.DataFrame,
) -> pd.DataFrame:
    """Compare the disruption with the matched local high-persistence run by seed and window."""
    rows: list[ResultRow] = []

    baseline_partitioning_scheme = baseline_partitioning_scheme_by_run.rename(
        columns={"cross_partition_share": "baseline_value"}
    )[["seed", "partitioning_scheme", "window", "baseline_value"]]
    intervention_partitioning_scheme = intervention_partitioning_scheme_by_run.rename(
        columns={"cross_partition_share": "intervention_value"}
    )[["seed", "partitioning_scheme", "window", "intervention_value"]]
    paired_partitioning_scheme = baseline_partitioning_scheme.merge(
        intervention_partitioning_scheme,
        on=["seed", "partitioning_scheme", "window"],
        validate="one_to_one",
    )

    for (window_name, partitioning_scheme_name), group_frame in paired_partitioning_scheme.groupby(
        ["window", "partitioning_scheme"],
        sort=False,
    ):
        differences = (
            group_frame["intervention_value"].astype(float)
            - group_frame["baseline_value"].astype(float)
        )
        rows.append({
            "window": window_name,
            "metric_category": "partitioning_scheme_indicator",
            "partitioning_scheme": partitioning_scheme_name,
            "metric": "cross_partition_share",
            "baseline_mean": float(group_frame["baseline_value"].mean()),
            "intervention_mean": float(group_frame["intervention_value"].mean()),
            "mean_paired_difference": float(differences.mean()),
            "paired_difference_std": float(differences.std()),
            **_difference_counts(differences),
        })

    baseline_behaviour_long = baseline_behaviour_by_run.melt(
        id_vars=["seed", "window"],
        value_vars=COUNTERFACTUAL_BEHAVIOUR_METRICS,
        var_name="metric",
        value_name="baseline_value",
    )
    intervention_behaviour_long = intervention_behaviour_by_run.melt(
        id_vars=["seed", "window"],
        value_vars=COUNTERFACTUAL_BEHAVIOUR_METRICS,
        var_name="metric",
        value_name="intervention_value",
    )
    paired_behaviour = baseline_behaviour_long.merge(
        intervention_behaviour_long,
        on=["seed", "window", "metric"],
        validate="one_to_one",
    )

    for (window_name, metric_name), group_frame in paired_behaviour.groupby(
        ["window", "metric"],
        sort=False,
    ):
        differences = (
            group_frame["intervention_value"].astype(float)
            - group_frame["baseline_value"].astype(float)
        )
        rows.append({
            "window": window_name,
            "metric_category": "scenario_check",
            "partitioning_scheme": "not_applicable",
            "metric": metric_name,
            "baseline_mean": float(group_frame["baseline_value"].mean()),
            "intervention_mean": float(group_frame["intervention_value"].mean()),
            "mean_paired_difference": float(differences.mean()),
            "paired_difference_std": float(differences.std()),
            **_difference_counts(differences),
        })

    output = pd.DataFrame(rows)
    output["baseline_scenario"] = BASELINE_SCENARIO
    output["intervention_scenario"] = INTERVENTION_SCENARIO
    return output


def build_intervention_seed_consistency(
    behaviour_by_run: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise whether the intervention mechanism recurs across seeds."""
    metric_definitions = (
        (
            "disrupted_country_supplier_share",
            "disrupted_country_supplier_share",
            "decrease",
        ),
        (
            "disrupted_country_buyer_foreign_supplier_share",
            "disrupted_country_buyer_foreign_supplier_share",
            "increase",
        ),
        (
            "domestic_transaction_share",
            "domestic_transaction_share",
            "decrease",
        ),
    )
    consistency_rows: list[ResultRow] = []

    for metric_name, column_name, expected_direction in metric_definitions:
        wide_values = behaviour_by_run.pivot(
            index="seed",
            columns="window",
            values=column_name,
        )
        changes = (
            wide_values["immediate_post_disruption"]
            - wide_values["pre_disruption"]
        )
        direction_passes = (
            changes > 0
            if expected_direction == "increase"
            else changes < 0
        )
        aggregate_passed = (
            float(changes.mean()) > 0
            if expected_direction == "increase"
            else float(changes.mean()) < 0
        )

        consistency_rows.append({
            "metric": metric_name,
            "expected_direction": expected_direction,
            "seed_change_std": float(changes.std()),
            "runs_in_expected_direction": int(direction_passes.sum()),
            "total_runs": int(len(direction_passes)),
            "share_in_expected_direction": float(direction_passes.mean()),
            "aggregate_direction_passed": aggregate_passed,
        })

    consistency_summary = pd.DataFrame(consistency_rows)

    if not bool(consistency_summary["aggregate_direction_passed"].all()):
        failed_metrics = consistency_summary.loc[
            ~consistency_summary["aggregate_direction_passed"],
            "metric",
        ].tolist()
        raise RuntimeError(
            "The regional supply disruption did not produce the intended "
            f"average mechanism direction for: {failed_metrics}."
        )

    return consistency_summary


def build_horizon_robustness_diagnostics(
    non_intervention_comparison: pd.DataFrame,
    intervention_comparison: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise stable horizons and the intervention-induced rank change."""
    diagnostic_rows: list[ResultRow] = []
    checkpoint_rank_columns = [
        f"rank_at_{checkpoint}" for checkpoint in ROBUSTNESS_CHECKPOINTS
    ]
    checkpoint_change_columns = [
        f"absolute_change_{earlier}_to_{later}"
        for earlier, later in zip(
            ROBUSTNESS_CHECKPOINTS,
            ROBUSTNESS_CHECKPOINTS[1:],
        )
    ]

    for scenario_name, scenario_frame in non_intervention_comparison.groupby(
        "scenario"
    ):
        late_order_stable = bool(
            scenario_frame[checkpoint_rank_columns].nunique(axis=1).eq(1).all()
        )
        maximum_change = float(
            scenario_frame[checkpoint_change_columns].max().max()
        )
        diagnostic_rows.append({
            "scenario": scenario_name,
            "comparison_design": "cumulative_checkpoint_means",
            "maximum_late_mean_absolute_change": maximum_change,
            "pre_to_post_partitioning_scheme_ranking_changed": None,
            "late_partitioning_scheme_ranking_stable": late_order_stable,
        })

    pre_ranks = intervention_comparison.set_index("partitioning_scheme")[
        "rank_pre_disruption"
    ]
    immediate_post_ranks = intervention_comparison.set_index("partitioning_scheme")[
        "rank_immediate_post_disruption"
    ]
    pre_to_post_order_changed = not pre_ranks.equals(immediate_post_ranks)

    post_rank_columns = [
        "rank_immediate_post_disruption",
        "rank_main_horizon_late",
        "rank_extended_horizon_late",
        "rank_final_horizon_late",
    ]
    post_order_stable = bool(
        intervention_comparison[post_rank_columns].nunique(axis=1).eq(1).all()
    )
    intervention_change_columns = [
        "absolute_change_main_to_extended",
        "absolute_change_extended_to_final",
        "absolute_change_main_to_final",
    ]
    maximum_late_change = float(
        intervention_comparison[intervention_change_columns].max().max()
    )
    diagnostic_rows.append({
        "scenario": INTERVENTION_SCENARIO,
        "comparison_design": "equal_length_fixed_windows",
        "maximum_late_mean_absolute_change": maximum_late_change,
        "pre_to_post_partitioning_scheme_ranking_changed": pre_to_post_order_changed,
        "late_partitioning_scheme_ranking_stable": post_order_stable,
    })

    return pd.DataFrame(diagnostic_rows)


COUNTERFACTUAL_PARTITIONING_SCHEME_COLUMNS = [
    "seed",
    "time_step",
    "partitioning_scheme",
    "cross_partition_share",
    "boundary_nodes",
    "binary_boundary_node_share",
    "material_boundary_node_share_10pct",
    "mean_node_cross_share",
    "step_to_step_cross_share_change",
    "cross_partition_edge_retention_share",
]

COUNTERFACTUAL_BEHAVIOUR_COLUMNS = [
    "seed",
    "time_step",
    "domestic_transaction_share",
    "same_industry_transaction_share",
    "previous_supplier_retention_share",
    "previous_supplier_eligibility_share",
    "active_dependency_edges",
    "edge_retention_share",
]


def compare_pre_intervention_results(
    baseline_partitioning_scheme_results: pd.DataFrame,
    baseline_behaviour_results: pd.DataFrame,
    intervention_partitioning_scheme_results: pd.DataFrame,
    intervention_behaviour_results: pd.DataFrame,
) -> bool:
    """Check whether both scenarios are exactly equal before intervention."""
    baseline_partitioning_scheme = (
        baseline_partitioning_scheme_results[COUNTERFACTUAL_PARTITIONING_SCHEME_COLUMNS]
        .sort_values(["seed", "time_step", "partitioning_scheme"])
        .reset_index(drop=True)
    )
    intervention_partitioning_scheme = (
        intervention_partitioning_scheme_results[COUNTERFACTUAL_PARTITIONING_SCHEME_COLUMNS]
        .sort_values(["seed", "time_step", "partitioning_scheme"])
        .reset_index(drop=True)
    )
    baseline_behaviour = (
        baseline_behaviour_results[COUNTERFACTUAL_BEHAVIOUR_COLUMNS]
        .sort_values(["seed", "time_step"])
        .reset_index(drop=True)
    )
    intervention_behaviour = (
        intervention_behaviour_results[COUNTERFACTUAL_BEHAVIOUR_COLUMNS]
        .sort_values(["seed", "time_step"])
        .reset_index(drop=True)
    )

    return (
        baseline_partitioning_scheme.equals(intervention_partitioning_scheme)
        and baseline_behaviour.equals(intervention_behaviour)
    )


def build_intervention_validation_summary(
    partitioning_scheme_by_run: pd.DataFrame,
    behaviour_by_run: pd.DataFrame,
    baseline_partitioning_scheme_by_run: pd.DataFrame,
    baseline_behaviour_by_run: pd.DataFrame,
    counterfactual_checks: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise pairing, mechanism, and partitioning-scheme changes across seeds."""
    group_columns = ["seed", "window"]
    expected_partitioning_scheme_count = len(PARTITIONING_SCHEMES)

    partitioning_scheme_counts = partitioning_scheme_by_run.groupby(
        group_columns
    )["partitioning_scheme"].nunique()

    if (partitioning_scheme_counts != expected_partitioning_scheme_count).any():
        raise RuntimeError(
            "At least one intervention seed-window combination does not contain "
            "all configured partitioning schemes."
        )

    unique_share_counts = partitioning_scheme_by_run.groupby(group_columns)[
        "cross_partition_share"
    ].nunique()

    if (unique_share_counts != expected_partitioning_scheme_count).any():
        raise RuntimeError(
            "Equal cross-partition shares were found for at least one "
            "intervention seed-window combination. A unique partitioning_scheme order "
            "cannot be validated."
        )

    ordered_partitioning_schemes = (
        partitioning_scheme_by_run.sort_values(
            ["seed", "window", "cross_partition_share", "partitioning_scheme"]
        )
        .groupby(["seed", "window"])["partitioning_scheme"]
        .agg(tuple)
        .unstack("window")
    )

    required_windows = list(ROBUSTNESS_INTERVENTION_WINDOWS)
    missing_windows = set(required_windows).difference(ordered_partitioning_schemes.columns)

    if missing_windows:
        raise ValueError(
            "Intervention validation is missing windows: "
            f"{sorted(missing_windows)}"
        )

    counterfactual_by_seed = counterfactual_checks.set_index("seed")[
        "exact_pre_intervention_match"
    ].reindex(ordered_partitioning_schemes.index)

    if counterfactual_by_seed.isna().any():
        raise ValueError(
            "Counterfactual validation does not contain every intervention seed."
        )

    post_windows = [
        "immediate_post_disruption",
        "main_horizon_late",
        "extended_horizon_late",
        "final_horizon_late",
    ]

    baseline_partitioning_scheme = baseline_partitioning_scheme_by_run.rename(
        columns={"cross_partition_share": "baseline_share"}
    )
    intervention_partitioning_scheme = partitioning_scheme_by_run.rename(
        columns={"cross_partition_share": "intervention_share"}
    )
    partitioning_scheme_pairs = baseline_partitioning_scheme.merge(
        intervention_partitioning_scheme,
        on=["seed", "partitioning_scheme", "window"],
        validate="one_to_one",
    )

    country_pairs = partitioning_scheme_pairs.loc[
        (partitioning_scheme_pairs["partitioning_scheme"] == "country_based")
        & (partitioning_scheme_pairs["window"].isin(post_windows))
    ]
    country_increase_by_seed = pd.Series({
        seed: all(
            float(intervention_share) > float(baseline_share)
            for intervention_share, baseline_share in zip(
                frame["intervention_share"],
                frame["baseline_share"],
            )
        )
        for seed, frame in country_pairs.groupby("seed", sort=True)
    })

    industry_pairs = partitioning_scheme_pairs.loc[
        partitioning_scheme_pairs["partitioning_scheme"] == "industry_based"
    ]
    industry_equal_by_seed = pd.Series({
        seed: bool(
            all(
                math.isclose(a, b, abs_tol=1e-12)
                for a, b in zip(
                    frame["intervention_share"].astype(float),
                    frame["baseline_share"].astype(float),
                )
            )
        )
        for seed, frame in industry_pairs.groupby("seed", sort=True)
    })

    baseline_behaviour = baseline_behaviour_by_run.rename(
        columns={
            "same_industry_transaction_share": "baseline_same_industry_share"
        }
    )
    intervention_behaviour = behaviour_by_run.rename(
        columns={
            "same_industry_transaction_share": "intervention_same_industry_share"
        }
    )
    behaviour_pairs = baseline_behaviour.merge(
        intervention_behaviour,
        on=["seed", "window"],
        validate="one_to_one",
    )
    demand_equal_by_seed = pd.Series({
        seed: bool(
            all(
                math.isclose(a, b, abs_tol=1e-12)
                for a, b in zip(
                    frame["intervention_same_industry_share"].astype(float),
                    frame["baseline_same_industry_share"].astype(float),
                )
            )
        )
        for seed, frame in behaviour_pairs.groupby("seed", sort=True)
    })

    post_behaviour = behaviour_by_run.loc[
        behaviour_by_run["window"].isin(post_windows)
    ]
    disrupted_supply_zero_by_seed = pd.Series({
        seed: bool(
            (frame["disrupted_country_supplier_share"].abs() <= 1e-12).all()
        )
        for seed, frame in post_behaviour.groupby("seed", sort=True)
    })
    disrupted_buyers_foreign_by_seed = pd.Series({
        seed: bool(
            (
                (frame["disrupted_country_buyer_foreign_supplier_share"] - 1.0)
                .abs()
                <= 1e-12
            ).all()
        )
        for seed, frame in post_behaviour.groupby("seed", sort=True)
    })

    check_results = {
        "exact_pre_intervention_match_to_local_high_persistence": (
            counterfactual_by_seed.astype(bool)
        ),
        "same_industry_demand_identical_to_counterfactual_all_windows": (
            demand_equal_by_seed.astype(bool)
        ),
        "industry_based_share_identical_to_counterfactual_all_windows": (
            industry_equal_by_seed.astype(bool)
        ),
        "country_based_share_higher_than_counterfactual_all_post_windows": (
            country_increase_by_seed.astype(bool)
        ),
        "disrupted_country_supply_zero_all_post_windows": (
            disrupted_supply_zero_by_seed.astype(bool)
        ),
        "disrupted_country_buyers_source_abroad_all_post_windows": (
            disrupted_buyers_foreign_by_seed.astype(bool)
        ),
        "country_based_ranked_first_pre_disruption": (
            ordered_partitioning_schemes["pre_disruption"].map(
                lambda ranking: ranking[0] == "country_based"
            )
        ),
        "industry_based_ranked_first_immediate_post_disruption": (
            ordered_partitioning_schemes["immediate_post_disruption"].map(
                lambda ranking: ranking[0] == "industry_based"
            )
        ),
        "industry_based_ranked_first_all_post_disruption_windows": (
            ordered_partitioning_schemes[post_windows].apply(
                lambda row: all(
                    partitioning_scheme_ranking[0] == "industry_based"
                    for partitioning_scheme_ranking in row
                ),
                axis=1,
            )
        ),
        "partitioning_scheme_ranking_changed_pre_to_immediate": (
            ordered_partitioning_schemes["pre_disruption"]
            != ordered_partitioning_schemes["immediate_post_disruption"]
        ),
    }

    validation_rows: list[ResultRow] = []

    for check_name, passed_by_seed in check_results.items():
        passed_by_seed = passed_by_seed.astype(bool)
        total_runs = int(len(passed_by_seed))
        passed_runs = int(passed_by_seed.sum())

        validation_rows.append({
            "check": check_name,
            "passed_runs": passed_runs,
            "total_runs": total_runs,
            "share_passed": passed_runs / total_runs,
            "all_runs_passed": passed_runs == total_runs,
        })

    return pd.DataFrame(validation_rows)
