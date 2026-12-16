from __future__ import annotations

import time

import pandas as pd

from .config import (
    BASELINE_SCENARIO,
    DISRUPTION_START,
    EXECUTION_ORDER,
    INTERVENTION_SCENARIO,
    OUTPUT_FOLDER,
    ROBUSTNESS_TIME_STEPS,
    SCENARIO_LABELS,
    SEEDS,
    TIME_STEPS,
    validate_configuration,
)
from .figures import create_figures
from .outputs import clear_previous_outputs, save_outputs
from .simulation import simulate_run
from .summaries import (
    build_counterfactual_comparison_summary,
    build_horizon_robustness_diagnostics,
    build_intervention_seed_consistency,
    build_intervention_validation_summary,
    build_scenario_configuration_table,
    calculate_average_results_summary,
    calculate_baseline_window_values,
    calculate_factorial_contrast_summary,
    calculate_intervention_window_values,
    calculate_robustness_change_summary,
    calculate_robustness_checkpoint_values,
    calculate_run_average_results,
    calculate_scenario_check_summary,
    compare_pre_intervention_results,
    summarise_intervention_windows,
    summarise_robustness_checkpoints,
)
from .tables import (
    build_intervention_mechanism_comparison_table,
    build_intervention_robustness_comparison_table,
    build_robustness_comparison_table,
    combine_intervention_mechanism_and_consistency,
)


def _print_dataframe(title: str, data_frame: pd.DataFrame, decimals: int) -> None:
    """Print one labelled DataFrame with consistent formatting."""
    print(f"\n{title}")
    print(data_frame.round(decimals).to_string(index=False))


def run_controlled_experiment() -> None:
    """
    Run the controlled factorial experiment and paired supply disruption.

    Four non-intervention scenarios form a 2 x 2 design separating structural
    interaction locality from supplier persistence. Seed-paired contrasts isolate each factor.
    The intervention is paired with local high-persistence condition, validated for exact
    pre-intervention equality, and compared with the simultaneous no-disruption
    counterfactual in fixed windows.
    """
    validate_configuration()
    start_time = time.perf_counter()
    clear_previous_outputs()

    run_check_rows: list[dict[str, object]] = []
    run_average_frames: list[pd.DataFrame] = []
    robustness_frames: list[pd.DataFrame] = []
    baseline_window_partitioning_scheme_frames: list[pd.DataFrame] = []
    baseline_window_behaviour_frames: list[pd.DataFrame] = []
    intervention_partitioning_scheme_frames: list[pd.DataFrame] = []
    intervention_behaviour_frames: list[pd.DataFrame] = []
    intervention_time_series_frames: list[pd.DataFrame] = []
    counterfactual_check_rows: list[dict[str, object]] = []

    baseline_pre_intervention_results: dict[
        int,
        tuple[pd.DataFrame, pd.DataFrame],
    ] = {}

    total_runs = len(EXECUTION_ORDER) * len(SEEDS)
    figure_columns = [
        "time_step",
        "seed",
        "partitioning_scheme",
        "cross_partition_share",
    ]

    print(
        f"Running controlled 2 x 2 design and paired intervention: "
        f"{total_runs} runs at {ROBUSTNESS_TIME_STEPS} steps each. "
        f"The first {TIME_STEPS} steps form the main analysis."
    )

    completed_runs = 0

    for scenario_name in EXECUTION_ORDER:
        for simulation_seed in SEEDS:
            completed_runs += 1
            (
                full_partitioning_scheme_results,
                full_behaviour_results,
                run_check,
            ) = simulate_run(
                scenario_name,
                simulation_seed,
                time_steps=ROBUSTNESS_TIME_STEPS,
                summary_time_steps=TIME_STEPS,
            )

            main_partitioning_scheme_results = full_partitioning_scheme_results.loc[
                full_partitioning_scheme_results["time_step"] < TIME_STEPS
            ]

            if scenario_name == BASELINE_SCENARIO:
                baseline_pre_intervention_results[simulation_seed] = (
                    full_partitioning_scheme_results.loc[
                        full_partitioning_scheme_results["time_step"] < DISRUPTION_START
                    ].copy(),
                    full_behaviour_results.loc[
                        full_behaviour_results["time_step"] < DISRUPTION_START
                    ].copy(),
                )
                baseline_partitioning_scheme_windows, baseline_behaviour_windows = (
                    calculate_baseline_window_values(
                        full_partitioning_scheme_results,
                        full_behaviour_results,
                    )
                )
                baseline_window_partitioning_scheme_frames.append(
                    baseline_partitioning_scheme_windows
                )
                baseline_window_behaviour_frames.append(baseline_behaviour_windows)

            if scenario_name == INTERVENTION_SCENARIO:
                try:
                    baseline_partitioning_scheme, baseline_behaviour = (
                        baseline_pre_intervention_results[simulation_seed]
                    )
                except KeyError as exc:
                    raise RuntimeError(
                        "Local high-persistence condition baseline results must be available "
                        "before the intervention run is validated."
                    ) from exc

                intervention_pre_partitioning_scheme = full_partitioning_scheme_results.loc[
                    full_partitioning_scheme_results["time_step"] < DISRUPTION_START
                ]
                intervention_pre_behaviour = full_behaviour_results.loc[
                    full_behaviour_results["time_step"] < DISRUPTION_START
                ]
                exact_pre_intervention_match = compare_pre_intervention_results(
                    baseline_partitioning_scheme,
                    baseline_behaviour,
                    intervention_pre_partitioning_scheme,
                    intervention_pre_behaviour,
                )

                if not exact_pre_intervention_match:
                    raise RuntimeError(
                        "The regional supply-disruption scenario differs from "
                        "local high-persistence condition before the intervention for seed "
                        f"{simulation_seed}."
                    )

                counterfactual_check_rows.append({
                    "seed": simulation_seed,
                    "exact_pre_intervention_match": exact_pre_intervention_match,
                })
                intervention_time_series_frames.append(
                    main_partitioning_scheme_results[figure_columns].copy()
                )

                intervention_partitioning_scheme_by_run, intervention_behaviour_by_run = (
                    calculate_intervention_window_values(
                        full_partitioning_scheme_results,
                        full_behaviour_results,
                    )
                )

                intervention_partitioning_scheme_frames.append(
                    intervention_partitioning_scheme_by_run
                )
                intervention_behaviour_frames.append(intervention_behaviour_by_run)
            else:
                run_check_rows.append(run_check)
                run_average_frames.append(
                    calculate_run_average_results(main_partitioning_scheme_results)
                )
                robustness_frames.append(
                    calculate_robustness_checkpoint_values(full_partitioning_scheme_results)
                )

            print(
                f"Completed run {completed_runs:>3}/{total_runs}: "
                f"{SCENARIO_LABELS[scenario_name]}, seed {simulation_seed}",
                flush=True,
            )

            del (
                full_partitioning_scheme_results,
                full_behaviour_results,
                main_partitioning_scheme_results,
            )

    run_checks = pd.DataFrame(run_check_rows)
    scenario_configuration_table = build_scenario_configuration_table()
    scenario_check_summary = calculate_scenario_check_summary(run_checks)
    run_average_results = pd.concat(run_average_frames, ignore_index=True)
    average_results_summary = calculate_average_results_summary(
        run_average_results
    )
    factorial_contrast_summary = calculate_factorial_contrast_summary(
        run_average_results,
        run_checks,
    )

    intervention_time_series = pd.concat(
        intervention_time_series_frames,
        ignore_index=True,
    )
    robustness_by_run = pd.concat(robustness_frames, ignore_index=True)
    robustness_checkpoint_summary = summarise_robustness_checkpoints(
        robustness_by_run
    )
    robustness_change_summary = calculate_robustness_change_summary(
        robustness_by_run
    )
    robustness_comparison_table = build_robustness_comparison_table(
        robustness_checkpoint_summary,
        robustness_change_summary,
    )

    baseline_partitioning_scheme_by_run = pd.concat(
        baseline_window_partitioning_scheme_frames,
        ignore_index=True,
    )
    baseline_behaviour_by_run = pd.concat(
        baseline_window_behaviour_frames,
        ignore_index=True,
    )
    intervention_partitioning_scheme_by_run = pd.concat(
        intervention_partitioning_scheme_frames,
        ignore_index=True,
    )
    intervention_behaviour_by_run = pd.concat(
        intervention_behaviour_frames,
        ignore_index=True,
    )

    intervention_partitioning_scheme_summary, intervention_behaviour_summary = (
        summarise_intervention_windows(
            intervention_partitioning_scheme_by_run,
            intervention_behaviour_by_run,
        )
    )

    intervention_robustness_table = (
        build_intervention_robustness_comparison_table(
            intervention_partitioning_scheme_summary
        )
    )
    intervention_mechanism_table = (
        build_intervention_mechanism_comparison_table(
            intervention_behaviour_summary
        )
    )
    intervention_seed_consistency = build_intervention_seed_consistency(
        intervention_behaviour_by_run
    )
    intervention_mechanism_summary = (
        combine_intervention_mechanism_and_consistency(
            intervention_mechanism_table,
            intervention_seed_consistency,
        )
    )
    intervention_counterfactual_summary = (
        build_counterfactual_comparison_summary(
            baseline_partitioning_scheme_by_run,
            baseline_behaviour_by_run,
            intervention_partitioning_scheme_by_run,
            intervention_behaviour_by_run,
        )
    )
    intervention_validation_summary = build_intervention_validation_summary(
        intervention_partitioning_scheme_by_run,
        intervention_behaviour_by_run,
        baseline_partitioning_scheme_by_run,
        baseline_behaviour_by_run,
        pd.DataFrame(counterfactual_check_rows),
    )
    horizon_diagnostics = build_horizon_robustness_diagnostics(
        robustness_comparison_table,
        intervention_robustness_table,
    )

    save_outputs(
        scenario_configuration_table,
        scenario_check_summary,
        average_results_summary,
        factorial_contrast_summary,
        robustness_comparison_table,
        intervention_robustness_table,
        intervention_mechanism_summary,
        intervention_counterfactual_summary,
        intervention_validation_summary,
    )
    create_figures(
        run_average_results,
        intervention_time_series,
    )

    elapsed_time = time.perf_counter() - start_time

    print("\nPrototype finished.")
    print(f"Elapsed time: {elapsed_time:.1f} seconds")
    print(f"Output folder: {OUTPUT_FOLDER}")

    check_columns = [
        "scenario",
        "interaction_locality",
        "supplier_persistence_level",
        "domestic_transaction_share_mean",
        "same_industry_transaction_share_mean",
        "previous_supplier_retention_share_mean",
        "previous_supplier_eligibility_share_mean",
        "average_active_dependency_edges_mean",
        "average_active_dependency_edge_share_mean",
        "average_edge_retention_share_mean",
    ]

    _print_dataframe(
        "Factorial scenario checks across repeated seeds:",
        scenario_check_summary[check_columns],
        3,
    )

    cross_share_summary = (
        run_average_results.groupby(["scenario", "partitioning_scheme"])[
            "cross_partition_share"
        ]
        .agg(["mean", "std"])
        .reset_index()
    )

    _print_dataframe(
        "Factorial cross-partition shares across repeated seeds:",
        cross_share_summary,
        3,
    )

    key_contrasts = factorial_contrast_summary.loc[
        (
            (factorial_contrast_summary["metric"] == "cross_partition_share")
            & (factorial_contrast_summary["partitioning_scheme"].isin([
                "country_based",
                "industry_based",
            ]))
        )
        | (
            (factorial_contrast_summary["metric"].isin([
                "previous_supplier_retention_share",
                "average_active_dependency_edge_share",
                "average_edge_retention_share",
            ]))
            & (factorial_contrast_summary["partitioning_scheme"] == "not_applicable")
        )
    ]
    _print_dataframe(
        "Selected seed-paired factorial contrasts:",
        key_contrasts[[
            "contrast",
            "partitioning_scheme",
            "metric",
            "reference_mean",
            "comparison_mean",
            "mean_paired_difference",
            "paired_difference_std",
        ]],
        4,
    )
    _print_dataframe(
        "Regional supply disruption fixed-window comparison:",
        intervention_robustness_table,
        5,
    )
    _print_dataframe(
        "Regional supply disruption validation across seeds:",
        intervention_validation_summary,
        5,
    )
    _print_dataframe(
        "Horizon and intervention diagnostics:",
        horizon_diagnostics,
        5,
    )

    print(
        "\nSaved nine summary CSV files and two figures. "
        "Intermediate and transaction-level files are not written."
    )
