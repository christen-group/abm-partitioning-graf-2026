from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import FIGURE_FOLDER, TABLE_FOLDER


def clear_previous_outputs() -> None:
    """Remove CSV and PNG files created by earlier prototype runs."""
    output_specs = (
        (Path(TABLE_FOLDER), {".csv"}),
        (Path(FIGURE_FOLDER), {".png"}),
    )

    for output_folder, allowed_suffixes in output_specs:
        if not output_folder.is_dir():
            continue

        for output_path in output_folder.iterdir():
            if output_path.is_file() and output_path.suffix.lower() in allowed_suffixes:
                output_path.unlink()


def save_outputs(
    scenario_configuration_table: pd.DataFrame,
    scenario_check_summary: pd.DataFrame,
    average_results_summary: pd.DataFrame,
    factorial_contrast_summary: pd.DataFrame,
    robustness_comparison_table: pd.DataFrame,
    intervention_robustness_comparison_table: pd.DataFrame,
    intervention_mechanism_summary: pd.DataFrame,
    intervention_counterfactual_summary: pd.DataFrame,
    intervention_validation_summary: pd.DataFrame,
) -> None:
    """Save design, aggregate, contrast, robustness, and validation tables."""
    table_folder = Path(TABLE_FOLDER)
    table_folder.mkdir(parents=True, exist_ok=True)

    output_tables = {
        "scenario_configurations.csv": scenario_configuration_table,
        "scenario_checks_summary.csv": scenario_check_summary,
        "partitioning_scheme_results_summary.csv": average_results_summary,
        "factorial_contrasts_summary.csv": factorial_contrast_summary,
        "non_intervention_horizon_robustness.csv": robustness_comparison_table,
        "regional_supply_disruption_robustness.csv": (
            intervention_robustness_comparison_table
        ),
        "regional_supply_disruption_mechanism_summary.csv": (
            intervention_mechanism_summary
        ),
        "regional_supply_disruption_counterfactual.csv": (
            intervention_counterfactual_summary
        ),
        "regional_supply_disruption_validation.csv": (
            intervention_validation_summary
        ),
    }

    for output_name, output_frame in output_tables.items():
        output_frame.to_csv(table_folder / output_name, index=False)
