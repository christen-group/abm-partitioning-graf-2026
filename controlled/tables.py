from __future__ import annotations

import pandas as pd

from .config import (
    PARTITIONING_SCHEMES,
    NON_INTERVENTION_SCENARIOS,
    ROBUSTNESS_INTERVENTION_WINDOWS,
)

ResultRow = dict[str, object]


def build_robustness_comparison_table(
    checkpoint_summary: pd.DataFrame,
    change_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Create one checkpoint table for all non-intervention scenarios."""
    index_columns = ["scenario", "partitioning_scheme"]

    value_table = checkpoint_summary.pivot(
        index=index_columns,
        columns="checkpoint",
        values="cumulative_mean_cross_partition_share_mean",
    )
    value_table.columns = [
        f"mean_at_{int(checkpoint)}" for checkpoint in value_table.columns
    ]

    rank_table = checkpoint_summary.pivot(
        index=index_columns,
        columns="checkpoint",
        values="partitioning_scheme_rank",
    )
    rank_table.columns = [
        f"rank_at_{int(checkpoint)}" for checkpoint in rank_table.columns
    ]

    change_table = change_summary.copy()
    change_table["period"] = (
        "absolute_change_"
        + change_table["from_checkpoint"].astype(int).astype(str)
        + "_to_"
        + change_table["to_checkpoint"].astype(int).astype(str)
    )
    change_table = change_table.pivot(
        index=index_columns,
        columns="period",
        values="absolute_change_mean",
    )

    desired_index = pd.MultiIndex.from_product(
        [NON_INTERVENTION_SCENARIOS, PARTITIONING_SCHEMES],
        names=index_columns,
    )

    return (
        value_table.join(change_table, how="left")
        .join(rank_table, how="left")
        .reindex(desired_index)
        .reset_index()
    )


def build_intervention_robustness_comparison_table(
    partitioning_scheme_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Create a fixed-window comparison table for the intervention."""
    window_order = list(ROBUSTNESS_INTERVENTION_WINDOWS)

    value_table = (
        partitioning_scheme_summary.pivot(
            index="partitioning_scheme",
            columns="window",
            values="cross_partition_share_mean",
        )
        .reindex(index=PARTITIONING_SCHEMES, columns=window_order)
    )
    value_table.columns = [
        f"mean_{window_name}" for window_name in value_table.columns
    ]

    rank_table = (
        partitioning_scheme_summary.pivot(
            index="partitioning_scheme",
            columns="window",
            values="partitioning_scheme_rank",
        )
        .reindex(index=PARTITIONING_SCHEMES, columns=window_order)
    )
    rank_table.columns = [
        f"rank_{window_name}" for window_name in rank_table.columns
    ]

    comparison_table = value_table.join(rank_table, how="left")
    change_pairs = {
        "absolute_change_pre_to_immediate": (
            "mean_pre_disruption",
            "mean_immediate_post_disruption",
        ),
        "absolute_change_main_to_extended": (
            "mean_main_horizon_late",
            "mean_extended_horizon_late",
        ),
        "absolute_change_extended_to_final": (
            "mean_extended_horizon_late",
            "mean_final_horizon_late",
        ),
        "absolute_change_main_to_final": (
            "mean_main_horizon_late",
            "mean_final_horizon_late",
        ),
    }

    for result_column, (earlier_column, later_column) in change_pairs.items():
        comparison_table[result_column] = (
            comparison_table[later_column] - comparison_table[earlier_column]
        ).abs()

    return comparison_table.reset_index()


def build_intervention_mechanism_comparison_table(
    behaviour_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Create a fixed-window table for the supply-disruption mechanism."""
    window_order = list(ROBUSTNESS_INTERVENTION_WINDOWS)
    metric_columns = {
        "disrupted_country_supplier_share": (
            "disrupted_country_supplier_share_mean"
        ),
        "disrupted_country_buyer_foreign_supplier_share": (
            "disrupted_country_buyer_foreign_supplier_share_mean"
        ),
        "domestic_transaction_share": "domestic_transaction_share_mean",
        "same_industry_transaction_share": (
            "same_industry_transaction_share_mean"
        ),
        "previous_supplier_retention_share": (
            "previous_supplier_retention_share_mean"
        ),
        "previous_supplier_eligibility_share": (
            "previous_supplier_eligibility_share_mean"
        ),
        "active_dependency_edges": "active_dependency_edges_mean",
        "edge_retention_share": "edge_retention_share_mean",
    }

    indexed_summary = behaviour_summary.set_index("window")
    table_rows: list[ResultRow] = []

    for metric_name, field_name in metric_columns.items():
        table_row: ResultRow = {"metric": metric_name}

        for window_name in window_order:
            table_row[window_name] = float(
                indexed_summary.loc[window_name, field_name]
            )

        table_row["change_pre_to_immediate"] = (
            float(table_row["immediate_post_disruption"])
            - float(table_row["pre_disruption"])
        )
        table_row["change_main_to_final"] = (
            float(table_row["final_horizon_late"])
            - float(table_row["main_horizon_late"])
        )
        table_rows.append(table_row)

    return pd.DataFrame(table_rows)


def combine_intervention_mechanism_and_consistency(
    mechanism_summary: pd.DataFrame,
    consistency_summary: pd.DataFrame,
) -> pd.DataFrame:
    """Add repeated-seed consistency evidence to the mechanism table."""
    consistency_columns = [
        "metric",
        "expected_direction",
        "seed_change_std",
        "runs_in_expected_direction",
        "total_runs",
        "share_in_expected_direction",
        "aggregate_direction_passed",
    ]

    return mechanism_summary.merge(
        consistency_summary[consistency_columns],
        on="metric",
        how="left",
    )
