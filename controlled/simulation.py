from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from .config import (
    DISRUPTION_COUNTRY,
    INTERVENTION_SCENARIO,
    MAX_DIRECTED_DEPENDENCY_EDGES,
    PARTITIONING_SCHEMES,
    SCENARIOS,
    TIME_STEPS,
)
from .indicators import calculate_retention_share, evaluate_partitioning_scheme
from .matching import (
    calculate_seller_prices,
    choose_seller,
    create_agents,
    create_random_streams,
    draw_demanded_industry,
    select_candidate_sellers,
)

Agent = dict[str, object]
BuyerDemandKey = tuple[str, str]
DependencyEdge = tuple[str, str]
ResultRow = dict[str, object]


def _mean_column(data_frame: pd.DataFrame, column_name: str) -> float:
    """Return the mean of one numeric DataFrame column."""
    return float(data_frame[column_name].mean())


def simulate_run(
    scenario_name: str,
    simulation_seed: int,
    time_steps: int = TIME_STEPS,
    summary_time_steps: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, ResultRow]:
    """
    Execute one scenario and seed while calculating indicators on the fly.

    Mechanism-specific random streams are re-created from the same simulation
    seed for every scenario. Each buyer consumes the same number of demand,
    access, retention, and choice draws in every timestep. This supports paired
    contrasts and prevents one changed mechanism from shifting unrelated random
    sequences.
    """
    summary_time_steps = time_steps if summary_time_steps is None else summary_time_steps

    if not 0 < summary_time_steps <= time_steps:
        raise ValueError("summary_time_steps must be between 1 and time_steps.")

    try:
        scenario_config = SCENARIOS[scenario_name]
    except KeyError as exc:
        raise ValueError(f"Unknown scenario: {scenario_name!r}.") from exc

    is_intervention_scenario = scenario_name == INTERVENTION_SCENARIO
    random_streams = create_random_streams(simulation_seed)

    agent_groups = create_agents(simulation_seed)
    buyers, sellers, sellers_by_industry, sellers_by_country_industry = agent_groups

    previous_suppliers: dict[BuyerDemandKey, Agent] = {}
    previous_active_edges: set[DependencyEdge] | None = None
    previous_cross_shares: dict[str, float | None] = {
        partitioning_scheme_id: None for partitioning_scheme_id in PARTITIONING_SCHEMES
    }
    previous_cross_edges: dict[str, set[DependencyEdge] | None] = {
        partitioning_scheme_id: None
        for partitioning_scheme_id in PARTITIONING_SCHEMES
    }

    partitioning_scheme_rows: list[ResultRow] = []
    behaviour_rows: list[ResultRow] = []

    for time_step in range(time_steps):
        prices = calculate_seller_prices(
            sellers,
            random_streams.price,
        )

        edge_weights: defaultdict[DependencyEdge, int] = defaultdict(int)
        domestic_transactions = 0
        same_industry_transactions = 0
        retention_eligible_transactions = 0
        retained_transactions = 0
        disrupted_country_supplier_transactions = 0
        disrupted_country_buyer_transactions = 0
        disrupted_country_buyer_foreign_transactions = 0

        for buyer_record in buyers:
            # Draws are consumed unconditionally to keep mechanism streams
            # aligned across scenarios and intervention branches.
            same_industry_draw = random_streams.demand_structure.random()
            cross_industry_draw = random_streams.cross_industry_demand.random()
            foreign_access_draw = random_streams.foreign_access.random()
            retention_draw = random_streams.supplier_retention.random()
            selection_draw = random_streams.supplier_choice.random()

            demanded_industry = draw_demanded_industry(
                buyer_record,
                scenario_config,
                same_industry_draw,
                cross_industry_draw,
            )
            candidate_sellers = select_candidate_sellers(
                buyer_record,
                demanded_industry,
                time_step,
                scenario_config,
                sellers_by_industry,
                sellers_by_country_industry,
                foreign_access_draw,
            )
            selected_seller, retention_eligible, retained = choose_seller(
                buyer_record,
                demanded_industry,
                candidate_sellers,
                previous_suppliers,
                scenario_config,
                prices,
                retention_draw,
                selection_draw,
            )

            buyer_demand_key = (str(buyer_record["buyer_id"]), demanded_industry)
            previous_suppliers[buyer_demand_key] = selected_seller

            seller_node = str(selected_seller["node"])
            buyer_node = str(buyer_record["node"])
            dependency_edge = (seller_node, buyer_node)
            edge_weights[dependency_edge] += 1

            seller_country = str(selected_seller["country"])
            buyer_country = str(buyer_record["country"])
            same_country = seller_country == buyer_country
            same_industry = selected_seller["industry"] == buyer_record["industry"]

            domestic_transactions += int(same_country)
            same_industry_transactions += int(same_industry)
            retention_eligible_transactions += int(retention_eligible)
            retained_transactions += int(retained)

            if is_intervention_scenario:
                disrupted_country_supplier_transactions += int(
                    seller_country == DISRUPTION_COUNTRY
                )

                if buyer_country == DISRUPTION_COUNTRY:
                    disrupted_country_buyer_transactions += 1
                    disrupted_country_buyer_foreign_transactions += int(
                        seller_country != DISRUPTION_COUNTRY
                    )

        active_edges = set(edge_weights)
        total_transactions = len(buyers)

        if sum(edge_weights.values()) != total_transactions:
            raise RuntimeError(
                "Realised dependency weights do not equal the number of buyers."
            )

        edge_retention = calculate_retention_share(
            active_edges,
            previous_active_edges,
        )

        behaviour_row: ResultRow = {
            "scenario": scenario_name,
            "interaction_locality": scenario_config["interaction_locality"],
            "supplier_persistence_level": scenario_config["supplier_persistence_level"],
            "seed": simulation_seed,
            "time_step": time_step,
            "domestic_transaction_share": (
                domestic_transactions / total_transactions
            ),
            "same_industry_transaction_share": (
                same_industry_transactions / total_transactions
            ),
            "previous_supplier_retention_share": (
                None
                if retention_eligible_transactions == 0
                else retained_transactions / retention_eligible_transactions
            ),
            "previous_supplier_eligibility_share": (
                retention_eligible_transactions / total_transactions
            ),
            "active_dependency_edges": len(active_edges),
            "edge_retention_share": edge_retention,
        }

        if is_intervention_scenario:
            behaviour_row.update({
                "disrupted_country_supplier_share": (
                    disrupted_country_supplier_transactions / total_transactions
                ),
                "disrupted_country_buyer_foreign_supplier_share": (
                    None
                    if disrupted_country_buyer_transactions == 0
                    else disrupted_country_buyer_foreign_transactions
                    / disrupted_country_buyer_transactions
                ),
            })

        current_partitioning_scheme_shares: dict[str, float] = {}

        for partitioning_scheme_name in PARTITIONING_SCHEMES:
            partitioning_scheme_indicators, current_cross_edges = evaluate_partitioning_scheme(
                edge_weights,
                partitioning_scheme_name,
                previous_cross_shares[partitioning_scheme_name],
                previous_cross_edges[partitioning_scheme_name],
            )

            partitioning_scheme_rows.append({
                "scenario": scenario_name,
                "interaction_locality": scenario_config["interaction_locality"],
                "supplier_persistence_level": scenario_config["supplier_persistence_level"],
                "seed": simulation_seed,
                "time_step": time_step,
                "partitioning_scheme": partitioning_scheme_name,
                **partitioning_scheme_indicators,
            })

            current_cross_share = float(
                partitioning_scheme_indicators["cross_partition_share"]
            )
            current_partitioning_scheme_shares[partitioning_scheme_name] = current_cross_share
            previous_cross_shares[partitioning_scheme_name] = current_cross_share
            previous_cross_edges[partitioning_scheme_name] = current_cross_edges

        expected_country_cross_share = (
            1.0 - domestic_transactions / total_transactions
        )
        expected_industry_cross_share = (
            1.0 - same_industry_transactions / total_transactions
        )

        if not math.isclose(
            current_partitioning_scheme_shares["country_based"],
            expected_country_cross_share,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                "The country-based cross-partition share is inconsistent "
                "with domestic transactions."
            )

        if not math.isclose(
            current_partitioning_scheme_shares["industry_based"],
            expected_industry_cross_share,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                "The industry-based cross-partition share is inconsistent "
                "with industry transactions."
            )

        disruption_start = scenario_config["disruption_start"]
        disruption_active = (
            is_intervention_scenario
            and disruption_start is not None
            and time_step >= int(disruption_start)
        )

        if disruption_active:
            if disrupted_country_supplier_transactions != 0:
                raise RuntimeError(
                    "A Country B seller remained active after the disruption."
                )

            if (
                disrupted_country_buyer_foreign_transactions
                != disrupted_country_buyer_transactions
            ):
                raise RuntimeError(
                    "Not every Country B buyer sourced abroad after the disruption."
                )

        behaviour_rows.append(behaviour_row)
        previous_active_edges = active_edges

    behaviour_frame = pd.DataFrame(behaviour_rows)
    partitioning_scheme_frame = pd.DataFrame(partitioning_scheme_rows)
    summary_behaviour_frame = behaviour_frame.loc[
        behaviour_frame["time_step"] < summary_time_steps
    ]

    run_check_share_fields = (
        "domestic_transaction_share",
        "same_industry_transaction_share",
        "previous_supplier_retention_share",
        "previous_supplier_eligibility_share",
    )
    mean_active_edges = _mean_column(
        summary_behaviour_frame,
        "active_dependency_edges",
    )

    run_check: ResultRow = {
        "scenario": scenario_name,
        "interaction_locality": scenario_config["interaction_locality"],
        "supplier_persistence_level": scenario_config["supplier_persistence_level"],
        "seed": simulation_seed,
        **{
            field_name: _mean_column(summary_behaviour_frame, field_name)
            for field_name in run_check_share_fields
        },
        "average_active_dependency_edges": mean_active_edges,
        "average_active_dependency_edge_share": (
            mean_active_edges / MAX_DIRECTED_DEPENDENCY_EDGES
        ),
        "average_edge_retention_share": _mean_column(
            summary_behaviour_frame,
            "edge_retention_share",
        ),
    }

    return partitioning_scheme_frame, behaviour_frame, run_check
