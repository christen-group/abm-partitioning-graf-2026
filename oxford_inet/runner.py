from __future__ import annotations

from macro_data import DataWrapper
from macromodel.configurations import CountryConfiguration, SimulationConfiguration
from macromodel.simulation import Simulation

from .config import (
    BOUNDARY_THRESHOLDS,
    COUNTRY_CODES,
    EXPECTED_INDUSTRY_COUNT,
    PARTITIONING_SCHEMES,
    PRIMARY_BOUNDARY_THRESHOLD,
    SOURCE_REGION_CODES,
    TIME_STEPS,
    Edge,
)
from .extraction import extract_country_industry_flows
from .indicators import calculate_edge_retention, evaluate_partitioning_scheme, threshold_tag


def run_simulation_seed(
    datawrapper: DataWrapper,
    simulation_seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], set[str]]:
    """Run one simulation seed and return timestep and partitioning-scheme observations."""
    n_industries = datawrapper.n_industries

    if n_industries != EXPECTED_INDUSTRY_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_INDUSTRY_COUNT} detailed industries, "
            f"but found {n_industries}."
        )

    country_configurations = {
        country_code: CountryConfiguration.n_industry_default(n_industries=n_industries)
        for country_code in COUNTRY_CODES
    }
    simulation_configuration = SimulationConfiguration(
        country_configurations=country_configurations,
        seed=simulation_seed,
        t_max=TIME_STEPS,
    )
    simulation = Simulation.from_datawrapper(
        datawrapper=datawrapper,
        simulation_configuration=simulation_configuration,
    )

    first_country = next(iter(simulation.countries.values()))
    industry_universe = {str(industry) for industry in first_country.firms.industries}

    if not industry_universe:
        raise AssertionError("No industries were found in the simulation.")

    possible_edge_count = (
        len(SOURCE_REGION_CODES)
        * len(COUNTRY_CODES)
        * len(industry_universe) ** 2
    )

    timestep_rows: list[dict[str, object]] = []
    partitioning_scheme_rows: list[dict[str, object]] = []
    previous_edges: set[Edge] | None = None
    primary_tag = threshold_tag(PRIMARY_BOUNDARY_THRESHOLD)

    def capture_timestep(
        simulation_state: Simulation,
        hook_time_step: int,
        year: int,
        month: int,
    ) -> None:
        nonlocal previous_edges

        flows = extract_country_industry_flows(simulation_state)
        extracted_source_regions = {flow_edge[0] for flow_edge in flows}
        extracted_buyer_countries = {flow_edge[2] for flow_edge in flows}
        extracted_industries = {
            industry_name
            for flow_edge in flows
            for industry_name in (flow_edge[1], flow_edge[3])
        }

        unexpected_sources = extracted_source_regions - set(SOURCE_REGION_CODES)
        unexpected_buyers = extracted_buyer_countries - set(COUNTRY_CODES)
        unexpected_industries = extracted_industries - industry_universe

        if unexpected_sources:
            raise AssertionError(f"Unexpected source regions: {sorted(unexpected_sources)}")
        if unexpected_buyers:
            raise AssertionError(f"Unexpected buyer countries: {sorted(unexpected_buyers)}")
        if unexpected_industries:
            raise AssertionError(f"Unexpected industries: {sorted(unexpected_industries)}")

        active_edges = set(flows)
        total_quantity = sum(flows.values())
        edge_retention = calculate_edge_retention(previous_edges, active_edges)
        edge_density = len(flows) / possible_edge_count

        timestep_rows.append({
            "simulation_seed": simulation_seed,
            "time_step": hook_time_step,
            "year": year,
            "month": month,
            "edge_count": len(flows),
            "possible_edge_count": possible_edge_count,
            "edge_density": edge_density,
            "total_quantity": total_quantity,
            "edge_retention": edge_retention,
        })

        print(
            f"\nSeed {simulation_seed}, timestep {hook_time_step}: "
            f"{year}-{month}, edges={len(flows)}, "
            f"density={edge_density:.6f}, quantity={total_quantity:.6f}"
        )

        if edge_retention is not None:
            print(f"Edge retention from previous timestep: {edge_retention:.6f}")

        for partitioning_scheme_name, partition_function in PARTITIONING_SCHEMES.items():
            partitioning_scheme_result = evaluate_partitioning_scheme(
                flows,
                partition_function,
                industry_universe,
            )
            cross_partition_share = float(partitioning_scheme_result["cross_partition_share"])

            partitioning_scheme_row: dict[str, object] = {
                "simulation_seed": simulation_seed,
                "time_step": hook_time_step,
                "year": year,
                "month": month,
                "partitioning_scheme": partitioning_scheme_name,
                "total_quantity": partitioning_scheme_result["total_quantity"],
                "cross_partition_quantity": partitioning_scheme_result["cross_partition_quantity"],
                "cross_partition_share": cross_partition_share,
                "internal_quantity": partitioning_scheme_result["internal_quantity"],
                "internal_share": partitioning_scheme_result["internal_share"],
                "node_count_all": partitioning_scheme_result["node_count_all"],
                "node_count_model": partitioning_scheme_result["node_count_model"],
                "node_count_row": partitioning_scheme_result["node_count_row"],
                "binary_boundary_node_count_all": partitioning_scheme_result[
                    "binary_boundary_node_count_all"
                ],
                "binary_boundary_node_share_all": partitioning_scheme_result[
                    "binary_boundary_node_share_all"
                ],
                "binary_boundary_node_count_model": partitioning_scheme_result[
                    "binary_boundary_node_count_model"
                ],
                "binary_boundary_node_share_model": partitioning_scheme_result[
                    "binary_boundary_node_share_model"
                ],
                "mean_node_cross_share_all": partitioning_scheme_result[
                    "mean_node_cross_share_all"
                ],
                "mean_node_cross_share_model": partitioning_scheme_result[
                    "mean_node_cross_share_model"
                ],
                "mean_node_cross_share_row": partitioning_scheme_result[
                    "mean_node_cross_share_row"
                ],
            }

            for boundary_threshold in BOUNDARY_THRESHOLDS:
                tag = threshold_tag(boundary_threshold)

                for scope_name in ("all", "model", "row"):
                    count_field = f"material_boundary_node_count_{scope_name}_{tag}"
                    share_field = f"material_boundary_node_share_{scope_name}_{tag}"
                    partitioning_scheme_row[count_field] = partitioning_scheme_result[count_field]
                    partitioning_scheme_row[share_field] = partitioning_scheme_result[share_field]

            partitioning_scheme_rows.append(partitioning_scheme_row)

            boundary_share = float(
                partitioning_scheme_result[f"material_boundary_node_share_model_{primary_tag}"]
            )
            node_cross_share = float(partitioning_scheme_result["mean_node_cross_share_model"])

            print(
                f"  {partitioning_scheme_name}: "
                f"cross_share={cross_partition_share:.6f}, "
                f"10pct_model_boundary_share={boundary_share:.6f}, "
                f"model_node_cross_share={node_cross_share:.6f}"
            )

        previous_edges = active_edges

    simulation.posthooks.append(capture_timestep)
    print(f"\nOxford/INET simulation seed {simulation_seed}")

    for time_step in range(TIME_STEPS):
        rows_before_iteration = len(timestep_rows)

        # Warnings from the original Oxford/INET implementation remain visible.
        simulation.iterate(time_step)

        if len(timestep_rows) != rows_before_iteration + 1:
            raise AssertionError(
                "The post-hook did not record exactly one timestep result."
            )

    if len(timestep_rows) != TIME_STEPS:
        raise AssertionError(
            f"Seed {simulation_seed}: expected {TIME_STEPS} timestep results, "
            f"but received {len(timestep_rows)}."
        )

    expected_partitioning_scheme_count = TIME_STEPS * len(PARTITIONING_SCHEMES)

    if len(partitioning_scheme_rows) != expected_partitioning_scheme_count:
        raise AssertionError(
            f"Seed {simulation_seed}: expected "
            f"{expected_partitioning_scheme_count} partitioning-scheme results, "
            f"but received {len(partitioning_scheme_rows)}."
        )

    if not all(int(timestep_row["edge_count"]) > 0 for timestep_row in timestep_rows):
        raise AssertionError(
            f"Seed {simulation_seed}: at least one timestep has no dependency edges."
        )

    return timestep_rows, partitioning_scheme_rows, industry_universe
