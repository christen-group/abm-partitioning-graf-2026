from __future__ import annotations

from collections import defaultdict

import numpy as np
from macromodel.simulation import Simulation

from .config import Edge, country_label


def extract_country_industry_flows(simulation: Simulation) -> dict[Edge, float]:
    """
    Extract realised firm input purchases from the current timestep.

    Each edge represents:

        source country and supplied industry
        ->
        buyer country and buyer industry

    The edge weight is the total realised quantity bought by firms.
    """
    group_flows: defaultdict[Edge, float] = defaultdict(float)
    state_prefix = "Real Amount bought from "

    for buyer_country, country_model in simulation.countries.items():
        firms = country_model.firms
        buyer_country_code = country_label(buyer_country)
        firm_industry_indices = firms.states["Industry"]
        industry_names = firms.industries

        for state_name, purchase_amounts in firms.transactor_buyer_states.items():
            if not state_name.startswith(state_prefix):
                continue

            raw_source_country = state_name[len(state_prefix):]
            source_country_code = country_label(raw_source_country)

            if purchase_amounts.ndim != 2:
                raise ValueError(
                    f"{state_name!r} should be two-dimensional, "
                    f"but has shape {purchase_amounts.shape}."
                )

            expected_shape = (len(firm_industry_indices), len(industry_names))

            if purchase_amounts.shape != expected_shape:
                raise ValueError(
                    f"{state_name!r} should have shape {expected_shape}, "
                    f"but has shape {purchase_amounts.shape}."
                )

            non_finite_count = int(
                np.count_nonzero(~np.isfinite(purchase_amounts))
            )

            if non_finite_count > 0:
                raise ValueError(
                    f"{state_name!r} contains {non_finite_count} "
                    "non-finite purchase values."
                )

            negative_count = int(np.count_nonzero(purchase_amounts < 0.0))

            if negative_count > 0:
                raise ValueError(
                    f"{state_name!r} contains {negative_count} "
                    "negative purchase values."
                )

            positive_positions = np.argwhere(purchase_amounts > 0.0)

            for firm_index, supplied_industry_index in positive_positions:
                firm_index = int(firm_index)
                supplied_industry_index = int(supplied_industry_index)

                amount = float(
                    purchase_amounts[firm_index, supplied_industry_index]
                )
                buyer_industry_index = int(firm_industry_indices[firm_index])
                supplied_industry = str(
                    industry_names[supplied_industry_index]
                )
                buyer_industry = str(industry_names[buyer_industry_index])

                flow_edge: Edge = (
                    source_country_code,
                    supplied_industry,
                    buyer_country_code,
                    buyer_industry,
                )
                group_flows[flow_edge] += amount

    if not group_flows:
        raise ValueError(
            "No positive country-industry purchase flows were extracted."
        )

    for flow_edge, flow_amount in group_flows.items():
        if not np.isfinite(flow_amount):
            raise ValueError(
                f"Aggregated edge {flow_edge!r} has a non-finite quantity."
            )
        if flow_amount <= 0.0:
            raise ValueError(
                f"Aggregated edge {flow_edge!r} has a non-positive quantity."
            )

    return dict(group_flows)
