from __future__ import annotations

from collections import defaultdict
from statistics import mean

from .config import (
    BOUNDARY_THRESHOLDS,
    COUNTRY_CODES,
    SOURCE_REGION_CODES,
    Edge,
    Node,
    PartitionFunction,
)


def edge_nodes(flow_edge: Edge) -> tuple[Node, Node]:
    """Return the source and buyer nodes represented by an edge."""
    source_country, source_industry, buyer_country, buyer_industry = flow_edge
    return (source_country, source_industry), (buyer_country, buyer_industry)


def threshold_tag(boundary_threshold: float) -> str:
    """Return a stable percentage label for threshold result fields."""
    return f"{int(round(boundary_threshold * 100)):02d}pct"


def mean_node_cross_share(
        node_cross_shares: dict[Node, float],
        selected_nodes: set[Node],
) -> float:
    """Average the cross-partition purchase-quantity proportion by group."""
    if not selected_nodes:
        return 0.0

    return mean(node_cross_shares[selected_node] for selected_node in selected_nodes)


def evaluate_partitioning_scheme(
        flows: dict[Edge, float],
        partition_function: PartitionFunction,
        industry_universe: set[str],
) -> dict[str, object]:
    """
    Evaluate one candidate partitioning scheme.

    Indicators include:

    - quantity-weighted cross-partition and internal shares;
    - binary boundary-node shares;
    - mean group-level cross-partition purchase-quantity share;
    - material-boundary sensitivity at 5, 10, and 20 percent.

    Results are separated for all nodes, configured model-country nodes, and
    Rest-of-World nodes where this distinction is informative. Detailed
    outputs retain formal proportion fields; compact tables and figures
    present the same values as percentages.
    """
    total_quantity = sum(flows.values())
    industries = set(industry_universe)

    all_nodes: set[Node] = {
        (country_code, industry)
        for country_code in SOURCE_REGION_CODES
        for industry in industries
    }
    model_country_nodes = {node for node in all_nodes if node[0] in COUNTRY_CODES}
    row_nodes = {node for node in all_nodes if node[0] == "ROW"}
    binary_boundary_nodes: set[Node] = set()

    cross_partition_quantity = 0.0
    internal_quantity = 0.0
    node_incident_quantities: defaultdict[Node, float] = defaultdict(float)
    node_cross_quantities: defaultdict[Node, float] = defaultdict(float)

    for flow_edge, flow_amount in flows.items():
        source_node, buyer_node = edge_nodes(flow_edge)
        source_partition = partition_function(source_node)
        buyer_partition = partition_function(buyer_node)

        node_incident_quantities[source_node] += flow_amount
        node_incident_quantities[buyer_node] += flow_amount

        if source_partition == buyer_partition:
            internal_quantity += flow_amount
            continue

        cross_partition_quantity += flow_amount
        binary_boundary_nodes.update((source_node, buyer_node))
        node_cross_quantities[source_node] += flow_amount
        node_cross_quantities[buyer_node] += flow_amount

    cross_partition_share = (
        0.0 if total_quantity <= 0.0 else cross_partition_quantity / total_quantity
    )
    internal_share = 0.0 if total_quantity <= 0.0 else internal_quantity / total_quantity

    node_cross_shares = {
        node: (
            0.0
            if node_incident_quantities[node] <= 0.0
            else node_cross_quantities[node] / node_incident_quantities[node]
        )
        for node in all_nodes
    }

    binary_boundary_all = binary_boundary_nodes & all_nodes
    binary_boundary_model = binary_boundary_nodes & model_country_nodes

    partitioning_scheme_result: dict[str, object] = {
        "total_quantity": total_quantity,
        "cross_partition_quantity": cross_partition_quantity,
        "cross_partition_share": cross_partition_share,
        "internal_quantity": internal_quantity,
        "internal_share": internal_share,
        "node_count_all": len(all_nodes),
        "node_count_model": len(model_country_nodes),
        "node_count_row": len(row_nodes),
        "binary_boundary_node_count_all": len(binary_boundary_all),
        "binary_boundary_node_share_all": (
            0.0 if not all_nodes else len(binary_boundary_all) / len(all_nodes)
        ),
        "binary_boundary_node_count_model": len(binary_boundary_model),
        "binary_boundary_node_share_model": (
            0.0
            if not model_country_nodes
            else len(binary_boundary_model) / len(model_country_nodes)
        ),
        "mean_node_cross_share_all": mean_node_cross_share(node_cross_shares, all_nodes),
        "mean_node_cross_share_model": mean_node_cross_share(
            node_cross_shares,
            model_country_nodes,
        ),
        "mean_node_cross_share_row": mean_node_cross_share(node_cross_shares, row_nodes),
    }

    node_scopes = {"all": all_nodes, "model": model_country_nodes, "row": row_nodes}

    for boundary_threshold in BOUNDARY_THRESHOLDS:
        tag = threshold_tag(boundary_threshold)

        for scope_name, scope_nodes in node_scopes.items():
            material_nodes = {
                node
                for node in scope_nodes
                if node_cross_shares[node] >= boundary_threshold
            }
            count_field = f"material_boundary_node_count_{scope_name}_{tag}"
            share_field = f"material_boundary_node_share_{scope_name}_{tag}"

            partitioning_scheme_result[count_field] = len(material_nodes)
            partitioning_scheme_result[share_field] = (
                0.0 if not scope_nodes else len(material_nodes) / len(scope_nodes)
            )

    return partitioning_scheme_result


def calculate_edge_retention(
        previous_edges: set[Edge] | None,
        current_edges: set[Edge],
) -> float | None:
    """Share of current edges that were also active in the preceding timestep."""
    if previous_edges is None or not current_edges:
        return None

    return len(previous_edges & current_edges) / len(current_edges)
