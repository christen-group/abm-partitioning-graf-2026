from __future__ import annotations

from collections import defaultdict

from .config import NODES, PRIMARY_BOUNDARY_THRESHOLD, get_partition

DependencyEdge = tuple[str, str]


def calculate_retention_share(
    current_edges: set[DependencyEdge],
    previous_edges: set[DependencyEdge] | None,
) -> float | None:
    """Share of current edges that were also active in the preceding step."""
    if previous_edges is None or not current_edges:
        return None

    return len(current_edges & previous_edges) / len(current_edges)


def evaluate_partitioning_scheme(
    edge_weights: dict[DependencyEdge, int],
    partitioning_scheme_name: str,
    previous_cross_share: float | None,
    previous_cross_edges: set[DependencyEdge] | None,
) -> tuple[dict[str, object], set[DependencyEdge]]:
    """Calculate indicators for one candidate partitioning scheme.

    ``cross_partition_share`` is the proportion of transaction weight that
    connects different partitions. ``mean_node_cross_share`` averages the
    corresponding proportion across represented groups. Values remain
    proportions in detailed outputs; figures present them as percentages.
    """
    total_weight = sum(edge_weights.values())
    cross_weight = 0.0
    boundary_nodes: set[str] = set()
    current_cross_edges: set[DependencyEdge] = set()
    node_incident_weights: defaultdict[str, float] = defaultdict(float)
    node_cross_weights: defaultdict[str, float] = defaultdict(float)

    for (seller_node, buyer_node), edge_weight in edge_weights.items():
        seller_partition = get_partition(seller_node, partitioning_scheme_name)
        buyer_partition = get_partition(buyer_node, partitioning_scheme_name)

        node_incident_weights[seller_node] += edge_weight
        node_incident_weights[buyer_node] += edge_weight

        if seller_partition == buyer_partition:
            continue

        cross_weight += edge_weight
        boundary_nodes.update((seller_node, buyer_node))
        current_cross_edges.add((seller_node, buyer_node))
        node_cross_weights[seller_node] += edge_weight
        node_cross_weights[buyer_node] += edge_weight

    cross_share = 0.0 if total_weight == 0 else cross_weight / total_weight
    node_cross_shares = {
        node_id: (
            0.0
            if node_incident_weights[node_id] <= 0.0
            else node_cross_weights[node_id] / node_incident_weights[node_id]
        )
        for node_id in NODES
    }

    node_count = len(NODES)
    binary_boundary_share = (
        0.0 if node_count == 0 else len(boundary_nodes) / node_count
    )
    material_boundary_count = sum(
        node_share >= PRIMARY_BOUNDARY_THRESHOLD
        for node_share in node_cross_shares.values()
    )
    material_boundary_share = (
        0.0 if node_count == 0 else material_boundary_count / node_count
    )
    average_node_cross_share = (
        0.0
        if node_count == 0
        else sum(node_cross_shares.values()) / node_count
    )
    step_change = (
        None
        if previous_cross_share is None
        else abs(cross_share - previous_cross_share)
    )
    cross_edge_retention = calculate_retention_share(
        current_cross_edges,
        previous_cross_edges,
    )

    indicators: dict[str, object] = {
        "cross_partition_share": cross_share,
        "boundary_nodes": len(boundary_nodes),
        "binary_boundary_node_share": binary_boundary_share,
        "material_boundary_node_share_10pct": material_boundary_share,
        "mean_node_cross_share": average_node_cross_share,
        "step_to_step_cross_share_change": step_change,
        "cross_partition_edge_retention_share": cross_edge_retention,
    }

    return indicators, current_cross_edges
