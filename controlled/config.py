from __future__ import annotations

import math
import os

TIME_STEPS = 1000
ROBUSTNESS_TIME_STEPS = 2000
SEEDS = range(1, 21)

BUYERS_PER_NODE = 8
SELLERS_PER_NODE = 4

COUNTRIES = ["Country_A", "Country_B", "Country_C"]
INDUSTRIES = ["Industry_A", "Industry_B", "Industry_C"]
NODE_SEPARATOR = "::"
PRIMARY_BOUNDARY_THRESHOLD = 0.10

PARTITIONING_SCHEMES = ["country_based", "industry_based", "country_industry_based"]

SCENARIO_LABELS = {
    "local_high_persistence": "Local interactions, high persistence",
    "local_low_persistence": "Local interactions, low persistence",
    "global_high_persistence": "Global interactions, high persistence",
    "global_low_persistence": "Global interactions, low persistence",
    "regional_supply_disruption": "Regional supply disruption",
}

PARTITIONING_SCHEME_LABELS = {
    "country_based": "Country",
    "industry_based": "Industry",
    "country_industry_based": "Country–industry",
}

PARTITIONING_SCHEME_COLORS = {
    partitioning_scheme_name: f"C{colour_index}"
    for colour_index, partitioning_scheme_name in enumerate(PARTITIONING_SCHEMES)
}

# The four non-intervention scenarios form a 2 x 2 controlled design.
# Interaction locality changes geographical and industrial opportunity,
# while supplier persistence changes repeated supplier use. The choice rule stays fixed.
INTERACTION_LOCALITY_LEVELS = {
    "local": {
        "domestic_preference": 0.95,
        "same_industry_demand_probability": 0.80,
        "foreign_market_access": 0.08,
    },
    "global": {
        "domestic_preference": 0.25,
        "same_industry_demand_probability": 0.35,
        "foreign_market_access": 0.90,
    },
}

SUPPLIER_PERSISTENCE_LEVELS = {
    "high": {
        "supplier_persistence_probability": 0.85,
    },
    "low": {
        "supplier_persistence_probability": 0.15,
    },
}

# Price importance and the uniform-choice component are fixed across scenarios.
# The supplier-persistence contrast changes repeated supplier use without
# simultaneously changing the seller-choice weighting rule.
FIXED_PRICE_IMPORTANCE = 0.25
FIXED_UNIFORM_CHOICE_WEIGHT = 0.25

# When demand is cross-industry, these weights determine the required industry.
# The required industry is selected before sellers are considered, so sellers
# from different industries do not compete for the same demand.
CROSS_INDUSTRY_DEMAND_WEIGHTS = {
    "Industry_A": {"Industry_B": 0.50, "Industry_C": 0.50},
    "Industry_B": {"Industry_A": 0.50, "Industry_C": 0.50},
    "Industry_C": {"Industry_A": 0.50, "Industry_B": 0.50},
}

# Industry baselines are neutral because sellers compete only within the
# demanded industry.
BASE_INDUSTRY_PRICES = {
    "Industry_A": 1.0,
    "Industry_B": 1.0,
    "Industry_C": 1.0,
}

DISRUPTION_COUNTRY = "Country_B"
DISRUPTION_START = 500
INTERVENTION_WINDOW = 100

# The intervention is a deliberately severe and stylised stress scenario.
# Sellers have no capacity constraint, so partial seller removal would not
# necessarily force cross-border substitution while domestic sellers remained.
# Complete unavailability cleanly removes the geographical condition supporting
# domestic sourcing; it is not intended as an empirical disruption forecast.

# The main analysis uses 1,000 steps, while the robustness check extends every
# scenario to 2,000. Non-intervention scenarios use cumulative checkpoints,
# whereas the intervention scenario uses equal-length comparison windows.
ROBUSTNESS_CHECKPOINTS = [1000, 1500, 2000]
TIME_AXIS_TICKS = [0, 250, 500, 750, 1000]


def build_scenario(
    interaction_locality: str,
    supplier_persistence_level: str,
    disruption_start: int | None = None,
) -> dict[str, object]:
    """Create one validated scenario configuration from the two design factors."""
    return {
        "interaction_locality": interaction_locality,
        "supplier_persistence_level": supplier_persistence_level,
        **INTERACTION_LOCALITY_LEVELS[interaction_locality],
        **SUPPLIER_PERSISTENCE_LEVELS[supplier_persistence_level],
        "price_importance": FIXED_PRICE_IMPORTANCE,
        "uniform_choice_weight": FIXED_UNIFORM_CHOICE_WEIGHT,
        "disruption_start": disruption_start,
    }


SCENARIOS = {
    "local_high_persistence": build_scenario("local", "high"),
    "local_low_persistence": build_scenario("local", "low"),
    "global_high_persistence": build_scenario("global", "high"),
    "global_low_persistence": build_scenario("global", "low"),
    "regional_supply_disruption": build_scenario(
        "local",
        "high",
        disruption_start=DISRUPTION_START,
    ),
}

INTERVENTION_SCENARIO = "regional_supply_disruption"
BASELINE_SCENARIO = "local_high_persistence"
FACTORIAL_SCENARIOS = [
    "local_high_persistence",
    "local_low_persistence",
    "global_high_persistence",
    "global_low_persistence",
]
NON_INTERVENTION_SCENARIOS = FACTORIAL_SCENARIOS.copy()
EXECUTION_ORDER = [*FACTORIAL_SCENARIOS, INTERVENTION_SCENARIO]

# Paired contrasts are calculated seed by seed. Each contrast changes exactly
# one experimental factor while holding the other factor constant.
FACTORIAL_CONTRASTS = {
    "global_vs_local_high_persistence": {
        "factor": "interaction_locality",
        "reference_scenario": "local_high_persistence",
        "comparison_scenario": "global_high_persistence",
        "label": "Global minus local, high persistence",
    },
    "global_vs_local_low_persistence": {
        "factor": "interaction_locality",
        "reference_scenario": "local_low_persistence",
        "comparison_scenario": "global_low_persistence",
        "label": "Global minus local, low persistence",
    },
    "low_vs_high_persistence_local": {
        "factor": "supplier_persistence_level",
        "reference_scenario": "local_high_persistence",
        "comparison_scenario": "local_low_persistence",
        "label": "Low minus high persistence, local interactions",
    },
    "low_vs_high_persistence_global": {
        "factor": "supplier_persistence_level",
        "reference_scenario": "global_high_persistence",
        "comparison_scenario": "global_low_persistence",
        "label": "Low minus high persistence, global interactions",
    },
}

# Intervention windows use half-open intervals [start, end) so that every
# comparison period contains the same number of timesteps.
ROBUSTNESS_INTERVENTION_WINDOWS = {
    "pre_disruption": (
        DISRUPTION_START - INTERVENTION_WINDOW,
        DISRUPTION_START,
    ),
    "immediate_post_disruption": (
        DISRUPTION_START,
        DISRUPTION_START + INTERVENTION_WINDOW,
    ),
    "main_horizon_late": (
        TIME_STEPS - INTERVENTION_WINDOW,
        TIME_STEPS,
    ),
    "extended_horizon_late": (
        ROBUSTNESS_CHECKPOINTS[1] - INTERVENTION_WINDOW,
        ROBUSTNESS_CHECKPOINTS[1],
    ),
    "final_horizon_late": (
        ROBUSTNESS_TIME_STEPS - INTERVENTION_WINDOW,
        ROBUSTNESS_TIME_STEPS,
    ),
}

SCRIPT_FOLDER = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FOLDER = os.path.join(SCRIPT_FOLDER, "output")
TABLE_FOLDER = os.path.join(OUTPUT_FOLDER, "tables")
FIGURE_FOLDER = os.path.join(OUTPUT_FOLDER, "figures")


def make_node(country_name: str, industry_name: str) -> str:
    """Create a stable country-industry node identifier."""
    return f"{country_name}{NODE_SEPARATOR}{industry_name}"


def split_node(node_identifier: str) -> tuple[str, str]:
    """Return country and industry from a node identifier."""
    country_name, industry_name = node_identifier.split(NODE_SEPARATOR, 1)
    return country_name, industry_name


NODES = [
    make_node(configured_country, configured_industry)
    for configured_country in COUNTRIES
    for configured_industry in INDUSTRIES
]

# Each country-industry group may theoretically supply every group, including
# itself, giving an upper bound for contextualising realised edge counts.
MAX_DIRECTED_DEPENDENCY_EDGES = len(NODES) ** 2

PARTITIONS_BY_PARTITIONING_SCHEME = {
    "country_based": COUNTRIES,
    "industry_based": INDUSTRIES,
    "country_industry_based": NODES,
}

PARTITION_LOOKUP = {
    "country_based": {node_id: split_node(node_id)[0] for node_id in NODES},
    "industry_based": {node_id: split_node(node_id)[1] for node_id in NODES},
    "country_industry_based": {node_id: node_id for node_id in NODES},
}


def _without_metadata(scenario_config: dict[str, object]) -> dict[str, object]:
    """Return only behavioural parameters from one scenario configuration."""
    return {
        key: value
        for key, value in scenario_config.items()
        if key not in {"interaction_locality", "supplier_persistence_level", "disruption_start"}
    }


def validate_configuration() -> None:
    """Validate scenario factors, parameters, disruption settings, and horizons."""
    if BUYERS_PER_NODE <= 0:
        raise ValueError("BUYERS_PER_NODE must be positive.")

    if SELLERS_PER_NODE <= 0:
        raise ValueError("SELLERS_PER_NODE must be positive.")

    if not COUNTRIES or len(set(COUNTRIES)) != len(COUNTRIES):
        raise ValueError("COUNTRIES must contain unique values.")

    if not INDUSTRIES or len(set(INDUSTRIES)) != len(INDUSTRIES):
        raise ValueError("INDUSTRIES must contain unique values.")

    if not SEEDS:
        raise ValueError("SEEDS must not be empty.")

    if len(set(PARTITIONING_SCHEMES)) != len(PARTITIONING_SCHEMES):
        raise ValueError("PARTITIONING_SCHEMES must contain unique values.")

    if set(EXECUTION_ORDER) != set(SCENARIOS):
        raise ValueError("EXECUTION_ORDER must contain every scenario exactly once.")

    bounded_parameter_keys = {
        "domestic_preference",
        "same_industry_demand_probability",
        "supplier_persistence_probability",
        "foreign_market_access",
        "price_importance",
        "uniform_choice_weight",
    }
    required_parameter_keys = bounded_parameter_keys | {
        "interaction_locality",
        "supplier_persistence_level",
        "disruption_start",
    }

    for scenario_name, scenario_config in SCENARIOS.items():
        missing_keys = required_parameter_keys.difference(scenario_config)

        if missing_keys:
            raise ValueError(
                f"Scenario {scenario_name!r} is missing: {sorted(missing_keys)}"
            )

        if scenario_config["interaction_locality"] not in INTERACTION_LOCALITY_LEVELS:
            raise ValueError(f"Unknown interaction-locality level in {scenario_name!r}.")
        if scenario_config["supplier_persistence_level"] not in SUPPLIER_PERSISTENCE_LEVELS:
            raise ValueError(f"Unknown supplier-persistence level in {scenario_name!r}.")

        for parameter_key in bounded_parameter_keys:
            parameter_value = float(scenario_config[parameter_key])

            if not 0.0 <= parameter_value <= 1.0:
                raise ValueError(
                    f"{scenario_name}.{parameter_key} must be between 0 and 1; "
                    f"got {parameter_value}."
                )

        if not math.isclose(
            float(scenario_config["price_importance"]),
            FIXED_PRICE_IMPORTANCE,
            abs_tol=1e-12,
        ):
            raise ValueError("Price importance must remain fixed across scenarios.")

        if not math.isclose(
            float(scenario_config["uniform_choice_weight"]),
            FIXED_UNIFORM_CHOICE_WEIGHT,
            abs_tol=1e-12,
        ):
            raise ValueError("The uniform-choice weight must remain fixed across scenarios.")

        disruption_start = scenario_config["disruption_start"]

        if scenario_name == INTERVENTION_SCENARIO:
            if disruption_start != DISRUPTION_START:
                raise ValueError(
                    "The intervention scenario must use DISRUPTION_START."
                )
        elif disruption_start is not None:
            raise ValueError(
                f"Non-intervention scenario {scenario_name!r} must set "
                "disruption_start to None."
            )

    expected_factorial_combinations = {
        ("local", "high"),
        ("local", "low"),
        ("global", "high"),
        ("global", "low"),
    }
    actual_factorial_combinations = {
        (
            str(SCENARIOS[scenario_name]["interaction_locality"]),
            str(SCENARIOS[scenario_name]["supplier_persistence_level"]),
        )
        for scenario_name in FACTORIAL_SCENARIOS
    }

    if actual_factorial_combinations != expected_factorial_combinations:
        raise ValueError("The non-intervention scenarios must form a complete 2 x 2 design.")

    baseline_parameters = _without_metadata(SCENARIOS[BASELINE_SCENARIO])
    intervention_parameters = _without_metadata(SCENARIOS[INTERVENTION_SCENARIO])

    if baseline_parameters != intervention_parameters:
        raise ValueError(
            "The intervention scenario must match local high-persistence condition before "
            "the disruption."
        )

    if (
        SCENARIOS[INTERVENTION_SCENARIO]["interaction_locality"] != "local"
        or SCENARIOS[INTERVENTION_SCENARIO]["supplier_persistence_level"] != "high"
    ):
        raise ValueError("The intervention must use the local high-persistence baseline.")

    for contrast_name, contrast_config in FACTORIAL_CONTRASTS.items():
        reference = str(contrast_config["reference_scenario"])
        comparison = str(contrast_config["comparison_scenario"])

        if reference not in FACTORIAL_SCENARIOS or comparison not in FACTORIAL_SCENARIOS:
            raise ValueError(f"Invalid scenario in contrast {contrast_name!r}.")

        reference_config = SCENARIOS[reference]
        comparison_config = SCENARIOS[comparison]
        changed_factors = sum(
            reference_config[factor_name] != comparison_config[factor_name]
            for factor_name in ("interaction_locality", "supplier_persistence_level")
        )

        if changed_factors != 1:
            raise ValueError(
                f"Contrast {contrast_name!r} must change exactly one design factor."
            )

    if set(CROSS_INDUSTRY_DEMAND_WEIGHTS) != set(INDUSTRIES):
        raise ValueError(
            "CROSS_INDUSTRY_DEMAND_WEIGHTS must contain every industry."
        )

    for buyer_industry_name, cross_weights in CROSS_INDUSTRY_DEMAND_WEIGHTS.items():
        if buyer_industry_name in cross_weights:
            raise ValueError(
                "Cross-industry weights must not contain the buyer's own industry."
            )

        expected_industries = set(INDUSTRIES).difference({buyer_industry_name})

        if set(cross_weights) != expected_industries:
            raise ValueError(
                f"Cross-industry demand weights are incomplete for "
                f"{buyer_industry_name}."
            )

        if any(weight < 0.0 for weight in cross_weights.values()):
            raise ValueError(
                f"Cross-industry weights for {buyer_industry_name} must be "
                "non-negative."
            )

        if not math.isclose(sum(cross_weights.values()), 1.0, rel_tol=1e-9):
            raise ValueError(
                f"Cross-industry demand weights for {buyer_industry_name} "
                "must sum to 1."
            )

    if set(BASE_INDUSTRY_PRICES) != set(INDUSTRIES):
        raise ValueError("BASE_INDUSTRY_PRICES must contain every industry.")

    if any(price <= 0.0 for price in BASE_INDUSTRY_PRICES.values()):
        raise ValueError("Every base industry price must be positive.")

    if not 0.0 < PRIMARY_BOUNDARY_THRESHOLD < 1.0:
        raise ValueError("PRIMARY_BOUNDARY_THRESHOLD must be between 0 and 1.")

    if DISRUPTION_COUNTRY not in COUNTRIES:
        raise ValueError("DISRUPTION_COUNTRY must be one of COUNTRIES.")

    if not 0 <= DISRUPTION_START < TIME_STEPS:
        raise ValueError("DISRUPTION_START must fall within the main horizon.")

    if INTERVENTION_WINDOW <= 0:
        raise ValueError("INTERVENTION_WINDOW must be positive.")

    if ROBUSTNESS_TIME_STEPS <= TIME_STEPS:
        raise ValueError(
            "ROBUSTNESS_TIME_STEPS must exceed the main simulation horizon."
        )

    if TIME_STEPS not in ROBUSTNESS_CHECKPOINTS:
        raise ValueError(
            "ROBUSTNESS_CHECKPOINTS must include the main simulation horizon."
        )

    if max(ROBUSTNESS_CHECKPOINTS) != ROBUSTNESS_TIME_STEPS:
        raise ValueError(
            "The final robustness checkpoint must equal ROBUSTNESS_TIME_STEPS."
        )

    if sorted(ROBUSTNESS_CHECKPOINTS) != ROBUSTNESS_CHECKPOINTS:
        raise ValueError("ROBUSTNESS_CHECKPOINTS must be sorted.")

    if len(set(ROBUSTNESS_CHECKPOINTS)) != len(ROBUSTNESS_CHECKPOINTS):
        raise ValueError("ROBUSTNESS_CHECKPOINTS must contain unique values.")

    for window_name, (window_start, window_end) in ROBUSTNESS_INTERVENTION_WINDOWS.items():
        if not 0 <= window_start < window_end <= ROBUSTNESS_TIME_STEPS:
            raise ValueError(
                f"Invalid intervention window {window_name!r}: "
                f"({window_start}, {window_end})."
            )

        if window_end - window_start != INTERVENTION_WINDOW:
            raise ValueError(
                f"Intervention window {window_name!r} must contain "
                f"{INTERVENTION_WINDOW} steps."
            )


def safe_identifier(label_text: str) -> str:
    """Convert a label into a compact identifier component."""
    return label_text.replace(" ", "_").replace(NODE_SEPARATOR, "_")


def get_partition(node_identifier: str, partitioning_scheme_name: str) -> str:
    """Return the partition assigned to one node under a candidate partitioning scheme."""
    try:
        return PARTITION_LOOKUP[partitioning_scheme_name][node_identifier]
    except KeyError as exc:
        raise ValueError(
            f"Unknown partitioning scheme {partitioning_scheme_name!r} or node {node_identifier!r}."
        ) from exc
