from __future__ import annotations

from pathlib import Path
from typing import Callable, TypeAlias

COUNTRY_CODES = ("FRA", "CAN", "USA")
SOURCE_REGION_CODES = (*COUNTRY_CODES, "ROW")

PROXY_COUNTRY_DICT = {"CAN": "FRA", "USA": "FRA"}

COUNTRY_NAME_TO_CODE = {
    "France": "FRA",
    "Canada": "CAN",
    "United States": "USA",
    "FRA": "FRA",
    "CAN": "CAN",
    "USA": "USA",
    "ROW": "ROW",
}

TIME_STEPS = 120
HORIZON_CHECKPOINTS = (12, 24, 36, 60, 90, 120)
DATA_SEED = 0
SIMULATION_SEEDS = tuple(range(5))
EXPECTED_INDUSTRY_COUNT = 43
BOUNDARY_THRESHOLDS = (0.05, 0.10, 0.20)
PRIMARY_BOUNDARY_THRESHOLD = 0.10


def find_project_root(start: Path | None = None) -> Path:
    """Find the Oxford/INET repository root without modifying its source."""
    current = (start or Path(__file__).resolve()).resolve()

    for candidate in (current, *current.parents):
        if (
            (candidate / "pyproject.toml").exists()
            and (candidate / "macromodel").is_dir()
            and (candidate / "macro_data").is_dir()
        ):
            return candidate

    raise RuntimeError(
        "Could not locate the Oxford/INET repository root. Copy the "
        "thesis_partitioning package into the macro-main repository root."
    )


PROJECT_ROOT = find_project_root()
MODULE_FOLDER = Path(__file__).resolve().parent
RAW_DATA_FOLDER = PROJECT_ROOT / "tests" / "test_macro_data" / "unit" / "sample_raw_data"

OUTPUT_FOLDER = MODULE_FOLDER / "output"
CACHE_FOLDER = OUTPUT_FOLDER / "cache"
TABLE_FOLDER = OUTPUT_FOLDER / "tables"
FIGURE_FOLDER = OUTPUT_FOLDER / "figures"

CACHE_FILE = CACHE_FOLDER / "datawrapper_fra_can_usa_detailed_industries.pkl"
PARTITIONING_SCHEME_RESULTS_SUMMARY_FILE = TABLE_FOLDER / "partitioning_scheme_results_summary.csv"
HORIZON_ROBUSTNESS_FILE = TABLE_FOLDER / "horizon_robustness.csv"
AVERAGE_CROSS_SHARE_FIGURE_FILE = FIGURE_FOLDER / "average_cross_partition_quantity_share.png"
HORIZON_CROSS_SHARE_FIGURE_FILE = FIGURE_FOLDER / "cumulative_cross_partition_quantity_share.png"


def validate_horizon_configuration() -> None:
    """Validate the simulation horizon and reporting checkpoints."""
    if TIME_STEPS <= 0:
        raise ValueError("TIME_STEPS must be positive.")
    if not HORIZON_CHECKPOINTS:
        raise ValueError("At least one horizon checkpoint is required.")
    if tuple(sorted(set(HORIZON_CHECKPOINTS))) != HORIZON_CHECKPOINTS:
        raise ValueError(
            "HORIZON_CHECKPOINTS must be unique and in ascending order."
        )
    if HORIZON_CHECKPOINTS[-1] != TIME_STEPS:
        raise ValueError("The final horizon checkpoint must equal TIME_STEPS.")
    if HORIZON_CHECKPOINTS[0] <= 0:
        raise ValueError("Horizon checkpoints must be positive.")


validate_horizon_configuration()

Node: TypeAlias = tuple[str, str]
Edge: TypeAlias = tuple[str, str, str, str]
PartitionFunction: TypeAlias = Callable[[Node], str]


def country_label(country: object) -> str:
    """Return one consistent country identifier."""
    raw_label = str(country)

    try:
        return COUNTRY_NAME_TO_CODE[raw_label]
    except KeyError as exc:
        raise ValueError(f"Unrecognised country label: {raw_label!r}") from exc


def country_partition(node: Node) -> str:
    """Assign a country-industry node to its country partition."""
    return node[0]


def industry_partition(node: Node) -> str:
    """Assign a country-industry node to its industry partition."""
    return node[1]


def country_industry_partition(node: Node) -> str:
    """Assign each country-industry node to a separate partition."""
    return f"{node[0]}::{node[1]}"


PARTITIONING_SCHEMES: dict[str, PartitionFunction] = {
    "country_based": country_partition,
    "industry_based": industry_partition,
    "country_industry_based": country_industry_partition,
}

PARTITIONING_SCHEME_LABELS = {
    "country_based": "Country",
    "industry_based": "Industry",
    "country_industry_based": "Country–industry",
}

# Use Matplotlib's first three default colours consistently across figures.
PARTITIONING_SCHEME_COLORS = {name: f"C{index}" for index, name in enumerate(PARTITIONING_SCHEMES)}
