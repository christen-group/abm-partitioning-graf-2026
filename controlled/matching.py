from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from .config import (
    BASE_INDUSTRY_PRICES,
    BUYERS_PER_NODE,
    COUNTRIES,
    CROSS_INDUSTRY_DEMAND_WEIGHTS,
    DISRUPTION_COUNTRY,
    INDUSTRIES,
    SELLERS_PER_NODE,
    make_node,
    safe_identifier,
)

ItemT = TypeVar("ItemT")
Agent = dict[str, object]
CountryIndustryKey = tuple[str, str]
BuyerDemandKey = tuple[str, str]
ScenarioConfig = dict[str, object]
SellerGroups = dict[str, list[Agent]]
CountryIndustrySellerGroups = dict[CountryIndustryKey, list[Agent]]


@dataclass(frozen=True)
class RandomStreams:
    """Independent reproducible streams for distinct simulation mechanisms."""

    price: random.Random
    demand_structure: random.Random
    cross_industry_demand: random.Random
    foreign_access: random.Random
    supplier_retention: random.Random
    supplier_choice: random.Random


def create_random_streams(seed: int) -> RandomStreams:
    """
    Create mechanism-specific random streams for one simulation seed.

    Every buyer consumes a fixed number of draws from each relevant stream in
    every timestep. Changing one scenario mechanism therefore does not shift the
    random sequence used by unrelated mechanisms. The same seed also keeps the
    baseline and intervention aligned on prices, demand, market access,
    retention draws, and seller-choice draws.
    """
    base_seed = int(seed) * 100_003
    return RandomStreams(
        price=random.Random(base_seed + 101),
        demand_structure=random.Random(base_seed + 211),
        cross_industry_demand=random.Random(base_seed + 307),
        foreign_access=random.Random(base_seed + 401),
        supplier_retention=random.Random(base_seed + 503),
        supplier_choice=random.Random(base_seed + 601),
    )


def weighted_choice_from_draw(
    weighted_items: Sequence[tuple[ItemT, float]],
    uniform_draw: float,
) -> ItemT:
    """Select one weighted item from a supplied draw in the interval [0, 1)."""
    if not 0.0 <= uniform_draw < 1.0:
        raise ValueError("uniform_draw must be in the interval [0, 1).")

    total_weight = sum(max(0.0, item_weight) for _, item_weight in weighted_items)

    if total_weight <= 0.0:
        raise ValueError("At least one positive weight is required.")

    draw = uniform_draw * total_weight
    cumulative_weight = 0.0

    for candidate_item, item_weight in weighted_items:
        cumulative_weight += max(0.0, item_weight)

        if cumulative_weight > draw:
            return candidate_item

    return weighted_items[-1][0]


def create_agents(
    seed: int,
) -> tuple[
    list[Agent],
    list[Agent],
    SellerGroups,
    CountryIndustrySellerGroups,
]:
    """
    Create heterogeneous buyers and sellers for every country-industry group.

    Heterogeneity is persistent within a run and generated from bounded
    distributions. The same seed creates the same agent attributes across all
    scenarios, supporting paired scenario contrasts.
    """
    attribute_generator = random.Random(int(seed) * 100_003 + 17)
    buyers: list[Agent] = []
    sellers: list[Agent] = []

    for country_name in COUNTRIES:
        for industry_name in INDUSTRIES:
            node_identifier = make_node(country_name, industry_name)
            safe_node_id = safe_identifier(node_identifier)

            for buyer_index in range(BUYERS_PER_NODE):
                buyers.append({
                    "buyer_id": f"buyer_{safe_node_id}_{buyer_index}",
                    "country": country_name,
                    "industry": industry_name,
                    "node": node_identifier,
                    "domestic_preference_factor": attribute_generator.uniform(
                        0.90,
                        1.10,
                    ),
                    "price_sensitivity_factor": attribute_generator.uniform(
                        0.90,
                        1.10,
                    ),
                })

            for seller_index in range(SELLERS_PER_NODE):
                sellers.append({
                    "seller_id": f"seller_{safe_node_id}_{seller_index}",
                    "country": country_name,
                    "industry": industry_name,
                    "node": node_identifier,
                    "persistent_price_factor": attribute_generator.uniform(
                        0.95,
                        1.05,
                    ),
                })

    sellers_by_industry: SellerGroups = {
        industry_name: []
        for industry_name in INDUSTRIES
    }
    sellers_by_country_industry: CountryIndustrySellerGroups = {
        (country_name, industry_name): []
        for country_name in COUNTRIES
        for industry_name in INDUSTRIES
    }

    for seller_record in sellers:
        seller_country = str(seller_record["country"])
        seller_industry = str(seller_record["industry"])

        sellers_by_industry[seller_industry].append(seller_record)
        sellers_by_country_industry[
            (seller_country, seller_industry)
        ].append(seller_record)

    return buyers, sellers, sellers_by_industry, sellers_by_country_industry


def draw_demanded_industry(
    buyer_record: Agent,
    scenario_config: ScenarioConfig,
    same_industry_draw: float,
    cross_industry_draw: float,
) -> str:
    """
    Draw the input industry required by one buyer from supplied common draws.

    Both draws are consumed for every buyer and timestep, irrespective of which
    branch is taken. This keeps demand randomness aligned across scenarios.
    """
    buyer_industry = str(buyer_record["industry"])
    same_industry_probability = float(
        scenario_config["same_industry_demand_probability"]
    )

    if same_industry_draw < same_industry_probability:
        return buyer_industry

    cross_industry_weights = CROSS_INDUSTRY_DEMAND_WEIGHTS[buyer_industry]
    return weighted_choice_from_draw(
        list(cross_industry_weights.items()),
        cross_industry_draw,
    )


def calculate_seller_prices(
    seller_records: Iterable[Agent],
    random_generator: random.Random,
) -> dict[str, float]:
    """Calculate illustrative seller prices for one timestep."""
    prices: dict[str, float] = {}

    for seller_record in seller_records:
        seller_id = str(seller_record["seller_id"])
        seller_industry = str(seller_record["industry"])

        prices[seller_id] = (
            BASE_INDUSTRY_PRICES[seller_industry]
            * float(seller_record["persistent_price_factor"])
            * random_generator.uniform(0.98, 1.02)
        )

    return prices


def select_candidate_sellers(
    buyer_record: Agent,
    demanded_industry: str,
    time_step: int,
    scenario_config: ScenarioConfig,
    sellers_by_industry: SellerGroups,
    sellers_by_country_industry: CountryIndustrySellerGroups,
    foreign_access_draw: float,
) -> Sequence[Agent]:
    """
    Select available sellers for the demanded input.

    Before the intervention, foreign-market access determines whether the buyer
    considers all sellers in the demanded industry or only domestic sellers.
    Once the regional disruption begins, sellers in the disrupted country are
    unavailable. Buyers whose domestic candidate set becomes empty must
    substitute toward available foreign suppliers.
    """
    buyer_country = str(buyer_record["country"])
    foreign_access = float(scenario_config["foreign_market_access"])
    disruption_start = scenario_config["disruption_start"]
    considers_foreign_market = foreign_access_draw < foreign_access
    disruption_active = (
        disruption_start is not None
        and time_step >= int(disruption_start)
    )

    if not disruption_active:
        if considers_foreign_market:
            candidate_sellers = sellers_by_industry[demanded_industry]
        else:
            candidate_sellers = sellers_by_country_industry[
                (buyer_country, demanded_industry)
            ]
    else:
        available_industry_sellers = [
            seller_record
            for seller_record in sellers_by_industry[demanded_industry]
            if str(seller_record["country"]) != DISRUPTION_COUNTRY
        ]
        available_domestic_sellers = [
            seller_record
            for seller_record in sellers_by_country_industry[
                (buyer_country, demanded_industry)
            ]
            if str(seller_record["country"]) != DISRUPTION_COUNTRY
        ]

        if considers_foreign_market:
            candidate_sellers = available_industry_sellers
        else:
            candidate_sellers = available_domestic_sellers

        # Buyers in the disrupted country have no available domestic sellers
        # and must therefore source from the remaining countries.
        if not candidate_sellers:
            candidate_sellers = available_industry_sellers

    if not candidate_sellers:
        raise RuntimeError(
            f"No sellers available for {buyer_country}, {demanded_industry}."
        )

    return candidate_sellers


def choose_seller(
    buyer_record: Agent,
    demanded_industry: str,
    candidate_sellers: Sequence[Agent],
    previous_suppliers: dict[BuyerDemandKey, Agent],
    scenario_config: ScenarioConfig,
    prices: dict[str, float],
    retention_draw: float,
    selection_draw: float,
) -> tuple[Agent, bool, bool]:
    """
    Choose one seller for an industry-specific demand.

    If the previous supplier is available, supplier persistence may retain that
    relationship. Otherwise, seller weights reflect domestic preference and
    relative price. The uniform-choice weight blends these structured weights
    with a uniform weight: zero preserves the structured scores, while one
    produces uniform random choice among eligible sellers. This interpretation
    is direct and avoids introducing an additional scenario-dependent random
    sequence for seller scores.
    """
    buyer_id = str(buyer_record["buyer_id"])
    buyer_country = str(buyer_record["country"])
    buyer_demand_key = (buyer_id, demanded_industry)
    previous_seller = previous_suppliers.get(buyer_demand_key)
    previous_supplier_available = (
        previous_seller is not None
        and previous_seller in candidate_sellers
    )
    supplier_persistence_probability = float(scenario_config["supplier_persistence_probability"])

    if previous_supplier_available and retention_draw < supplier_persistence_probability:
        return previous_seller, True, True

    average_price = sum(
        prices[str(seller_record["seller_id"])]
        for seller_record in candidate_sellers
    ) / len(candidate_sellers)

    weighted_sellers: list[tuple[Agent, float]] = []
    domestic_preference = float(scenario_config["domestic_preference"])
    price_importance = float(scenario_config["price_importance"])
    uniform_choice_weight = float(scenario_config["uniform_choice_weight"])

    for seller_record in candidate_sellers:
        seller_id = str(seller_record["seller_id"])
        seller_country = str(seller_record["country"])
        relative_price = average_price / prices[seller_id]

        domestic_bonus = (
            domestic_preference
            * float(buyer_record["domestic_preference_factor"])
            if seller_country == buyer_country
            else 0.0
        )
        structured_score = (
            1.0
            + domestic_bonus
            + price_importance
            * float(buyer_record["price_sensitivity_factor"])
            * relative_price
        )
        uniform_score = 1.0
        final_score = (
            (1.0 - uniform_choice_weight) * structured_score
            + uniform_choice_weight * uniform_score
        )

        weighted_sellers.append((seller_record, max(final_score, 1e-9)))

    selected_seller = weighted_choice_from_draw(weighted_sellers, selection_draw)

    previous_supplier_retained = (
        previous_supplier_available
        and previous_seller is not None
        and selected_seller["seller_id"] == previous_seller["seller_id"]
    )

    return (
        selected_seller,
        previous_supplier_available,
        previous_supplier_retained,
    )
