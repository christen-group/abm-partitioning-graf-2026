"""
Supplier-relation turnover in the controlled goods-market prototype.

Supplier-relation turnover is the percentage of realised transactions whose
supplier differs from the buyer's previous supplier for the demanded industry:

    turnover_t = 1 - retained eligible relationships_t / all realised transactions_t
               = 1 - retention_share_t * eligibility_share_t

Per-timestep values are averaged over timesteps 0-999 within each seed and then
across the seed-level means, as for the other indicators. For the regional
supply disruption, the pre- and post-disruption windows are reported separately.

Run from the repository root:

    python -m controlled.supplier_turnover

Writes controlled/output/tables/supplier_turnover_summary.csv.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DISRUPTION_START, INTERVENTION_SCENARIO, SCENARIOS, SEEDS, TIME_STEPS
from .simulation import simulate_run

OUTPUT_PATH = Path(__file__).resolve().parent / "output" / "tables" / "supplier_turnover_summary.csv"


def _seed_means(behaviour: pd.DataFrame) -> dict[str, float]:
    kept = behaviour["previous_supplier_retention_share"] * behaviour["previous_supplier_eligibility_share"]
    return {
        "previous_supplier_retention_share": behaviour["previous_supplier_retention_share"].mean(),
        "previous_supplier_eligibility_share": behaviour["previous_supplier_eligibility_share"].mean(),
        "supplier_relation_turnover_share": (1.0 - kept).mean(),
        "edge_retention_share": behaviour["edge_retention_share"].mean(),
    }


def run_supplier_turnover() -> pd.DataFrame:
    rows = []
    for scenario_name in SCENARIOS:
        for simulation_seed in SEEDS:
            _, behaviour, _ = simulate_run(scenario_name, simulation_seed, time_steps=TIME_STEPS)
            if scenario_name == INTERVENTION_SCENARIO:
                windows = {
                    "pre_disruption": behaviour["time_step"] < DISRUPTION_START,
                    "post_disruption": behaviour["time_step"] >= DISRUPTION_START,
                }
            else:
                windows = {"main_horizon": behaviour["time_step"] >= 0}
            for window, mask in windows.items():
                rows.append({"scenario": scenario_name, "window": window, "seed": simulation_seed,
                             **_seed_means(behaviour.loc[mask])})

    per_seed = pd.DataFrame(rows)
    summary = per_seed.drop(columns="seed").groupby(["scenario", "window"], sort=False).agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    summary = summary.reset_index()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_PATH, index=False)
    return summary


if __name__ == "__main__":
    print(run_supplier_turnover().round(4).to_string(index=False))
