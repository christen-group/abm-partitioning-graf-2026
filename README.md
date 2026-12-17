# Dependency-Based Framework for Assessing the Partitionability of Dynamic Agent-Based Economic Models
[![DOI](https://zenodo.org/badge/github/1499170789.svg)](https://doi.org/10.5281/zenodo.25292488)

Simulation code, evaluation scripts, and reproducible output tables and figures accompanying:

> **Dependency-based framework for assessing the partitionability of dynamic agent-based economic models**  
> Claudia Graf and Patrik Christen (2026). arXiv:[2612.26621](https://arxiv.org/abs/2612.26621) [cs.DC]

This repository is also the software and data companion to Claudia Graf's bachelor's thesis, *Partitionability of Agent-Based Economic Models: A Structural Analysis of Dynamic and Stochastic Interaction Patterns* (FHNW University of Applied Sciences and Arts Northwestern Switzerland, 2026).

---

## Overview

This repository provides two modular Python packages implementing the dependency-based partitionability assessment framework:

1. **`controlled/` — Controlled Goods-Market Dependency Prototype:**
   - Evaluates a 2 × 2 factorial design combining **local vs. global interaction conditions** with **high vs. low supplier persistence** across 20 random seeds (2,000 timesteps per run, with timesteps 0–999 as the primary analysis horizon).
   - Evaluates a **paired regional supply-disruption intervention** (Country B sellers unavailable from timestep 500 onward), demonstrating how cross-partition transactions jump from roughly **1%** to **34%** under country-based partitioning and reverse the best-aligned scheme from country-based to industry-based across all 20 seeds.
2. **`oxford_inet/` — INET Oxford Macromodel Goods-Market Assessment:**
   - Extracts directed, quantity-weighted firm input-purchase dependencies across 43 detailed industries and 4 source regions (France, Canada, United States, and Rest of World) over 120 timesteps and 5 random seeds (seeds 0–4) using the open-source [INET Oxford macromodel](https://github.com/INET-Complexity/macro-main) (`Commit 1530647`, dated 23 April 2026).
   - Shows that an average of **86.2%** of represented firm input-purchase quantity remains internal within country partitions, whereas more than **83%** crosses partition boundaries under both industry-based schemes.

---

## Repository Structure

```text
abm-partitioning-graf-2026/
├── CITATION.cff                                   # Structured citation metadata for Zenodo DOI
├── CHANGELOG.md                                   # Release history
├── LICENSE                                        # MIT License
├── README.md                                      # Documentation and reproduction guide
├── .gitignore                                     # Excludes bytecode and large binary pickle caches
├── __init__.py
├── controlled/                                    # Controlled goods-market dependency prototype
│   ├── __init__.py
│   ├── config.py                                  # Scenario parameters, seeds, and partition definitions
│   ├── simulation.py                              # Goods-market simulation engine
│   ├── matching.py                                # Buyer demand and supplier selection rules
│   ├── indicators.py                              # Partition alignment, group-level, and retention metrics
│   ├── experiment.py                              # 2x2 factorial and paired disruption experiment runner
│   ├── summaries.py                               # Seed-level and horizon summary aggregations
│   ├── tables.py                                  # CSV table export routines
│   ├── figures.py                                 # Matplotlib figure generation routines
│   ├── outputs.py                                 # Output directory and artifact orchestration
│   ├── run.py                                     # Entry point to reproduce all controlled experiments
│   ├── supplier_turnover.py                       # Supplier-relation turnover analysis (added in v1.1.0)
│   └── output/
│       ├── figures/
│       │   ├── average_cross_partition_share.png                  # Manuscript Figure 2
│       │   └── regional_supply_disruption_time_series.png         # Manuscript Figure 3
│       └── tables/
│           ├── factorial_contrasts_summary.csv
│           ├── non_intervention_horizon_robustness.csv
│           ├── partitioning_scheme_results_summary.csv
│           ├── regional_supply_disruption_counterfactual.csv
│           ├── regional_supply_disruption_mechanism_summary.csv
│           ├── regional_supply_disruption_robustness.csv
│           ├── regional_supply_disruption_validation.csv
│           ├── scenario_checks_summary.csv
│           ├── scenario_configurations.csv
│           └── supplier_turnover_summary.csv          # Supplier-relation turnover (manuscript v2)
└── oxford_inet/                                   # INET Oxford macromodel assessment
    ├── __init__.py
    ├── config.py                                  # Country, industry, seed, and horizon settings
    ├── data.py                                    # DataWrapper initialization and cache handling
    ├── runner.py                                  # Multi-seed simulation execution wrapper
    ├── extraction.py                              # Goods-market input-purchase dependency extraction
    ├── indicators.py                              # Weighted cross-partition and group-level metrics
    ├── experiment.py                              # Full experiment pipeline across seeds and horizons
    ├── summaries.py                               # Multi-seed and checkpoint robustness summaries
    ├── tables.py                                  # CSV table export routines
    ├── figures.py                                 # Matplotlib figure generation routines
    ├── outputs.py                                 # Output directory and artifact orchestration
    ├── run.py                                     # Entry point to reproduce INET Oxford experiments
    └── output/
        ├── figures/
        │   ├── average_cross_partition_quantity_share.png         # Manuscript Figure 4
        │   └── cumulative_cross_partition_quantity_share.png      # Cumulative horizon diagnostic
        └── tables/
            ├── horizon_robustness.csv
            └── partitioning_scheme_results_summary.csv
```

---

## Reproducing the Results

### 1. Environment Setup
Python **3.10–3.12** is recommended (as specified by the upstream `INET-Complexity/macro-main` repository).

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install numpy pandas matplotlib scipy
```

### 2. Controlled Goods-Market Prototype (`controlled/`)
Run directly from the repository root (`abm-partitioning-graf-2026/`):

```bash
python -m controlled.run
```

This executes all 2 × 2 scenarios and the paired regional supply-disruption intervention across 20 seeds (2,000 timesteps each) and writes all summary CSVs and PNG figures into `controlled/output/`.

### 2a. Supplier-Relation Turnover (added in v1.1.0)

```bash
python -m controlled.supplier_turnover
```

Re-runs the four controlled scenarios and the paired disruption scenario with the published seeds and writes `controlled/output/tables/supplier_turnover_summary.csv` (per-timestep supplier-relation retention, eligibility, turnover, and retained-edge share; seed-level mean and standard deviation). This reproduces the supplier-relation turnover table of the manuscript (arXiv:2612.26621v2). The simulation code is unchanged from v1.0.0.

### 3. INET Oxford Macromodel Assessment (`oxford_inet/`)
To re-run the INET Oxford macromodel simulations from scratch, clone the upstream [INET Oxford macromodel](https://github.com/INET-Complexity/macro-main) (`Commit 153064776488a621a067c717066078a432c6d3cb`, 23 April 2026) and install it into your environment (`pip install -e /path/to/macro-main`), then run from this repository root:

```bash
python -m oxford_inet.run
```

*(Alternatively, as described in the thesis documentation below, you may place this repository folder as `thesis_partitioning/` inside the root of `macro-main` and execute `python -m thesis_partitioning.oxford_inet.run`. The 16.2 MB serialized `DataWrapper` pickle cache `oxford_inet/output/cache/datawrapper_fra_can_usa_detailed_industries.pkl` is excluded from Git via `.gitignore` and is automatically regenerated on the first run. All resulting summary CSV tables and figures are already included in `oxford_inet/output/` for direct inspection.)*

---

## Detailed Module & Data Notes

<details>
<summary><strong>Click to expand detailed documentation from the bachelor's thesis</strong></summary>

<br>

### Partitionability assessment applications

This package contains two complementary applications used to assess candidate partitioning schemes:

1. a controlled goods-market dependency prototype;
2. a direct Oxford/INET goods-market application.

The controlled prototype varies local and global interaction conditions and supplier persistence under controlled settings. The Oxford/INET application examines realised firm input-purchase dependencies generated by an independently developed agent-based economic model.

Both applications compare country-based, industry-based, and country–industry partitioning schemes. They assess dependency alignment and temporal robustness. They do not measure computational workload or runtime performance.

#### Placement and execution

If running inside a clone of the Oxford/INET `macro-main` repository rather than via an editable install, copy the complete package folder as `thesis_partitioning` into the root of `macro-main`:

```text
macro-main/
├── macro_data/
├── macromodel/
├── tests/
├── thesis_partitioning/
└── pyproject.toml
```

Use the Python environment prepared for the Oxford/INET repository. The inspected repository specifies Python 3.10 to 3.12.

Run both applications as modules from the `macro-main` folder:

```powershell
# Controlled prototype
.\.venv\Scripts\python.exe -m thesis_partitioning.controlled.run

# Direct Oxford/INET application
.\.venv\Scripts\python.exe -m thesis_partitioning.oxford_inet.run
```

The Oxford/INET application imports and executes the original `macro_data` and `macromodel` packages without modifying their source files. The controlled prototype is implemented separately within `thesis_partitioning`.

#### Terminology

A partitioning scheme is a defined basis for assigning represented model components to partitions. The package examines:

- country-based partitioning;
- industry-based partitioning;
- country–industry partitioning.

Dependency alignment describes how represented dependencies fall within or across the boundaries created by a partitioning scheme.

Internal code and CSV fields retain `share` because proportions are stored between 0 and 1. The internal field `interaction_locality` is a technical identifier for the local and global interaction conditions. Figures and compact tables convert proportions to percentages and use reader-facing labels such as:

- Cross-partition transactions (%);
- Cross-partition purchase quantity (%);
- Groups with ≥10% cross-partition transactions or purchase quantity (%);
- Average cross-partition transactions or purchase quantity per group (%);
- Edges retained from the previous timestep (%).

## Controlled prototype

### Purpose and design

The controlled prototype is a stylised structural experiment. It uses three generic countries and three generic industries. Each of the nine country–industry groups contains eight buyers and four sellers. Every buyer generates one input transaction per timestep.

The four non-intervention scenarios form a controlled 2 × 2 design:

| Scenario                              | Domestic preference | Same-industry demand | Foreign-market access | Supplier persistence |
|---------------------------------------|--------------------:|---------------------:|----------------------:|---------------------:|
| Local interactions, high persistence  |                0.95 |                 0.80 |                  0.08 |                 0.85 |
| Local interactions, low persistence   |                0.95 |                 0.80 |                  0.08 |                 0.15 |
| Global interactions, high persistence |                0.25 |                 0.35 |                  0.90 |                 0.85 |
| Global interactions, low persistence  |                0.25 |                 0.35 |                  0.90 |                 0.15 |

The local and global interaction conditions jointly vary domestic preference, same-industry demand, and foreign-market access. Supplier persistence changes only the probability of retaining an eligible previous supplier. Price importance and the uniform-choice component remain fixed at 0.25.

The parameter values are dimensionless experimental settings rather than empirical estimates. The country-based and industry-based schemes each create three partitions; the country–industry scheme creates nine.

### Repeated-run design

The prototype uses:

- 20 simulation seeds, numbered 1 to 20;
- matched buyer and seller attributes across scenarios within each seed;
- separate reproducible random-number streams for prices, demand, market access, supplier retention, and seller choice;
- 2,000 timesteps per scenario-seed combination;
- timesteps 0–999 as the primary analysis horizon;
- cumulative horizon checks at 1,000, 1,500, and 2,000 timesteps.

Four seed-paired comparisons examine local versus global interactions at each supplier-persistence level and high versus low supplier persistence under each interaction condition.

### Regional supply disruption

The intervention is paired with the local, high-persistence scenario. The intervention and no-disruption runs use the same parameter values, agent attributes, and mechanism-specific random streams and therefore match exactly before timestep 500.

From timestep 500 onward, all Country B sellers become unavailable. Country B buyers must obtain the same demanded inputs from Countries A or C, while the industry-demand process remains unchanged.

The intervention is evaluated in equal-length windows:

```text
pre-disruption:             [400, 500)
immediate post-disruption:  [500, 600)
primary-horizon late:       [900, 1000)
extended-horizon late:      [1400, 1500)
final-horizon late:         [1900, 2000)
```

Validation checks confirm the exact pre-intervention match, the unchanged industry-demand process, the removal of Country B supply, foreign sourcing by Country B buyers, and the change in the ranking of partitioning schemes after the intervention.

The intervention is a deliberately severe structural stress test. It is not an empirically calibrated disruption or economic forecast.

### Controlled-prototype outputs

```text
thesis_partitioning/controlled/output/
├── tables/
│   ├── scenario_configurations.csv
│   ├── scenario_checks_summary.csv
│   ├── partitioning_scheme_results_summary.csv
│   ├── factorial_contrasts_summary.csv
│   ├── non_intervention_horizon_robustness.csv
│   ├── regional_supply_disruption_robustness.csv
│   ├── regional_supply_disruption_mechanism_summary.csv
│   ├── regional_supply_disruption_counterfactual.csv
│   ├── regional_supply_disruption_validation.csv
│   └── supplier_turnover_summary.csv
└── figures/
    ├── average_cross_partition_share.png
    └── regional_supply_disruption_time_series.png
```

The tables contain the scenario settings, realised scenario checks, partitioning-scheme results, paired comparisons, horizon checks, intervention results, and validation checks. Existing CSV and PNG files in these folders are replaced when the application is rerun.

## Direct Oxford/INET application

### Repository version and configuration

The reported results use the `macro-main` main branch at commit:

```text
153064776488a621a067c717066078a432c6d3cb
```

The commit is dated 23 April 2026.

The application uses:

- France, Canada, and the United States as model countries;
- Rest of World as an additional source region;
- 43 detailed industries;
- one representative firm per industry in each model country;
- data-preparation seed 0;
- simulation seeds 0 to 4;
- 120 timesteps per simulation;
- cumulative checkpoints at 12, 24, 36, 60, 90, and 120 timesteps;
- four country/source-region partitions, 43 industry partitions, and 172 country–industry partitions.

For selected preprocessing inputs that are unavailable or unsupported for Canada and the United States, France is used as a proxy. The country labels should therefore not be interpreted as supporting empirical comparisons between the represented economies.

A prepared `DataWrapper` cache is created during the first run and reused in later runs. A fresh object is loaded from this fixed cache for each simulation seed. In the tested configuration, the goods-market clearing procedure adds no separate random draw; seed variation can arise from other model processes that affect the states and purchase plans entering the market. Delete the cache before rerunning the application after changes to the repository version, raw data, selected countries, industries, or data-preparation settings.

### Dependency extraction

After each simulated period, the application reads realised purchases of intermediate and capital inputs produced by the default goods-market clearing process.

Positive purchase quantities are aggregated into directed dependencies from source-region–industry groups to buyer-country–industry groups. The edge weight is the total realised purchase quantity for the group pair during the timestep.

The extraction checks the expected array dimensions and rejects non-finite or negative purchase values before indicators are calculated.

### Oxford/INET outputs

```text
thesis_partitioning/oxford_inet/output/
├── cache/
│   └── datawrapper_fra_can_usa_detailed_industries.pkl
├── tables/
│   ├── partitioning_scheme_results_summary.csv
│   └── horizon_robustness.csv
└── figures/
    ├── average_cross_partition_quantity_share.png
    └── cumulative_cross_partition_quantity_share.png
```

The summary table compares the three partitioning schemes across five simulation seeds. The horizon table reports cumulative results and ranking consistency across the six checkpoints.

## Main calculations

In the controlled prototype, dependencies are weighted by realised transaction count. The primary alignment indicator is the percentage of transactions whose seller and buyer are assigned to different partitions.

In the Oxford/INET application, dependencies are weighted by realised purchase quantity. The corresponding indicator is the percentage of represented purchase quantity crossing partition boundaries.

The applications also calculate group-level cross-partition involvement, changes over time, and edge retention. Edge retention is the percentage of currently active dependency edges that were also active in the preceding timestep. The first timestep has no retention value.

For the controlled prototype, the following identities are checked at every timestep:

```text
Cross-partition transactions under the country-based scheme
    = 100% - Domestic transactions

Cross-partition transactions under the industry-based scheme
    = 100% - Same-industry transactions
```

For the Oxford/INET complete-horizon results, timestep-level percentages are first averaged within each simulation seed and then across the five seeds. The application ranks partitioning schemes by their percentage of cross-partition purchase quantity. Equal values receive the same dense rank.

## Package files

The main files in each application have the following roles:

- `config.py`: configuration, labels, paths, and validation;
- `experiment.py`: experiment coordination;
- `simulation.py` or `runner.py`: simulation execution;
- `matching.py` or `extraction.py`: dependency-generating or extraction logic;
- `indicators.py`: indicator calculations;
- `summaries.py` and `tables.py`: result aggregation and table creation;
- `figures.py`: figure creation;
- `outputs.py`: output-folder and file handling;
- `run.py`: module entry point;
- `controlled/supplier_turnover.py`: supplier-relation turnover analysis (v1.1.0).

## Scope and interpretation

The controlled prototype uses generic countries, industries, parameters, and a deliberately severe intervention. It supports controlled comparison of dependency-generating conditions but does not reproduce the Oxford/INET model or estimate empirical economic effects.

The direct Oxford/INET application covers one dependency channel: firm purchases of intermediate and capital inputs in the goods market. It uses an aggregated reduced-sample representation and does not preserve individual supplier identities or the complete dependency structure of the model.

Transaction counts and purchase quantities are structural dependency weights. They do not measure communication volume, message frequency, synchronisation overhead, processor workload, memory use, migration cost, or execution time. The results support structural comparison of candidate partitioning schemes but do not establish runtime performance, computational efficiency, or the partitionability of the complete Oxford/INET model.


</details>

---

## License & Citation

This codebase and dataset are released under the **MIT License** (see `LICENSE`). If you use these materials, please cite both the accompanying manuscript and the archived Zenodo release (see `CITATION.cff`).
