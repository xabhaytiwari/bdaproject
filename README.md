# Demand and Tipping Behaviour in NYC Taxi Trips

## Setup
Needs Python 3.10+ and Java 17 or 21. Use Linux, macOS or WSL (plain Windows Spark needs extra winutils setup).

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

## Run
Trial on 2 months first:

    BDA_START=2024-01 BDA_END=2024-02 python run_all.py

Full run (default 2023-01 to 2025-12):

    BDA_DRIVER_MEM=10g python run_all.py

Re-run selected steps: `python run_all.py 5 6`. Set BDA_DRIVER_MEM below your RAM.
Keep the same BDA_START/BDA_END for all steps and use an empty `data/clean` when narrowing the range.

## Steps and outputs
| Step | Proposal | Main tables (outputs/tables) | Main figures (outputs/figures) |
|---|---|---|---|
| 1 download | Data | - | - |
| 2 clean | Phase 1 | data_quality_log | - |
| 3 eda | RQ1 | trips_by_* | hourly, daily, heatmap, zones, distributions, map |
| 4 events | RQ2 | daily_context, event_effects | event_effects |
| 5 cluster | RQ3 | kmeans_k_selection, cluster_profiles | k selection, profiles, hours |
| 6 tips | RQ4 | tip_correlations, tip_model_metrics | tip_by_*, importance |
| 7 benchmark | Section 7 | benchmark | bench_* |

## Method notes to put in the report
- Cleaning thresholds are choices made in `s02_clean.py`;
- Tip % = tip / (total - tip) on card trips (payment_type 1) only; Flex Fare (0) and cash are excluded.
  What the suggested tip is computed on can differ by vendor, so vendorid is a feature.
- k is picked by best silhouette; check the profiles and override with `python src/s05_cluster.py --k 5`.
- Clustering fits and tip models use samples (`--sample`); say so in the report.
- Event effects are associations against a same-month, same-weekday median, not causal estimates.
- Benchmarks are local mode on one machine: record CPU, RAM and disk. Close other apps while timing.
- Record the date you downloaded the data (reference [1]).
