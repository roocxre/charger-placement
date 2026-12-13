# Figures

This folder is empty in the repository; `python run_all.py` (stages `analysis` and `figures`) fills it from the results.
Tables and the composed plan maps are typeset with LaTeX, so they need `pdflatex` on the PATH (with the `libertine`, `booktabs`, `multirow`, `caption`, `subcaption` and `standalone` packages, e.g. TeX Live or TinyTeX); everything else uses Matplotlib only.

Implementation 1: `python -m experiments.figures` (tables, maps, areas; about 2 minutes).
Every item is a PDF (vector, for LaTeX or Keynote) and a 300 dpi PNG. Tables and plan maps also come as `*_nocaption`, for documents that carry their own caption.
Values: released accounting, median of 3 training seeds (each the median of 5 evaluation episodes), as in results/reports/performance_tables.md.

## Tables (`tables/`), set like the paper's (ACM template, Libertine, booktabs)

| File | Matches | Content |
|---|---|---|
| paper_table2_hannover, paper_table3_dresden, paper_table4_mean_exp2 | Tables 2, 3, 4 | The paper's published numbers, retypeset for side-by-side slides |
| ours_table1_datasets_de | Table 1 | Our German reconstruction next to the paper's statistics |
| ours_table1_datasets_us | Table 1 | US areas |
| ours_exp1_hannover, ours_exp1_dresden | Tables 2, 3 | Our runs, incremental case |
| ours_exp1_chicago, ours_exp1_newyork | Tables 2, 3 | US, incremental case |
| ours_exp2_{hannover,dresden,chicago,newyork} | (per area, not in paper) | Non-incremental case per area |
| ours_mean_exp2_de, ours_mean_exp2_us | Table 4 | Mean, non-incremental case |
| ours_mean_exp1_de, ours_mean_exp1_us | (Table 4 layout) | Mean, incremental case |
| compare_paper_vs_ours_exp1_score, compare_paper_vs_ours_exp2_mean | (new) | Paper against ours, scores |
| ours_pcrl_vs_controls | (new) | PCRL against final/untrained network, random actions, one fixed action, B&O+ |
| limitation_pcrl_budget | (new) | For the limitations slide: PCRL episodes within the €5M budget, highest cost |

Bold marks the best value per column, excluding Existing Charging, ties included (the same rule reproduces the paper's bold cells).

## Charging plans (`maps/`), like Figure 3

`<area>_exp1` (incremental) and `<area>_exp2` (from scratch) for all 10 areas: (a) Existing Charging, (b) Bounding&Optimising +, (c) BestBenefit,
(d) Highest Demand, (e) Charger-based Greedy, (f) PCRL. Circle size is the station's capacity. Single panels are in `maps/panels/`.
PCRL shows the seed with the median score and, within it, the evaluation episode with the median score. `maps/plans_shown.csv` lists the station count and score of each plan drawn.
In Experiment 2, panel (a) shows the existing chargers for reference.

## Study areas (`areas/`), like Figure 2

`hannover_areas`, `dresden_areas`, `chicago_areas`, `newyork_areas`: each area's road network in colour over all drive roads of the city (main roads darker),
from the same dated OpenStreetMap extracts. The paper used a map-tile background; the blank strip at the left of the New York map is New Jersey, which the New York State extract does not include.

## Implementation 1-M and Implementation 2 (`impl1m/`, `impl2/`, `compare/`)

Regenerate with `python -m experiments.figures2` (maps, compare, controls) and `python -m experiments.tables2` (tables). Every table comes as PDF and 300 dpi PNG, with and without caption, like Implementation 1's.
The folders above (`tables/`, `maps/`, `areas/`) are Implementation 1's.

| Folder | Content |
|---|---|
| `impl1m/tables/` | Paper-style tables (`python -m experiments.tables2`), **Implementation 1 against 1-M**, paper score (corrected accounting), all 10 areas: `exp<e>_<city>` (Tables 2–3 layout: existing, the four baselines, which are the same plans in both, then PCRL 1 and PCRL 1-M, with the money spent), `mean_exp<e>_de` / `_us` (Table 4 layout), `pcrl_vs_controls` (PCRL 1 and 1-M against the one-rule controls in 1-M's environment), `budget` (PCRL episodes within €5M, highest cost) |
| `impl2/tables/` | **Implementation 1-M against Implementation 2**, 6 US areas: `exp<e>_<city>` (every baseline and PCRL in both, on Implementation 2's model, plus paper and LODES scores), `mean_exp<e>_us`, `success` (the success criterion: Implementation 2 ÷ 1-M for the best baseline and PCRL), `pcrl_vs_controls` (each implementation in its own environment), `location_shuffle` (the same plans with their new stations moved to random junctions, rescored) |
| `impl1m/maps/` | Figure 3 style plans, all 10 areas: existing, the four baselines (Implementation 1's plans, unchanged in 1-M), PCRL 1-M (median seed, median episode; paper score). `plans_shown.csv` lists each plan drawn |
| `impl2/maps/` | The same for the 6 US areas: the four baselines rerun in Implementation 2's model, PCRL Implementation 2 (picked on Implementation 2's score) |
| `impl2/analysis/seed_advantage` (and `_lodes`, `_paper`; `python -m experiments.tables2 seed_advantage_tables`) | PCRL Implementation 2 against 1-M seed by seed: Δ of the median seeds, each implementation's seed range, and how many of the 3 × 3 seed pairs Implementation 2 wins (9/9 = clearly ahead, one-sided p = 0.05) |
| `impl2/analysis/controls_exp1`, `controls_exp2` | PCRL (both implementations) against the five one-rule controls and random actions, as % of the best rule |
| `compare/density_<area>_exp<e>` | Where the capacity goes: smoothed kW per km² for each method, 1-M, Implementation 2 and their difference. PCRL is the mean of 3 seeds × 5 episodes (Exp. 1: new capacity only) |
| `compare/demand_profile_exp<e>` | Share of kW by the demand decile of the junction it sits on; random siting gives 10% per decile |
| `compare/station_size_exp<e>` | Chargers per station, all US areas |
| `compare/seed_overlap` | How much of one PCRL seed's new kW lies within 100 m of another seed's stations, against the same plans with their new stations at random junctions |

Colours: Implementation 1-M blue, Implementation 2 orange (the validated first two categorical slots). Differences use a blue–grey–orange scale with grey at zero.
