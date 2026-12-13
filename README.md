# PCRL charger placement in U.S. urban centers

This repository evaluates **PCRL**, a reinforcement-learning method for placing electric-vehicle charging stations in urban road
networks (von Wahl et al., KDD 2022; [code](https://github.com/ashusao/PCRL)), on reconstructions of the paper's four German areas
and on six new areas in Chicago and New York. It has three implementations:

| | What it is | Areas |
|---|---|---|
| **Implementation 1** | The released method, unchanged in behaviour (defects included), with the paper's baselines rebuilt and extra controls | 4 German + 6 US |
| **Implementation 1-M** | Implementation 1 with only the budget leak fixed (each station owns its chargers), as the reference for Implementation 2 | 4 German + 6 US |
| **Implementation 2** | The remaining defects fixed, and a scoring model closer to U.S. driving: road-network distances, posted road speeds, demand-weighted benefit, plus an independent check on jobs-based (LODES) demand | 6 US |

Each implementation runs the paper's two experiments: extending the existing chargers (Experiment 1) and placing chargers from
scratch (Experiment 2), with 3 training seeds per configuration.

## Quick start

Requirements: Python 3.11, about 6 GB of disk (1.8 GB of raw data), and for the paper-style tables and composed maps a LaTeX
installation with `pdflatex` (TeX Live or [TinyTeX](https://yihui.org/tinytex/); found automatically if TinyTeX is not on the PATH).

    uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt     # or: python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
    .venv/bin/python run_all.py

`run_all.py` runs everything in order and stops at the first failing step. Every step can be interrupted and resumed: downloads,
datasets and finished training jobs are kept and skipped. A full run takes roughly a day on 8 cores, almost all of it DQN training.

    .venv/bin/python run_all.py --list                         # the stages and their commands
    .venv/bin/python run_all.py --workers 6                    # parallel training jobs (default up to 5; about 2 GB of memory each)
    .venv/bin/python run_all.py --from impl2                   # resume from a stage
    .venv/bin/python run_all.py --stages reports figures       # only these stages

| Stage | What it does | Main modules |
|---|---|---|
| `download` | Raw inputs into `data/raw/` (see Data) | `pipeline.download` |
| `prepare` | Road networks from the dated OpenStreetMap extracts, processed datasets, road geometry with speeds | `pipeline.networks`, `pipeline.build`, `pipeline.geometry` |
| `test` | Unit tests, including step-for-step equality with the released environment | `pytest tests` |
| `impl1` | Implementation 1: baselines, controls, PCRL; aggregated to `results/impl1/runs.csv` | `experiments.run`, `experiments.aggregate` |
| `impl1m` | Implementation 1-M trainings and one-rule controls | `experiments.run2 --impl1m` |
| `impl2` | Implementation 2: ablation ladder, final configuration, the paper's baselines rerun in the new model, controls | `experiments.run2` |
| `reports` | Markdown tables in `results/reports/` | `experiments.final_tables`, `report1m`, `report2` |
| `analysis` | Placement comparison, PCRL against one-rule controls, location-shuffle test | `experiments.figures2`, `experiments.analysis2` |
| `figures` | Paper-style tables, plan maps and study-area maps in `figures/` (see [figures/README.md](figures/README.md)) | `experiments.figures`, `figures2`, `tables2` |

## Data

`python -m pipeline.download` fetches every input (about 1.8 GB) into `data/raw/`; `--list` shows what is present, `--only pbf de us`
fetches one group. Nothing here is redistributed.

| Input | Germany | US |
|---|---|---|
| Roads, points of interest | Geofabrik OpenStreetMap extracts of 2022-01-01 (Niedersachsen, Sachsen) | Geofabrik extracts of 2026-01-01 (Illinois, New York) |
| Existing stations | Bundesnetzagentur charging-station register, stations in service by 2021-12-31 | AFDC public Level 2 and DC fast stations |
| Rent | Zensus 2022 net rent per district | ACS 2019-2023 median contract rent (B25058) / 80 m² / 1.08 USD per EUR |
| Home charging | Zensus 2022 share of detached houses | ACS B25024 units in structure, converted to buildings |
| Demand (proxy) | 0.6 · points of interest + 0.4 · residents (Zensus 2022) | same with ACS B01003; `*_lodes` variants use LODES 8 jobs (2022) instead of points of interest |
| Area selection | the paper's districts | Chicago community areas, New York 2020 neighbourhood tabulation areas, 2023 census tracts |

Two sources are live: AFDC is a current snapshot (the study used November 2026), so U.S. station sets can differ slightly; it uses the
NREL developer API (set `NREL_API_KEY`, otherwise the rate-limited `DEMO_KEY` is used). The Bundesnetzagentur keeps recent register
snapshots only; if the dated file has been withdrawn, `pipeline/download.py` explains how to substitute the current one.

The paper's trip data are proprietary, so demand, rent and home charging are reconstructions (details in `pipeline/build.py`).
Check against the paper: German nodes/edges 1951/4776, 1705/4119, 1917/4841, 1897/4572 (paper 1947/4766, 1707/4121, 1919/4849,
1897/4572); existing station nodes 53, 29, 30, 27 (paper 55, 50, 29, 27). Results are therefore compared with this reproduction,
not with the published tables.

Sources: OpenStreetMap contributors (ODbL) via Geofabrik; Bundesnetzagentur (CC BY 4.0); Statistische Ämter des Bundes und der
Länder, Zensus 2022; U.S. Census Bureau (ACS, TIGER/Line cartographic boundaries, LEHD LODES 8); U.S. Department of Energy,
Alternative Fuels Data Center; City of Chicago and NYC Department of City Planning open data.

## US study areas

Chosen by rule (`pipeline/select_areas.py`, result in `pipeline/us_areas.json`): each city's population is split into thirds by the
share of one-unit homes, and in each third the contiguous group of districts (1,600-2,300 junctions, like the paper's areas) closest
to the third's average density, jobs, junction density, detached and one-unit share and rent is taken. Charger counts are not used.
Low-density areas have 3-4 existing station nodes, so their scores (as % of the existing chargers) are very large; compare absolute
measures there.

## The implementations

**Implementation 1** keeps the released behaviour: shared charger lists, stale station capacity, assignment costs cached across
episodes, float16 observations divided by the budget, a reward only for a new best score, and the last-three-episodes checkpoint rule,
with the Stable-Baselines3 1.5.0 DQN defaults written out. Added, because the release does not define them: an Experiment 2 start
from an empty plan, the paper's baselines (Bounding & Optimising (+), BestBenefit, Highest Demand, Charger-based Greedy), 5 evaluation
episodes per policy, and controls (random actions, one fixed action every step, untrained and final networks). It uses
Stable-Baselines3 2.9 and Gymnasium; the environment is step-for-step equal to the released one (`tests/test_equivalence.py`),
training is not bit-identical.

**Implementation 1-M** fixes only the bookkeeping that lets PCRL spend more than the €5M budget:
- A1: each station owns its chargers (released: stations with the same default configuration share one list, so one "increase" adds a charger to all of them and pays once);
- A2: station capacity, radius, service rate and assignment are recomputed whenever chargers change;
- A3: a relocation refunds exactly what it removes.

**Implementation 2** adds, one at a time on an ablation ladder (rungs r0-r6):
- A4: observations scaled so the network sees demand; A5: a reward for every step's score change; A6: checkpoints chosen by evaluation episodes;
- B1: distances along the directed OpenStreetMap drive network; B2: travel times from posted road speeds (free flow);
- B3: benefit weighted by each junction's demand; B4: every plan also scored with LODES (jobs-based) demand that no method trains on.

The paper's four baselines are rerun inside Implementation 2's model (`pcrl2/paper_baselines.py`); with the paper's model they
reproduce Implementation 1's plans (`tests/test_impl2.py`). Every plan is scored on three yardsticks: the paper's score,
Implementation 2's score, and Implementation 2's score with LODES demand (`pcrl2/evaluate.py`).

## Layout

| Path | What |
|---|---|
| `run_all.py` | the whole study in one command |
| `pipeline/` | data download, study areas, road networks, processed datasets, road geometry |
| `pcrl/` | Implementation 1: fast environment equal to the released one, rebuilt baselines, DQN and controls, released and corrected accounting |
| `pcrl2/` | Implementation 1-M and 2: corrected environment, scoring models, road-network distances, paper baselines in the new model, evaluation |
| `experiments/` | job runners, reports, analysis and figure scripts |
| `tests/` | unit tests and the equivalence test against the released code |
| `reference/pcrl_upstream/` | the released PCRL code, unmodified (MIT licence, commit in `UPSTREAM_COMMIT`) |
| `figures/` | generated figures (empty in the repository) |
| `data/`, `results/` | downloaded and generated data, results and reports (not in the repository) |

## Citation

This work builds on:

> Leonie von Wahl, Nicolas Tempelmeier, Ashutosh Sao, and Elena Demidova. 2022. Reinforcement Learning-based Placement of Charging
> Stations in Urban Road Networks. In *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '22)*.
> https://doi.org/10.1145/3534678.3539154

## Licence

MIT (see [LICENSE](LICENSE)). The released PCRL code in `reference/pcrl_upstream/` keeps its own MIT licence. The data are not part of
this repository; `pipeline.download` fetches them from their sources under those sources' terms (see Data).
