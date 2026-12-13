"""results/reports/performance_tables.md: paper's published numbers, our German reconstruction runs, our US runs, in the paper's layout.   python -m experiments.final_tables"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from experiments.aggregate import ROOT, collect, NAMES
DE = ["hannover_1", "hannover_2", "dresden_1", "dresden_2"]
US = ["chicago_dense", "chicago_middle", "chicago_low", "newyork_dense", "newyork_middle", "newyork_low"]
TITLE = {"hannover_1": "Hannover I", "hannover_2": "Hannover II", "dresden_1": "Dresden I", "dresden_2": "Dresden II", "chicago_dense": "Chicago dense", "chicago_middle": "Chicago middle",
         "chicago_low": "Chicago low", "newyork_dense": "New York dense", "newyork_middle": "New York middle", "newyork_low": "New York low"}
C = ["score", "benefit", "wait", "travel", "charging", "travel_max", "wait_max"]
_p = lambda *v: dict(zip(C, v))
E = {"existing": None}
PAPER = {
 "hannover_1": {"existing": _p(100,100,100,100,100,7.27,32.38), "bounding_optimising_plus": _p(284,171,47,91,85,7.27,22.46), "best_benefit": _p(268,164,49,92,87,7.27,22.46), "highest_demand": _p(233,143,39,81,80,7.27,21.83), "charger_greedy": _p(17,136,80,98,123,7.27,22.46), "pcrl": _p(376,202,18,57,80,5.93,8.11)},
 "hannover_2": {"existing": _p(100,100,100,100,100,15.94,13.96), "bounding_optimising_plus": _p(353,204,61,87,78,15.94,13.96), "best_benefit": _p(329,195,63,86,88,15.94,13.96), "highest_demand": _p(262,155,36,70,82,15.62,7.42), "charger_greedy": _p(145,121,100,100,101,15.94,13.96), "pcrl": _p(428,222,10,46,69,15.63,1.37)},
 "dresden_1": {"existing": _p(100,100,100,100,100,27.30,42.52), "bounding_optimising_plus": _p(917,454,16,55,78,22.17,14.13), "best_benefit": _p(849,426,17,54,94,22.17,14.62), "highest_demand": _p(741,371,9,44,89,23.44,8.43), "charger_greedy": _p(276,185,85,81,141,22.75,34.0), "pcrl": _p(1016,497,6,26,92,21.40,0.83)},
 "dresden_2": {"existing": _p(100,100,100,100,100,7.75,42.29), "bounding_optimising_plus": _p(572,296,25,79,66,7.75,24.41), "best_benefit": _p(542,283,25,80,71,7.75,24.41), "highest_demand": _p(420,221,15,72,62,6.06,15.35), "charger_greedy": _p(226,158,92,96,109,7.75,42.29), "pcrl": _p(914,442,3,28,56,3.51,0.35)}}
PAPER_T4 = {"existing": _p(100,100,100,100,100,14.56,32.79), "bounding_optimising_plus": _p(458,247,3,201,30,17.57,0.65), "best_benefit": _p(421,231,8,182,43,17.50,2.14), "highest_demand": _p(322,178,6,127,46,14.50,1.50), "charger_greedy": _p(26,66,78,574,64,26.13,21.63), "pcrl": _p(710,350,6,38,66,11.24,0.59)}
MAIN = ["existing", "bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy", "pcrl"]
MORE = ["pcrl_final", "pcrl_untrained", "random", "rule0", "rule1", "rule2", "alternate", "best_benefit_marginal", "charger_greedy_22"]
LABEL = dict(NAMES, pcrl="**PCRL** (released checkpoint rule)", charger_greedy="Charger-based Greedy (50 kW)")
HEAD = {"score": "score %", "benefit": "benefit %", "wait": "wait %", "travel": "travel %", "charging": "charging %", "travel_max": "travel max min", "wait_max": "wait max min", "uncovered": "uncovered %",
        "travel_mean": "travel mean min", "stations": "stations", "cost": "cost M€", "inb": "runs in budget %"}
DEC = {"travel_max": 2, "wait_max": 2, "uncovered": 1, "travel_mean": 2}
BAD = 1e5                                               # beyond this a station is saturated (its waiting time is set to 1e6 h)


def per_seed(df, exp, ds, acc):
    h = df[(df.exp == exp) & (df.dataset == ds) & (df.accounting == acc)].copy()
    h["cost"] = h["cost"] / 1e6
    h["inb"] = 100.0 * h["within_budget"].astype(float)
    g = h.groupby(["algo", "seed"])
    out = g[list(HEAD)].median(numeric_only=True)                                    # median over the 5 evaluation episodes
    out["inb"] = g["inb"].mean()                                                     # share of episodes whose installed chargers cost at most 5 M€
    return out


def cell(v, c):
    v = v[~np.isnan(v)]
    if not len(v): return "-"
    if np.abs(v).max() > BAD:
        ok = v[np.abs(v) <= BAD]
        return f"collapsed {len(v) - len(ok)}/{len(v)}" + (f"; else {np.median(ok):.{DEC.get(c, 0)}f}" if len(ok) else "")
    d = 2 if c == "cost" else DEC.get(c, 0)
    s = f"{np.median(v):.{d}f}"
    return s if len(v) == 1 or v.max() - v.min() < 10 ** -d else f"{s} [{v.min():.{d}f}, {v.max():.{d}f}]"


def block(df, exp, ds, acc, algos, cols):
    p = per_seed(df, exp, ds, acc); out = []
    for a in algos:
        if a not in p.index.get_level_values(0): continue
        out.append([LABEL[a]] + [cell(p.loc[a][c].values.astype(float), c) for c in cols])
    return pd.DataFrame(out, columns=["Algorithm"] + [HEAD[c] for c in cols]).to_markdown(index=False) if out else "(no runs)"


def overview(df):
    med = lambda exp, ds, a: np.median(per_seed(df, exp, ds, "released").loc[a]["score"].values)
    t1 = pd.DataFrame([[LABEL[a].replace(" (released checkpoint rule)", "")] + [x for ds in DE for x in (PAPER[ds][a]["score"], round(med(1, ds, a)))] for a in MAIN],
                      columns=["Algorithm"] + [f"{TITLE[d]} {k}" for d in DE for k in ("paper", "ours")])
    t2 = pd.DataFrame([[LABEL[a].replace(" (released checkpoint rule)", ""), round(np.mean([PAPER[d][a]["score"] for d in DE])), round(np.mean([med(1, d, a) for d in DE])),
                        PAPER_T4[a]["score"], round(np.mean([med(2, d, a) for d in DE]))] for a in MAIN],
                      columns=["Algorithm", "Exp 1 mean, paper", "Exp 1 mean, ours", "Exp 2 mean, paper (Table 4)", "Exp 2 mean, ours"])
    extra = MAIN + ["random", "rule2", "best_benefit_marginal", "charger_greedy_22", "pcrl_untrained", "pcrl_final"]
    def us(exp): return pd.DataFrame([[LABEL[a]] + ["collapsed" if abs(med(exp, d, a)) > BAD else round(med(exp, d, a)) for d in US] for a in extra], columns=["Algorithm"] + [TITLE[d] for d in US])
    rows = []
    for exp in (1, 2):
        for d in DE + US:
            b = max(MAIN[1:-1], key=lambda a: med(exp, d, a)); p = per_seed(df, exp, d, "released").loc["pcrl"]["score"].values
            pb = {a: PAPER[d][a]["score"] for a in MAIN} if exp == 1 and d in DE else None
            if pb: pbb = max(MAIN[1:-1], key=lambda a: pb[a])
            rows.append([f"Exp {exp}", TITLE[d], round(np.median(p)), f"{LABEL[b].replace('Bounding&Optimising', 'B&O').replace(' (50 kW)', '')} {round(med(exp, d, b))}", f"{np.median(p) / med(exp, d, b):.2f}", f"{int((p > med(exp, d, b)).sum())}/3",
                         f"{pb['pcrl'] / pb[pbb]:.2f}" if pb else "", round(med(exp, d, "random")), round(med(exp, d, "rule2")), round(med(exp, d, "best_benefit_marginal")), round(100 * df[(df.exp == exp) & (df.dataset == d) & (df.algo == "pcrl") & (df.accounting == "corrected")].within_budget.mean())])
    t3 = pd.DataFrame(rows, columns=["", "Area", "PCRL score", "best published-baseline rebuild", "PCRL / best", "PCRL seeds above it", "same ratio in paper", "random actions", "increase by benefit only", "BestBenefit (marginal)", "PCRL runs in budget %"])
    o = ["\n# Overview (scores only, released accounting)\n", "Scores are % of each area's existing plan. Details and the corrected accounting are in the parts below.\n",
         "\n### O1. German areas, incremental: paper vs ours\n\n" + t1.to_markdown(index=False) + "\n", "\n### O2. German means: paper vs ours\n\n" + t2.to_markdown(index=False) + "\n",
         "\nExcept for Charger-based Greedy, the means in O2 match closely. Individual areas in O1 do not: PCRL is between 29% below and 74% above the paper, so the agreement of the means may be partly a coincidence.\n",
         "\n### O3. US areas, incremental (Experiment 1)\n\n" + us(1).to_markdown(index=False) + "\n", "\n### O4. US areas, from scratch (Experiment 2)\n\n" + us(2).to_markdown(index=False) + "\n",
         "\nChicago middle/low and New York low have 3, 3 and 4 existing station nodes, so their percentages are very large. Compare them by absolute metrics (Part C).\n",
         "\n### O5. PCRL against the best rebuilt baseline, and against controls\n\n" + t3.to_markdown(index=False) + "\n",
         "\n'PCRL seeds above it' counts training seeds (median of 5 evaluation episodes) above the baseline. 'Same ratio in paper' is the paper's PCRL score divided by its best baseline score in that area. 'Increase by benefit only' always plays the same action and has no learning. "
         "'Runs in budget' uses the cost of the chargers actually installed: the released environment can install some without charging for them.\n"]
    return "\n".join(o)


def paper_block(rows):
    return pd.DataFrame([[LABEL[a].replace(" (released checkpoint rule)", "")] + [(f"{rows[a][c]:.2f}" if c in DEC else rows[a][c]) for c in C] for a in MAIN], columns=["Algorithm"] + [HEAD[c] for c in C]).to_markdown(index=False)


def mean_block(df, exp, dss, acc, algos, cols):
    out = []
    for a in algos:
        vals = []
        for ds in dss:
            p = per_seed(df, exp, ds, acc)
            if a in p.index.get_level_values(0): vals.append(p.loc[a][cols].median())
        if not vals: continue
        m = pd.DataFrame(vals); row = [LABEL[a]]
        for c in cols:
            v = m[c].dropna(); bad = (v.abs() > BAD).sum()
            row.append(f"{bad}/{len(v)} areas collapsed" if bad else f"{v.mean():.{2 if c == 'cost' else DEC.get(c, 0)}f}" if len(v) else "-")
        out.append(row)
    return pd.DataFrame(out, columns=["Algorithm"] + [HEAD[c] for c in cols]).to_markdown(index=False) if out else "(no runs)"


def main(path=None):
    df = collect(); df = df[~df.dataset.str.contains("_lodes")]
    ABS = ["uncovered", "travel_mean", "travel_max", "wait_max", "stations", "cost", "inb"]
    o = []
    w = o.append
    w("# Performance tables, Implementation 1\n")
    w("Part A: the paper's published numbers. Part B: our runs on the reconstructed German areas. Part C: our runs on the US areas. Same layout in all three.\n")
    w("**Reading the tables.** Percentages are relative to each area's own existing chargers (existing = 100; score and benefit higher is better, wait/travel/charging lower is better). Max columns are minutes. "
      "Deterministic baselines have one value. Random actions and PCRL show the median over 3 training seeds (each the median of 5 evaluation episodes) and [min, max]. "
      "PCRL is the network chosen by the released checkpoint rule. 'Collapsed' means at least one station saturated: the released code then sets its wait to 1,000,000 h, so percentages are meaningless. "
      "Part A and B are not expected to match: the inputs are reconstructed (see README). Compare part C with part B.\n")
    w("Columns in the paper's layout use the **released accounting** (what the released test script prints). 'More detail' tables use the **corrected accounting** (capacity, coverage and queues recomputed from the chargers actually installed).\n")
    w(overview(df))
    w("\n# Part A. Paper\n")
    for ds in DE: w(f"\n### A1. {TITLE[ds]}, incremental (paper Tables 2-3)\n\n" + paper_block(PAPER[ds]) + "\n")
    w("\n### A2. Mean of the four areas, from scratch (paper Table 4)\n\n" + paper_block(PAPER_T4) + "\n")
    w("\nBounding&Optimising found no valid solution in the paper and none here. The paper's Charger-based Greedy scores for Hannover I (17) and Table 4 (26) do not follow from its own component columns (176 and -83).\n")
    for part, dss in (("B", DE), ("C", US)):
        w(f"\n# Part {part}. {'Our runs, reconstructed German areas' if part == 'B' else 'Our runs, US areas'}\n")
        for exp, label in ((1, "incremental (Experiment 1)"), (2, "from scratch (Experiment 2)")):
            for ds in dss:
                w(f"\n### {part}{exp}. {TITLE[ds]}, {label}\n\n" + block(df, exp, ds, "released", MAIN, C) + "\n")
                w(f"\nMore detail (corrected accounting), with controls:\n\n" + block(df, exp, ds, "corrected", MAIN + MORE, ["score"] + ABS) + "\n")
            w(f"\n### {part}{exp}. Mean over the {len(dss)} areas, {label}\n\nReleased accounting:\n\n" + mean_block(df, exp, dss, "released", MAIN, C) + "\n\nCorrected accounting, with controls:\n\n" + mean_block(df, exp, dss, "corrected", MAIN + MORE, ["score"] + ABS) + "\n")
    path = path or os.path.join(ROOT, "results", "reports", "performance_tables.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(o)); print("wrote", path, len(o))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
