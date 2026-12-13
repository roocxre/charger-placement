"""Tables from results/impl1: one CSV with every run, and Markdown tables per dataset and experiment.

  python -m experiments.aggregate            -> results/impl1/runs.csv, results/impl1/tables.md

German rows here are OUR reconstructions and are the reference for US results; the published numbers are shown only as context.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "impl1")
PCRL = {"untrained": "pcrl_untrained", "released_best": "pcrl", "final": "pcrl_final"}
NAMES = {"existing": "Existing Charging", "bounding_optimising": "Bounding&Optimising", "bounding_optimising_plus": "Bounding&Optimising+", "best_benefit": "BestBenefit",
         "best_benefit_marginal": "BestBenefit (marginal)", "highest_demand": "Highest Demand", "charger_greedy": "Charger-based Greedy (50 kW)", "charger_greedy_22": "Charger-based Greedy (22 kW)",
         "random": "control: random actions", "alternate": "control: alternate benefit/demand", "rule0": "control: create by benefit", "rule1": "control: create by demand",
         "rule2": "control: increase by benefit", "rule3": "control: increase by demand", "rule4": "control: relocate",
         "pcrl_untrained": "control: untrained network", "pcrl": "PCRL (last saved best)", "pcrl_final": "PCRL (final network)"}
ORDER = list(NAMES)
METRICS = ["score", "benefit", "wait", "travel", "charging", "travel_max", "wait_max", "uncovered", "stations", "chargers", "saturated", "raw_benefit", "raw_travel", "raw_charging", "raw_wait"]


def weak_total(ds):
    n = pd.read_csv(os.path.join(ROOT, "data", "processed", ds, "nodes.csv"))
    return float((n.demand * (1 - 0.1 * n.home)).sum())


def collect():
    from experiments.run import DATASETS
    from pcrl.instance import data_hash
    rows, weak = [], {}
    for f in sorted(glob.glob(os.path.join(RES, "*", "exp*", "*.json"))):
        d = json.load(open(f))
        if d["dataset"].replace("_lodes", "") not in DATASETS:
            continue                                    # earlier hand-picked US areas
        if d.get("data") != data_hash(d["dataset"]):
            continue                                    # made from older data
        weak.setdefault(d["dataset"], weak_total(d["dataset"]))
        for key, algo in ([("runs", d["algo"])] if "runs" in d else PCRL.items()):
            for e, r in enumerate(d.get(key) or []):
                for acc in ("released", "corrected"):
                    rows.append(dict(dataset=d["dataset"], exp=d["exp"], algo=algo, seed=d["seed"], episode=e, accounting=acc,
                                     cost=r["cost"], within_budget=r["within_budget"], travel_mean=60 * r[acc].get("raw_travel", np.nan) / weak[d["dataset"]],
                                     **{m: r[acc].get(m, np.nan) for m in METRICS}))
            if d.get("valid") is False:
                rows.append(dict(dataset=d["dataset"], exp=d["exp"], algo=algo, seed=0, episode=0, accounting="released", score=np.nan))
    return pd.DataFrame(rows)


def table(df):
    # mean over evaluation episodes first, then mean and spread over seeds
    s = df.groupby(["algo", "seed"])[METRICS + ["cost", "travel_mean"]].mean().groupby("algo")
    m, sd = s.mean(), s.std()
    out = pd.DataFrame({"Algorithm": [NAMES[a] for a in ORDER if a in m.index]})
    idx = [a for a in ORDER if a in m.index]
    fmt = lambda a, c, n=0: "-" if np.isnan(m.loc[a, c]) else f"{m.loc[a, c]:.{n}f}" + (f" ± {sd.loc[a, c]:.{n}f}" if sd.loc[a, c] == sd.loc[a, c] and sd.loc[a, c] > 0 else "")
    for c, n in (("uncovered", 1), ("travel_mean", 2), ("travel_max", 2), ("wait_max", 2), ("stations", 0), ("score", 0), ("benefit", 0), ("wait", 0), ("travel", 0), ("charging", 0)):
        out[c] = [fmt(a, c, n) for a in idx]
    out["cost M€"] = [fmt(a, "cost", 0) if np.isnan(m.loc[a, "cost"]) else f"{m.loc[a, 'cost'] / 1e6:.2f}" for a in idx]
    return out


def main():
    df = collect()
    if df.empty:
        sys.exit("no results yet")
    df.to_csv(os.path.join(RES, "runs.csv"), index=False)
    with open(os.path.join(RES, "tables.md"), "w") as f:
        f.write("# Implementation 1 results\n\nPercentages are relative to each area's existing plan (score, benefit: higher is better). ± is the spread over seeds.\nAbsolute columns come first (uncovered % of junctions, mean and maximum travel minutes, maximum wait minutes, stations): the low-density US areas have only 3-4 existing stations, so % of existing is not comparable between areas.\n")
        for (exp, acc), g in df.groupby(["exp", "accounting"]):
            for ds, h in g.groupby("dataset"):
                f.write(f"\n## Experiment {exp}, {ds}, {acc} accounting\n\n" + table(h).to_markdown(index=False) + "\n")
        f.write("\n## City averages (equal weight per population third), corrected accounting\n\n")
        c = df[(df.accounting == "corrected") & df.dataset.str.contains("_dense|_middle|_low") & ~df.dataset.str.contains("_lodes")].copy()
        if len(c):
            c["city"] = c.dataset.str.split("_").str[0]
            m = c.groupby(["city", "exp", "algo", "dataset"])[["uncovered", "travel_mean", "travel_max", "wait_max", "stations"]].mean().groupby(["city", "exp", "algo"]).mean().round(2).reset_index()
            m["algo"] = m.algo.map(NAMES)
            f.write(m.to_markdown(index=False) + "\n")
        # main output: how the unchanged method transfers. Released checkpoint rule, whatever it scores; rank among the paper's baselines.
        f.write("\n## Transfer: PCRL (released checkpoint rule) against the paper's baselines, per area\n\nrank 1 = best of PCRL and the paper's baselines (variants excluded). Corrected accounting. 'untrained' is the same network before any learning, 'random' is random actions.\n\n")
        pub = ["bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy"]
        rows = []
        for (exp, ds), h in df[df.accounting == "corrected"].groupby(["exp", "dataset"]):
            m = h.groupby(["algo", "seed"])[["score", "uncovered", "travel_mean", "wait_max"]].mean().groupby("algo").mean()
            if "pcrl" not in m.index: continue
            b = m.reindex(pub).dropna(how="all"); r = dict(exp=exp, dataset=ds, country="DE" if ds.startswith(("hann", "dres")) else "US")
            for c, best in (("score", "max"), ("uncovered", "min"), ("travel_mean", "min"), ("wait_max", "min")):
                v, t = m.loc["pcrl", c], b[c]
                r[c + "_rank"] = 1 + int((t > v).sum() if best == "max" else (t < v).sum()); r[c] = round(v, 2); r[c + "_best_baseline"] = round(getattr(t, best)(), 2)
                for k in ("pcrl_untrained", "random"):
                    if k in m.index: r[f"{c}_{k.replace('pcrl_', '')}"] = round(m.loc[k, c], 2)
            rows.append(r)
        f.write(pd.DataFrame(rows).T.to_markdown() if rows else "(no PCRL runs yet)")
        f.write("\n")
        # margins of PCRL over the best published-style baseline and the best control, same accounting
        f.write("\n## PCRL margin (score, percentage points)\n\n")
        rows = []
        for (exp, acc, ds), h in df.groupby(["exp", "accounting", "dataset"]):
            m = h.groupby(["algo", "seed"])["score"].mean().groupby("algo").mean()
            if "pcrl" not in m: continue
            base = m.reindex([a for a in ORDER if a.startswith(("bounding", "best_", "highest", "charger"))]).dropna()
            ctrl = m.reindex([a for a in ORDER if NAMES[a].startswith("control")]).dropna()
            rows.append(dict(exp=exp, accounting=acc, dataset=ds, pcrl=m["pcrl"], best_baseline=NAMES[base.idxmax()] if len(base) else "", over_baseline=m["pcrl"] - base.max(),
                             best_control=NAMES[ctrl.idxmax()] if len(ctrl) else "", over_control=m["pcrl"] - ctrl.max()))
        f.write(pd.DataFrame(rows).round(0).to_markdown(index=False) if rows else "(no PCRL runs yet)")
        f.write("\n")
    print("wrote", os.path.join(RES, "tables.md"), len(df), "rows")


if __name__ == "__main__":
    main()
