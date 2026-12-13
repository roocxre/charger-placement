"""Implementation 2 tables.   python -m experiments.report2   ->  results/impl2/runs.csv, results/reports/performance_tables_imp2.md

Every plan is scored on one yardstick (pcrl2.evaluate): the paper's score (Implementation 1 corrected accounting), the
Implementation 2 score (road network, demand-weighted benefit, POI demand) and the same with LODES demand.
Learned methods and random controls: median over 3 training seeds of the per-seed median over 5 evaluation episodes, [min, max].
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from pcrl2.config import ABLATION_AREAS, FINAL, LABEL, RUNGS, US

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "impl2")
RES1M = os.path.join(ROOT, "results", "impl1m")
TITLE = {"chicago_dense": "Chicago dense", "chicago_middle": "Chicago middle", "chicago_low": "Chicago low",
         "newyork_dense": "New York dense", "newyork_middle": "New York middle", "newyork_low": "New York low"}
BASE = ["bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy"]
NAME = {"existing": "Existing Charging", "bounding_optimising_plus": "Bounding&Optimising+, Impl. 1 / 1-M", "best_benefit": "BestBenefit, Impl. 1 / 1-M",
        "highest_demand": "Highest Demand, Impl. 1 / 1-M", "charger_greedy": "Charger-based Greedy, Impl. 1 / 1-M",
        "bounding_optimising_plus_imp2model": "Bounding&Optimising+, Impl. 2", "best_benefit_imp2model": "BestBenefit, Impl. 2",
        "highest_demand_imp2model": "Highest Demand, Impl. 2", "charger_greedy_imp2model": "Charger-based Greedy, Impl. 2",
        "pcrl_r0": "PCRL, Implementation 1", "pcrl_1m": "PCRL, Implementation 1-M (leak fixed)", "pcrl_r6": "PCRL, Implementation 2", "rule2_r6": "control: increase by benefit only",
        "random_r6": "control: random actions", "rule0_r6": "control: create by benefit only",
        "coverage_greedy_imp2": "coverage greedy", "score_greedy_imp2": "score greedy", "coverage_ilp_imp2": "coverage optimum (ILP)",
        "coverage_greedy_paper": "coverage greedy (paper model)", "score_greedy_paper": "score greedy (paper model)",
        "coverage_ilp_paper": "coverage optimum (ILP, paper model)", "rule2_r4": "control: increase by benefit only (paper model)",
        "random_r4": "control: random actions (paper model)"}
BAD = 1e5


def flat(ev, **keys):
    row = dict(keys, stations=ev.get("stations"), chargers=ev.get("chargers"), cost=ev.get("cost"), within_budget=ev.get("within_budget"))
    for suite in ("paper", "imp2", "lodes"):
        for k, v in (ev.get(suite) or {}).items():
            row[f"{suite}_{k}"] = v
        if ev.get("stations") == 0:                     # empty plan (Exp. 2: nothing built beat the empty start): scores 0 %, not dropped
            row.setdefault(f"{suite}_score", 0.0)
    return row


def collect():
    rows = []
    files = [(f, "") for f in glob.glob(os.path.join(RES, "*", "exp*", "*.json"))]
    files += [(f, "1m") for f in glob.glob(os.path.join(RES1M, "*", "exp*", "pcrl_*.json"))]       # Implementation 1-M
    for f, src in files:
        d = json.load(open(f))
        a, e = d["area"], d["exp"]
        if a not in US:
            continue
        if d["kind"] == "train":
            rung = "1m" if src else d["rung"]
            for tag, method in (("selected", f"pcrl_{rung}"), ("final", f"pcrl_{rung}_final"), ("untrained", f"pcrl_{rung}_untrained")):
                for k, ev in enumerate(d.get(tag) or []):
                    rows.append(flat(ev, area=a, exp=e, method=method, seed=d["seed"], episode=k,
                                     ckpt=(d["train"]["checkpoints"] or [0])[-1] if tag == "selected" else None,
                                     train_seconds=d["train"]["seconds"]))
        elif d["kind"] in ("control", "baseline", "paperbase"):
            for k, ev in enumerate(d.get("runs") or []):
                rows.append(flat(ev, area=a, exp=e, method=d["name"], seed=0, episode=k))
        else:
            for algo, evs in d["algos"].items():
                m = {"pcrl": "pcrl_r0", "pcrl_final": "pcrl_r0_final", "pcrl_untrained": "pcrl_r0_untrained"}.get(algo, algo)
                for k, ev in enumerate(evs):
                    rows.append(flat(ev, area=a, exp=e, method=m, seed=ev.get("seed", 0), episode=k))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "runs.csv"), index=False)
    return df


def per_seed(df, col):
    return df.groupby(["area", "exp", "method", "seed"])[col].median().reset_index()


def cell(v, d=0):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if not len(v):
        return "-"
    if np.abs(v).max() > BAD:
        return f"collapsed {int((np.abs(v) > BAD).sum())}/{len(v)}"
    s = f"{np.median(v):.{d}f}"
    return s if len(v) == 1 or v.max() - v.min() < 10 ** -d else f"{s} [{v.min():.{d}f}, {v.max():.{d}f}]"


def vals(ps, area, exp, method):
    return ps[(ps.area == area) & (ps.exp == exp) & (ps.method == method)].iloc[:, -1].values


def table(df, exp, areas, methods, cols, digits=None):
    out = []
    pss = {c: per_seed(df, c) for c in cols}
    for m in methods:
        row = [NAME.get(m, LABEL.get(m.replace("pcrl_", ""), m))]
        any_ = False
        for a in areas:
            for c in cols:
                v = vals(pss[c], a, exp, m)
                any_ |= len(v) > 0
                row.append(cell(v, (digits or {}).get(c, 0)))
        if any_:
            out.append(row)
    head = ["Method"] + [f"{TITLE[a]} {c.split('_', 1)[0]}" if len(cols) > 1 else TITLE[a] for a in areas for c in cols]
    return pd.DataFrame(out, columns=head).to_markdown(index=False)


def main():
    df = collect()
    df["inb"] = 100.0 * df.within_budget.astype(float)
    o = []
    w = o.append
    w("# Performance tables, Implementation 2 (US areas)\n")
    w("Every plan is scored three ways, whatever produced it: **paper** = the paper's score as Implementation 1 computes it (corrected accounting; "
      "straight lines at 23 km/h; every junction alike); **imp2** = Implementation 2's model (road-network distances and OpenStreetMap speeds, "
      "benefit weighted by demand, POI-based demand); **lodes** = the same with LODES (jobs-based) demand, which no method trained on. "
      "Scores are % of the area's existing chargers under the same model. Learned methods and random controls: median over 3 training seeds "
      "(each the median of 5 evaluation episodes) [min, max].\n")

    w("\n## 1. Ablation ladder (Experiment 1: extend existing chargers)\n")
    w("Each rung adds one change to the rung above. r0 is Implementation 1 (its plans rescored). Areas: one dense, one middle, one low.\n")
    rungs = ["pcrl_r0"] + [f"pcrl_{r}" for r in RUNGS]
    for col, what in (("paper_score", "paper score"), ("imp2_score", "Implementation 2 score"), ("lodes_score", "Implementation 2 score with LODES demand"), ("inb", "evaluation episodes within budget (%)")):
        w(f"\n### 1.{['paper_score','imp2_score','lodes_score','inb'].index(col) + 1} {what}\n\n" +
          table(df, 1, ABLATION_AREAS, rungs, [col]) + "\n")
    if "ckpt" not in df:
        df["ckpt"] = np.nan
    sel = df[(df.exp == 1) & df.method.str.match(r"pcrl_r\d$") & df.ckpt.notna()].groupby(["method", "area", "seed"]).ckpt.first().reset_index()
    if len(sel):
        w("\nSelected checkpoint (training step) per seed:\n\n" + sel.pivot_table(index="method", columns="area", values="ckpt", aggfunc=lambda s: ", ".join(str(int(v)) for v in s)).to_markdown() + "\n")

    def best_base(ps, a, exp, suffix):
        v = [np.median(vals(ps, a, exp, b + suffix)) for b in BASE if len(vals(ps, a, exp, b + suffix))]
        return max(v) if v else np.nan

    def gm(r):
        r = np.asarray(r, float)
        ok = r[np.isfinite(r) & (r > 0)]                  # a 0 or undefined ratio (an empty plan) can't enter a geometric mean
        if not len(ok):
            return "-"
        return f"{np.exp(np.log(ok).mean()):.2f}" + (f" ({len(ok)} of {len(r)} areas)" if len(ok) < len(r) else "")

    def f0(v):
        return "-" if v != v else ("collapsed" if abs(v) > BAD else f"{v:.0f}")

    w("\n## 2. Implementation 2 against Implementation 1-M\n")
    w("Success criterion for Implementation 2: it outperforms Implementation 1-M (Implementation 1 with the budget leak fixed) for both the "
      "paper's baselines and PCRL. Baselines: the best of the paper's four in each area (Implementation 1-M uses Implementation 1's baselines, "
      "which never leaked; Implementation 2 reruns the same four rules inside its own model). PCRL: median over 3 seeds. Ratio > 1.00 means "
      "Implementation 2 is better. Each block uses one score for every plan, so the two implementations are measured with the same ruler.\n")
    for exp, label in ((1, "Experiment 1, extend existing chargers"), (2, "Experiment 2, from scratch")):
        for col, what in (("imp2_score", "Implementation 2 score"), ("lodes_score", "Implementation 2 score, LODES demand"), ("paper_score", "paper score")):
            ps = per_seed(df, col)
            rows = {"best paper baseline, Impl. 1-M": [], "best paper baseline, Impl. 2": [], "ratio Impl. 2 / 1-M (baselines)": [],
                    "PCRL, Impl. 1-M": [], "PCRL, Impl. 2": [], "ratio Impl. 2 / 1-M (PCRL)": []}
            for a in US:
                b1, b2 = best_base(ps, a, exp, ""), best_base(ps, a, exp, "_imp2model")
                v1, v2 = vals(ps, a, exp, "pcrl_1m"), vals(ps, a, exp, "pcrl_r6")
                p1 = np.median(v1) if len(v1) else np.nan
                p2 = np.median(v2) if len(v2) else np.nan
                rows["best paper baseline, Impl. 1-M"].append(b1); rows["best paper baseline, Impl. 2"].append(b2)
                rows["ratio Impl. 2 / 1-M (baselines)"].append(b2 / b1 if b1 > 0 else np.nan)
                rows["PCRL, Impl. 1-M"].append(p1); rows["PCRL, Impl. 2"].append(p2)
                rows["ratio Impl. 2 / 1-M (PCRL)"].append(p2 / p1 if p1 > 0 and abs(p1) < BAD and abs(p2) < BAD else np.nan)
            out = []
            for k, r in rows.items():
                if k.startswith("ratio"):
                    out.append([f"**{k}**"] + [f"{x:.2f}" if x == x else "-" for x in r] + [gm(r)])
                else:
                    out.append([k] + [f0(x) for x in r] + [""])
            w(f"\n### {label}: {what}\n\n" + pd.DataFrame(out, columns=["", *[TITLE[a] for a in US], "geometric mean"]).to_markdown(index=False) + "\n")

    methods = ["existing"] + BASE + [b + "_imp2model" for b in BASE] + ["pcrl_r0", "pcrl_1m", "pcrl_r6"]
    for exp, label in ((1, "extend existing chargers (Experiment 1)"), (2, "from scratch (Experiment 2)")):
        w(f"\n## {exp + 2}. All methods, {label}\n")
        for col, what in (("imp2_score", "Implementation 2 score"), ("lodes_score", "Implementation 2 score with LODES demand (independent check)"),
                          ("paper_score", "paper score")):
            w(f"\n### {what}\n\n" + table(df, exp, US, methods, [col]) + "\n")
        w("\n### Absolute measures with LODES demand: drive minutes to the nearest charger (demand-weighted) / % of demand within 1 km by road / longest wait (min)\n\n" +
          table(df, exp, US, methods, ["lodes_drive_nearest_min", "lodes_within1km", "lodes_wait_max_min"],
                {"lodes_drive_nearest_min": 2, "lodes_wait_max_min": 1}) + "\n")
        w("\n### Stations / evaluation episodes within budget (%)\n\n" + table(df, exp, US, methods, ["stations", "inb"]) + "\n")
        # as the paper reports it: PCRL relative to the best baseline of the same implementation
        for col, what in (("imp2_score", "Implementation 2 score"), ("lodes_score", "LODES-demand score"), ("paper_score", "paper score")):
            ps = per_seed(df, col)
            rel = []
            for m, suffix in (("pcrl_r0", ""), ("pcrl_1m", ""), ("pcrl_r6", "_imp2model")):
                r = []
                for a in US:
                    ref = best_base(ps, a, exp, suffix)
                    v = vals(ps, a, exp, m)
                    r.append(np.median(v) / ref if len(v) and ref > 0 and abs(np.median(v)) < BAD else np.nan)
                rel.append([NAME.get(m, m)] + [f"{x:.2f}" if x == x else "-" for x in r] + [gm(r)])
            w(f"\n### PCRL relative to the best paper baseline of its own implementation, {what} (1.00 = as good as that baseline)\n\n" +
              pd.DataFrame(rel, columns=["Method"] + [TITLE[a] for a in US] + ["geometric mean"]).to_markdown(index=False) + "\n")
    path = os.path.join(ROOT, "results", "reports", "performance_tables_imp2.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(o))
    print("wrote", path, len(df), "rows")


if __name__ == "__main__":
    main()
