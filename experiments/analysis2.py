"""results/reports/analysis_tables.md: PCRL against one-rule controls, random sites, placement, location shuffle, seed spread.   python -m experiments.analysis2

1. PCRL against the five one-rule controls and random actions, each implementation in its own environment and on its own
   training score (1-M: paper score, all 10 areas; Implementation 2: Implementation 2 score, 6 US areas).
2. How many stations of the "increase" controls got their site from the released random fallback.
3. Which rule PCRL's selected networks play.
4. Where PCRL puts capacity: share in the top-20% demand junctions, and how much seeds agree (figures/compare/*.csv).
5. Does location matter to the score? The best plans rescored with their new stations moved to random free junctions
   (same chargers, same cost): `python -m experiments.analysis2 shuffle` computes it (results/shuffle_test.csv), then the tables.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from experiments import figures2 as F
from experiments.final_tables import DE, US, TITLE

ROOT = F.ROOT
RULE = {"rule0": "create (benefit)", "rule1": "create (demand)", "rule2": "increase (benefit)", "rule3": "increase (demand)", "rule4": "relocate"}
ACT = ["create (benefit)", "create (demand)", "increase (benefit)", "increase (demand)", "relocate"]
IMPL = {"1m": ("Implementation 1-M", "paper score", DE + US, "results/impl1m", "r1"), "2": ("Implementation 2", "Implementation 2 score", US, "results/impl2", "r6")}


def gm(v):
    v = np.asarray(v, float); ok = v[np.isfinite(v) & (v > 0)]
    return (f"{np.exp(np.log(ok).mean()):.2f}" + (f" ({len(ok)} of {len(v)} areas)" if len(ok) < len(v) else "")) if len(ok) else "-"


SCORES = {"imp2_score": "Implementation 2 score", "lodes_score": "Implementation 2 score, LODES demand", "paper_score": "paper score"}


def seed_advantage(col="imp2_score"):
    """PCRL Implementation 2 against 1-M per US area and experiment, seed by seed: each seed is the median of its 5 evaluation
    episodes. pairs = how many of the 3 x 3 seed pairs Implementation 2 wins (ties count half; the Mann-Whitney U statistic).
    9 of 9 is the strongest evidence 3 seeds can give (one-sided exact p = 1/20 = 0.05); 0 of 9 the same the other way."""
    d = pd.read_csv(os.path.join(ROOT, "results", "impl2", "runs.csv"))
    ps = d[d.method.isin(["pcrl_1m", "pcrl_r6"])].groupby(["exp", "area", "method", "seed"])[col].median()
    rows = []
    for exp in (1, 2):
        for a in US:
            x, y = ps.loc[(exp, a, "pcrl_1m")].values, ps.loc[(exp, a, "pcrl_r6")].values
            mx, my = float(np.median(x)), float(np.median(y))
            u = float(sum((yi > xi) + 0.5 * (yi == xi) for yi in y for xi in x))
            rows.append(dict(exp=exp, area=a, s1m=list(x), s2=list(y), med1m=mx, med2=my,
                             delta=(my / mx - 1) if mx > 0 else np.nan,
                             range1m=(x.max() - x.min()) / mx if mx > 0 else np.nan, range2=(y.max() - y.min()) / my if my > 0 else np.nan,
                             pairs=u, verdict="Impl. 2 ahead" if u == 9 else ("1-M ahead" if u == 0 else "within seed spread")))
    return pd.DataFrame(rows)


SHUFFLE = os.path.join(ROOT, "results", "shuffle_test.csv")
DRAWS = 5


def _shuffle_area(area):
    from pcrl2.evaluate import Suite
    su = Suite(area)
    n = su.inst.n
    out = []
    ex = F.plans("1m", area, 1, "existing")[0][1]
    for impl in ("1m", "2") if area in US else ("1m",):
        col = "paper" if impl == "1m" else "imp2"
        for exp in (1, 2):
            fixed = {int(p) for p, _ in ex} if exp == 1 else set()
            cands = {}
            base = [(m, F.plans(impl, area, exp, m)[0]) for m in F.BASE]
            m, (_, p, sc) = max(base, key=lambda t: t[1][2])
            cands["best baseline"] = (p, sc, m)
            p, sc = F.median_plan(F.plans(impl, area, exp, "pcrl")); cands["PCRL"] = (p, sc, "pcrl")
            p, sc = F.median_plan(F.plans(impl, area, exp, "rule2")); cands["increase rule"] = (p, sc, "rule2")
            rng = np.random.default_rng(1)
            for what, (p, sc, m) in cands.items():
                if not p:
                    continue
                keep = [e for e in p if int(e[0]) in fixed]
                new = [e for e in p if int(e[0]) not in fixed]
                free = np.setdiff1d(np.arange(n), list(fixed))
                for d in range(DRAWS):
                    to = rng.choice(free, len(new), replace=False)
                    q = keep + [[int(t), x] for t, (_, x) in zip(to, new)]
                    ev = su.evaluate([e[0] for e in q], [e[1] for e in q])
                    row = dict(impl=impl, area=area, exp=exp, plan=what, method=m, original=sc, draw=d, shuffled=ev[col]["score"])
                    if impl == "2":
                        evo = su.evaluate([e[0] for e in p], [e[1] for e in p])
                        row.update(lodes_original=evo["lodes"]["score"], lodes_shuffled=ev["lodes"]["score"])
                    out.append(row)
    return out


def shuffle():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(6) as ex:
        rows = [r for part in ex.map(_shuffle_area, DE + US) for r in part]
    pd.DataFrame(rows).to_csv(SHUFFLE, index=False)
    print("wrote", SHUFFLE)


def main():
    df, ps = F.controls_data()
    L = ["# Analysis tables (Implementation 1-M and Implementation 2)\n",
         "Generated by `python -m experiments.analysis2`. Each implementation in its own environment, "
         "scored on its own training objective (1-M: paper score; Implementation 2: Implementation 2 score), % of the existing chargers. "
         "One-rule controls play the same action every step (5 evaluation episodes, median). PCRL: median over 3 seeds.\n"]

    L.append("\n## 1. PCRL against one rule every step\n")
    for impl, (name, score, areas, _, _) in IMPL.items():
        for exp in (1, 2):
            rows, ratio = [], []
            for a in areas:
                h = df[(df.impl == impl) & (df.exp == exp) & (df.area == a)]
                med = h.groupby("method").score.median()
                best = max(RULE, key=lambda r: med[r])
                pc = float(np.median(ps[(ps.impl == impl) & (ps.exp == exp) & (ps.area == a) & (ps.method == "pcrl")].score))
                ratio.append(pc / med[best])
                rows.append([TITLE[a]] + [f"{med[r]:.0f}" for r in RULE] + [f"{med['random']:.0f}", f"{pc:.0f}", RULE[best], f"{pc / med[best]:.2f}"])
            rows.append(["**geometric mean**"] + [""] * 8 + [f"**{gm(ratio)}**"])
            L.append(f"\n### {name}, Experiment {exp} ({score})\n\n" + pd.DataFrame(rows, columns=["Area"] + list(RULE.values()) +
                     ["random actions", "PCRL", "best rule", "PCRL ÷ best rule"]).to_markdown(index=False))

    L.append("\n\n## 2. Where the \"increase\" rules put their stations\n\n"
             "Share of the plan's stations whose site came from the released random fallback (an \"increase\" with no station "
             "below 8 chargers opens a station at a random free junction). Experiment 1 counts the existing stations in the denominator.\n")
    rows = []
    for impl, (name, _, areas, root, rung) in IMPL.items():
        for exp in (1, 2):
            for r in ("rule2", "rule3", "rule0", "random"):
                sh = [ev["random_sites"] / ev["stations"] for f in glob.glob(os.path.join(ROOT, root, "*", f"exp{exp}", f"{r}_{rung}.json"))
                      for ev in json.load(open(f))["runs"] if ev.get("stations")]
                rows.append([name, exp, RULE.get(r, "random actions"), f"{100 * np.median(sh):.0f}", f"{100 * min(sh):.0f}–{100 * max(sh):.0f}"])
    L.append(pd.DataFrame(rows, columns=["Implementation", "Exp.", "control", "random sites, median %", "range over areas and episodes"]).to_markdown(index=False))

    L.append("\n\n## 3. Which rule PCRL's selected networks play (share of evaluation steps, per seed)\n")
    for impl, (name, _, areas, root, rung) in IMPL.items():
        rows = []
        for exp in (1, 2):
            for a in areas:
                cells = []
                for f in sorted(glob.glob(os.path.join(ROOT, root, a, f"exp{exp}", f"pcrl_{rung}_s*.json"))):
                    t = np.zeros(5)
                    for r in json.load(open(f))["selected"]:
                        t += r["actions"]
                    k = int(np.argmax(t)); cells.append(f"{ACT[k]} {100 * t[k] / max(t.sum(), 1):.0f}%")
                rows.append([exp, TITLE[a]] + cells)
        L.append(f"\n### {name}\n\n" + pd.DataFrame(rows, columns=["Exp.", "Area", "seed 1", "seed 2", "seed 3"]).to_markdown(index=False))

    prof = pd.read_csv(os.path.join(ROOT, "figures", "compare", "placement_profile.csv"))
    ov = pd.read_csv(os.path.join(ROOT, "figures", "compare", "seed_overlap.csv"))
    L.append("\n\n## 4. Where the capacity goes (US areas)\n\n"
             "Share of new kW (Exp. 1) or all kW (Exp. 2) on the 20% of junctions with the highest demand; random siting gives 20%. "
             "PCRL: mean over 3 seeds × 5 episodes. Seed agreement: share of one seed's new kW within 100 m of another seed's stations "
             "(each seed's median episode), against the same plans with their new stations moved to random junctions.\n")
    for exp in (1, 2):
        rows = []
        for a in US:
            r = [TITLE[a]]
            for impl in ("1m", "2"):
                for m in ("bounding_optimising_plus", "best_benefit", "charger_greedy", "pcrl"):
                    v = prof[(prof.exp == exp) & (prof.area == a) & (prof.impl == impl) & (prof.method == m)].top20.mean()
                    r.append(f"{100 * v:.0f}" if v == v else "-")
            for impl in ("1m", "2"):
                o = ov[(ov.exp == exp) & (ov.area == a) & (ov.impl == impl)].set_index("method").overlap
                r.append("-" if o.isna().all() else f"{100 * o['pcrl']:.0f} / {100 * o['random']:.0f}")
            rows.append(r)
        cols = ["Area"] + [f"{i}: {m}" for i in ("1-M", "Impl. 2") for m in ("B&O+", "BestBenefit", "Charger Greedy", "PCRL")] + \
               ["PCRL seed agreement 1-M (random)", "PCRL seed agreement Impl. 2 (random)"]
        L.append(f"\n### Experiment {exp}: % of kW on the top-20% demand junctions; PCRL seed agreement %\n\n" + pd.DataFrame(rows, columns=cols).to_markdown(index=False))
    if os.path.exists(SHUFFLE):
        sh = pd.read_csv(SHUFFLE)
        L.append("\n\n## 5. Does location matter? The same plans with their new stations moved to random junctions\n\n"
                 f"Score of the shuffled plan ÷ score of the original (median of {DRAWS} random draws; same chargers, same cost; Experiment 1 keeps the "
                 "existing stations in place). 1.00 = location doesn't matter to the score. Each implementation on its own training score; "
                 "Implementation 2 also on LODES demand.\n")
        for impl, (name, score, areas, _, _) in IMPL.items():
            rows = []
            for a in areas:
                r = [TITLE[a]]
                for exp in (1, 2):
                    for what in ("best baseline", "PCRL", "increase rule"):
                        h = sh[(sh.impl == impl) & (sh.area == a) & (sh.exp == exp) & (sh.plan == what)]
                        r.append(f"{np.median(h.shuffled / h.original):.2f}" if len(h) and h.original.iloc[0] > 0 else "-")
                rows.append(r)
            cols = ["Area"] + [f"Exp. {e}: {w}" for e in (1, 2) for w in ("best baseline", "PCRL", "increase rule")]
            L.append(f"\n### {name} ({score})\n\n" + pd.DataFrame(rows, columns=cols).to_markdown(index=False))
            if impl == "2":
                rows = []
                for a in areas:
                    r = [TITLE[a]]
                    for exp in (1, 2):
                        for what in ("best baseline", "PCRL", "increase rule"):
                            h = sh[(sh.impl == impl) & (sh.area == a) & (sh.exp == exp) & (sh.plan == what)]
                            r.append(f"{np.median(h.lodes_shuffled / h.lodes_original):.2f}" if len(h) and h.lodes_original.iloc[0] > 0 else "-")
                    rows.append(r)
                L.append(f"\n### {name} (LODES demand)\n\n" + pd.DataFrame(rows, columns=cols).to_markdown(index=False))
    L.append("\n\n## 6. PCRL's advantage against the spread between seeds (Implementation 2 against 1-M)\n\n"
             "Each seed is the median of its 5 evaluation episodes. Δ = Implementation 2's median seed ÷ 1-M's median seed − 1. Range = (best − worst seed) "
             "÷ median seed. Pairs = how many of the 3 × 3 seed pairs Implementation 2 wins (ties count half). 9 of 9 is the strongest evidence 3 seeds "
             "can give (one-sided exact p = 0.05); 0 of 9 the same for 1-M.\n")
    for col, what in SCORES.items():
        sa = seed_advantage(col)
        rows = [[e, TITLE[a], " / ".join(f"{v:.0f}" for v in x), " / ".join(f"{v:.0f}" for v in y), "-" if dl != dl else f"{100 * dl:+.0f}%",
                 "-" if r1 != r1 else f"{100 * r1:.0f}%", f"{100 * r2:.0f}%", f"{u:g} of 9", v]
                for e, a, x, y, dl, r1, r2, u, v in sa[["exp", "area", "s1m", "s2", "delta", "range1m", "range2", "pairs", "verdict"]].itertuples(index=False)]
        cnt = sa.verdict.value_counts().to_dict()
        L.append(f"\n### {what}\n\n" + pd.DataFrame(rows, columns=["Exp.", "Area", "1-M seeds", "Impl. 2 seeds", "Δ", "1-M range", "Impl. 2 range",
                 "pairs won by Impl. 2", "verdict"]).to_markdown(index=False) +
                 f"\n\nImplementation 2 ahead in {cnt.get('Impl. 2 ahead', 0)} of 12, 1-M ahead in {cnt.get('1-M ahead', 0)}, within the seed spread in {cnt.get('within seed spread', 0)}.")
    os.makedirs(os.path.join(ROOT, "results", "reports"), exist_ok=True)
    open(os.path.join(ROOT, "results", "reports", "analysis_tables.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1:] == ["shuffle"]:
        shuffle()
    main()
