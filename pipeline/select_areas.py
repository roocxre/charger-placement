"""Choose US study areas by rule instead of by hand.   python -m pipeline.select_areas

Each city's population is split into thirds by the share of homes in one-unit buildings (district level): dense, middle, low. In each third, among all
contiguous groups of its districts (Chicago community areas, New York residential NTAs) with 1600-2300 junctions (the paper's areas have 1700-1950), take the group closest to the third's population-weighted
mean profile: population, job and junction density (logs), detached and one-unit share, rent; each scaled by its spread over districts.
Charger counts are deliberately NOT used. Airport-only or unpopulated districts (< 5000 residents) are left out.
"""
import json, os
import numpy as np, pandas as pd
from .city_profile import profile, summary
LOW, HIGH, FEATURES = 1600, 2300, ["ld", "lj", "ln", "detached", "one_unit", "rent"]
NAMES = ["dense", "middle", "low"]

def feats(s, g):
    P, A, U = s["pop"].sum(), s.km2.sum(), s.units.sum()
    return np.array([np.log(P / A), np.log(max(s.jobs.sum(), 1) / A), np.log(s.nodes.sum() / A), (s.detached * s.units).sum() / U, (s.one_unit * s.units).sum() / U, (s.rent.fillna(0) * s["pop"]).sum() / P])

def groups(idx, adj, nodes, score, width=60):
    """connected subsets of idx with a junction count in [LOW, HIGH]: all of them while a size has <= 20000 subsets, beyond that only the
    `width` best-matching ones containing each district (beam search), so every district still gets its chance"""
    level, idx = {frozenset([i]) for i in idx}, set(idx)
    while level:
        for s in level:
            if LOW <= nodes[list(s)].sum() <= HIGH: yield s
        nxt = set()
        for s in level:
            for j in set().union(*(adj[i] for i in s)) & idx - s:
                t = s | {j}
                if nodes[list(t)].sum() <= HIGH: nxt.add(t)
        if len(nxt) > 20000:
            keep, per = set(), {}
            for t in sorted(nxt, key=lambda t: (score(t), sorted(t))):
                for i in t:
                    if per.get(i, 0) < width: per[i] = per.get(i, 0) + 1; keep.add(t)
            nxt = keep
        level = nxt


def choose(city):
    g = profile(city); g = g[g["pop"] >= 5000].reset_index(drop=True)
    m = g.to_crs(g.estimate_utm_crs()).geometry
    # neighbours share a land border of more than 200 m (30 m tolerance for slivers)
    adj = {i: {j for j in range(len(g)) if j != i and m[i].buffer(30).intersects(m[j]) and m[i].buffer(30).intersection(m[j]).area > 30 * 200} for i in range(len(g))}
    o = g.sort_values("one_unit"); c = o["pop"].cumsum() / o["pop"].sum()
    g["third"] = pd.Series(np.minimum((c.shift(fill_value=0) * 3).astype(int), 2), index=o.index)
    D = np.array([feats(g.iloc[[i]], g) for i in range(len(g))]); sd = D.std(0); nodes = g.nodes.values
    out = {}
    for k, name in enumerate(NAMES):
        s = g[g.third == k]; target = feats(s, g)
        A, Pn, U, J, N1 = (g[c].values for c in ("km2", "pop", "units", "jobs", "nodes"))
        dt, on, rp = g.detached.fillna(0).values * U, g.one_unit.fillna(0).values * U, g.rent.fillna(0).values * Pn
        def dist(q):
            q = list(q); a, p, u = A[q].sum(), Pn[q].sum(), U[q].sum()
            v = np.array([np.log(p / a), np.log(max(J[q].sum(), 1) / a), np.log(N1[q].sum() / a), dt[q].sum() / u, on[q].sum() / u, rp[q].sum() / p])
            return float(np.sqrt((((v - target) / sd) ** 2).mean()))
        cand = [(dist(q), sorted(q)) for q in groups(list(s.index), adj, nodes, dist)]
        cand.sort(); out[name] = (cand, s); 
    return g, out

if __name__ == "__main__":
    chosen = {}
    for city in ("chicago", "newyork"):
        g, out = choose(city); rows = {"WHOLE CITY": summary(g)}; pick = []
        for n, (cand, s) in out.items():
            rows[f"{n} third"] = summary(g, s.id.tolist()); q = g.loc[cand[0][1]]; pick += q.id.tolist(); chosen[f"{city}_{n}"] = dict(country="US", city=city, districts=q.id.tolist(), names=q.name.tolist()); rows[f"-> {city}_{n}"] = summary(g, q.id.tolist())
            print(city, n, "candidates", len(cand), "distance %.2f (median %.2f)" % (cand[0][0], np.median([x for x, _ in cand])), q[["id", "name"]].values.tolist(), "| next:", [(round(x, 2), g.loc[z].id.tolist()) for x, z in cand[1:3]])
        rows["all three"] = summary(g, pick); print(pd.DataFrame(rows).T.to_string())
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "us_areas.json"), "w") as h:
        json.dump(chosen, h, indent=1)
