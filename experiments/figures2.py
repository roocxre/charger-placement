"""Figures for Implementation 1-M and Implementation 2, alongside Implementation 1's (experiments/figures.py).

    python -m experiments.figures2 [maps] [compare] [controls]

figures/impl1m/maps/    Figure 3 style plans, all 10 areas: existing, the paper's four baselines (Implementation 1's plans), PCRL 1-M
figures/impl2/maps/     the same for the 6 US areas: baselines rerun in Implementation 2's model, PCRL Implementation 2
figures/compare/        1-M against Implementation 2 (US areas):
    density_<area>_exp<e>   where the capacity goes: smoothed kW per km2 for each method, 1-M | Impl. 2 | difference
    demand_profile_exp<e>   share of new kW by the demand decile of the junction it sits on (random siting = 10% each)
    station_size_exp<e>     chargers per station
    seed_overlap            how much of one PCRL seed's new capacity lies within 100 m of another seed's stations
figures/impl2/analysis/ controls_exp<e>: PCRL against the five one-rule controls and random actions, both implementations

Plans shown: baselines have one plan. PCRL pools its 3 seeds x 5 evaluation episodes for densities and profiles; the
Figure 3 maps show the median seed's median episode (as figures.py). Scores used to pick: paper score for 1-M, Implementation
2 score for Implementation 2 (each one's training objective).
"""
import glob, json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from experiments.final_tables import DE, US, TITLE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")
NET = os.path.join(ROOT, "data", "raw", "networks")
R1, R1M, R2 = (os.path.join(ROOT, "results", d) for d in ("impl1", "impl1m", "impl2"))
BASE = ["bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy"]
METHODS = BASE + ["pcrl"]
WRAP = {"highest_demand": "Highest\nDemand", "charger_greedy": "Charger-based\nGreedy"}
SHORT = {"bounding_optimising_plus": "B&O+", "best_benefit": "BestBenefit", "highest_demand": "Highest Demand",
         "charger_greedy": "Charger-based Greedy", "pcrl": "PCRL"}
RULES = {"rule0": "create (benefit)", "rule1": "create (demand)", "rule2": "increase (benefit)", "rule3": "increase (demand)",
         "rule4": "relocate", "random": "random actions"}
IMPL = {"1m": "Implementation 1-M", "2": "Implementation 2"}
C1M, C2 = "#257de0", "#f47230"                       # categorical slots 1-2 (validated pair); 1-M blue, Implementation 2 orange
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
KW = np.array([7, 22, 50], float)


# ---------------------------------------------------------------- plans
def _score(ev, impl):
    if not ev.get("stations"):
        return 0.0                                    # empty plan: 0 % (as the reports)
    return ev["paper"]["score"] if impl == "1m" else ev["imp2"]["score"]


def plans(impl, area, exp, method):
    """[(seed, plan, score)]; plan = [[node, [n7, n22, n50]], ...]"""
    if method == "existing":
        j = json.load(open(os.path.join(R1, area, "exp1", "existing_s0.json")))
        return [(0, j["runs"][0]["plan"], 100.0)]
    if method in BASE:
        if impl == "1m":
            j = json.load(open(os.path.join(R1, area, f"exp{exp}", f"{method}_s0.json")))
            return [(0, j["runs"][0]["plan"], j["runs"][0]["corrected"]["score"])]
        r = json.load(open(os.path.join(R2, area, f"exp{exp}", f"{method}_imp2model.json")))["runs"][0]
        return [(0, r["plan"], _score(r, impl))]
    if method == "pcrl":
        pat = os.path.join(R1M if impl == "1m" else R2, area, f"exp{exp}", f"pcrl_{'r1' if impl == '1m' else 'r6'}_s*.json")
        out = []
        for f in sorted(glob.glob(pat)):
            j = json.load(open(f))
            out += [(j["seed"], r.get("plan") or [], _score(r, impl)) for r in j["selected"]]
        return out
    f = os.path.join(R1M if impl == "1m" else R2, area, f"exp{exp}", f"{method}_{'r1' if impl == '1m' else 'r6'}.json")
    return [(k, r.get("plan") or [], _score(r, impl)) for k, r in enumerate(json.load(open(f))["runs"])]


def median_plan(entries):
    if len(entries) == 1:
        return entries[0][1], entries[0][2]
    df = pd.DataFrame([(s, sc) for s, _, sc in entries], columns=["seed", "score"])
    med = df.groupby("seed").score.median()
    seed = med.index[np.argsort(med.values)[len(med) // 2]]
    eps = [(p, sc) for s, p, sc in entries if s == seed]
    k = int(np.argsort([sc for _, sc in eps])[len(eps) // 2])
    return eps[k]


_nodes = {}


def nodes(area):
    if area not in _nodes:
        _nodes[area] = pd.read_csv(os.path.join(ROOT, "data", "processed", area, "nodes.csv"))
    return _nodes[area]


def capacity(plan, n, added_to=None):
    """kW per junction (length n); added_to: subtract that plan's kW at the same junction (new capacity only)"""
    v = np.zeros(n)
    for node, x in plan:
        v[node] += float(np.dot(KW, x))
    if added_to is not None:
        v = np.maximum(v - capacity(added_to, n), 0)
    return v


# ---------------------------------------------------------------- Figure 3 style maps
def maps():
    from experiments.figures import panel, tex_to
    cols = [("existing", "Existing Charging"), ("bounding_optimising_plus", "Bounding\\&Optimising +"), ("best_benefit", "BestBenefit"),
            ("highest_demand", "Highest Demand"), ("charger_greedy", "Charger-based Greedy"), ("pcrl", "PCRL")]
    for impl, areas in (("1m", DE + US), ("2", US)):
        sub = f"impl{impl}/maps"
        pdir = os.path.join(OUT, sub, "panels"); os.makedirs(pdir, exist_ok=True)
        log = []
        for exp in (1, 2):
            for ds in areas:
                subs = []
                for k, (algo, label) in enumerate(cols):
                    plan, score = median_plan(plans(impl, ds, exp, algo))
                    f = os.path.join(pdir, f"{ds}_exp{exp}_{chr(97 + k)}_{algo}")
                    panel(ds, plan, f)
                    log.append(dict(exp=exp, area=ds, algo=algo, stations=len(plan), score=round(score)))
                    lab = r"\textsc{" + label + "}." if algo != "pcrl" else "PCRL."
                    subs.append(r"\begin{minipage}[t]{0.32\linewidth}\centering\includegraphics[width=\linewidth]{%s.pdf}\\[4pt]{\small\bfseries (%s) %s}\end{minipage}" % (f, chr(97 + k), lab))
                what = ("%s: charging plans on %s%s. Circle size is the station's capacity. %s" % (
                    IMPL[impl], TITLE[ds], "" if exp == 1 else r" when starting without chargers ((a) shows the existing chargers for reference)",
                    "Baselines are Implementation 1's plans; PCRL is trained with the budget leak fixed." if impl == "1m" else
                    "Baselines are the paper's four rules rerun in Implementation 2's model (road network, demand-weighted benefit)."))
                body = (r"\begin{minipage}{\linewidth}\centering" + "\n" + "\\hfill".join(subs[:3]) + "\n\n\\vspace{6pt}\n" + "\\hfill".join(subs[3:]) + "\n"
                        r"\captionof{figure}{" + what + r"}\end{minipage}")
                tex_to(f"{ds}_exp{exp}", body, sub, "17cm")
                tex_to(f"{ds}_exp{exp}_nocaption", body.split(r"\captionof")[0] + r"\end{minipage}", sub, "17cm")
        pd.DataFrame(log).to_csv(os.path.join(OUT, sub, "plans_shown.csv"), index=False)


# ---------------------------------------------------------------- comparison figures
def _plt():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.facecolor": "white"})
    return plt


def _save(fig, sub, name):
    d = os.path.join(OUT, sub); os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(d, name + ".png"), dpi=250, bbox_inches="tight", pad_inches=0.03)
    print("wrote", os.path.join(sub, name))


def _grid(area, sigma_m=400, cell_m=100):
    nd = nodes(area)
    lat = nd.y.mean()
    mx, my = 111320 * np.cos(np.radians(lat)), 110540
    x0, x1, y0, y1 = nd.x.min(), nd.x.max(), nd.y.min(), nd.y.max()
    pad = 2 * sigma_m
    xe = np.arange(x0 - pad / mx, x1 + pad / mx + cell_m / mx, cell_m / mx)
    ye = np.arange(y0 - pad / my, y1 + pad / my + cell_m / my, cell_m / my)
    return nd, xe, ye, sigma_m / cell_m, (cell_m / 1000) ** 2


def _density(area, kw, g):
    from scipy.ndimage import gaussian_filter
    nd, xe, ye, s, cell_km2 = g
    h, _, _ = np.histogram2d(nd.x.values, nd.y.values, bins=[xe, ye], weights=kw)
    return gaussian_filter(h, s).T / cell_km2           # kW per km2


def _mask(area, g):
    from scipy.ndimage import gaussian_filter
    nd, xe, ye, s, _ = g
    h, _, _ = np.histogram2d(nd.x.values, nd.y.values, bins=[xe, ye])
    return gaussian_filter((h > 0).astype(float), s * 1.5).T < 0.02


def _pooled_kw(impl, area, exp, method, n, ex):
    es = plans(impl, area, exp, method)
    return np.mean([capacity(p, n, ex if exp == 1 else None) for _, p, _ in es], axis=0), len(es)


def density():
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.collections import LineCollection
    seq = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    div = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#cce3fd", "#efefef", "#fbd3bd", "#f47230", "#9c3a0c"])
    for exp in (1, 2):
        for area in US:
            g = _grid(area); nd = g[0]; n = len(nd)
            ex = plans("1m", area, 1, "existing")[0][1]
            mask = _mask(area, g)
            ext = (g[1][0], g[1][-1], g[2][0], g[2][-1])
            lines = pickle.load(open(os.path.join(NET, area + "_edges.pkl"), "rb"))["lines"]
            asp = (ext[3] - ext[2]) / ((ext[1] - ext[0]) * np.cos(np.radians(nd.y.mean())))      # panel height / width
            ph = float(np.clip(1.95 * asp, 1.2, 3.4))
            fig, axs = plt.subplots(len(METHODS), 3, figsize=(7.2, ph * len(METHODS) + 0.9), layout="constrained")
            for i, m in enumerate(METHODS):
                k1, n1 = _pooled_kw("1m", area, exp, m, n, ex)
                k2, n2 = _pooled_kw("2", area, exp, m, n, ex)
                d1, d2 = (np.ma.masked_where(mask, _density(area, k, g)) for k in (k1, k2))
                vmax = max(np.percentile(d1.compressed(), 99.5), np.percentile(d2.compressed(), 99.5), 1e-9)
                diff = d2 - d1
                lim = max(np.percentile(np.abs(diff.compressed()), 99.5), 1e-9)
                same = np.allclose(k1, k2)
                for j, (arr, cmap, norm) in enumerate(((d1, seq, None), (d2, seq, None), (diff, div, TwoSlopeNorm(0, -lim, lim)))):
                    ax = axs[i, j]
                    ax.add_collection(LineCollection(lines, colors="#d0d0d0", linewidths=0.25, zorder=1))
                    im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, norm=norm, vmin=None if norm else 0, vmax=None if norm else vmax,
                                   alpha=0.9, zorder=2, interpolation="bilinear")
                    if j < 2 and m != "pcrl":
                        k = k1 if j == 0 else k2
                        at = k > 0
                        ax.scatter(nd.x.values[at], nd.y.values[at], s=0.15 + k[at] / 120, c=INK, lw=0, zorder=3)
                    ax.set_aspect(1 / np.cos(np.radians(nd.y.mean()))); ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.axis("off")
                    if i == 0:
                        ax.set_title(["Implementation 1-M", "Implementation 2", "Impl. 2 minus 1-M"][j], color=INK)
                    if j == 1:
                        cb = fig.colorbar(im, ax=axs[i, :2], fraction=0.025, pad=0.01); cb.ax.tick_params(labelsize=6)
                        cb.set_label("new kW per km²" if exp == 1 else "kW per km²", fontsize=6.5, color=INK2)
                    if j == 2 and same:
                        ax.text(0.5, 0.5, "identical plans", transform=ax.transAxes, ha="center", va="center", fontsize=7.5, color=INK2, zorder=5)
                        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.01); cb.ax.set_visible(False)
                    elif j == 2:
                        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.01); cb.ax.tick_params(labelsize=6)
                        cb.set_label("more in 1-M  ←  →  more in Impl. 2", fontsize=6.5, color=INK2)
                lab = SHORT[m] + (f"\n(mean of {n1} / {n2} plans)" if m == "pcrl" else "")
                axs[i, 0].text(-0.04, 0.5, lab, transform=axs[i, 0].transAxes, rotation=90, ha="right", va="center", fontsize=8, fontweight="bold", color=INK)
            fig.suptitle(f"{TITLE[area]}, Experiment {exp} ({'new capacity added to the existing chargers' if exp == 1 else 'from scratch'}): "
                         f"where the charging capacity goes", fontsize=9, fontweight="bold", color=INK)
            fig.supxlabel("Capacity in kW smoothed with a 400 m Gaussian; dots are stations (size = kW). PCRL: mean over 3 seeds × 5 evaluation "
                          "episodes.", fontsize=6.5, color=INK2)
            _save(fig, "compare", f"density_{area}_exp{exp}"); plt.close(fig)


def _deciles(area):
    d = nodes(area).demand.values * (1 - 0.1 * nodes(area).home.values)            # weakened demand, what the action rules use
    r = pd.Series(d).rank(method="first").values
    return np.minimum((10 * (r - 1) / len(d)).astype(int), 9)


def profile_data():
    rows = []
    for exp in (1, 2):
        for area in US:
            n = len(nodes(area)); dec = _deciles(area)
            ex = plans("1m", area, 1, "existing")[0][1]
            for impl in ("1m", "2"):
                for m in METHODS:
                    for seed, p, _ in plans(impl, area, exp, m):
                        k = capacity(p, n, ex if exp == 1 else None)
                        tot = k.sum()
                        sh = np.bincount(dec, weights=k, minlength=10) / tot if tot else np.full(10, np.nan)
                        st = [int(sum(x)) for _, x in p]
                        rows.append(dict(exp=exp, area=area, impl=impl, method=m, seed=seed, top20=sh[8:].sum(), bottom50=sh[:5].sum(),
                                         **{f"d{i}": sh[i] for i in range(10)}, stations=len(p), mean_chargers=np.mean(st) if st else np.nan,
                                         sizes=st))
    return pd.DataFrame(rows)


def demand_profile(df):
    plt = _plt()
    for exp in (1, 2):
        fig, axs = plt.subplots(len(US), len(METHODS), figsize=(7.4, 1.25 * len(US) + 0.6), sharex=True, sharey=True)
        for i, area in enumerate(US):
            for j, m in enumerate(METHODS):
                ax = axs[i, j]
                ax.axhline(10, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
                for impl, c in (("1m", C1M), ("2", C2)):
                    h = df[(df.exp == exp) & (df.area == area) & (df.impl == impl) & (df.method == m)]
                    y = 100 * h[[f"d{k}" for k in range(10)]].mean().values
                    ax.plot(np.arange(1, 11), y, color=c, lw=1.6, marker="o", ms=2.6, mec="white", mew=0.4, zorder=3, label=IMPL[impl])
                ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
                ax.set_ylim(0, 60); ax.set_xticks([1, 5, 10]); ax.tick_params(labelsize=6.5, length=2)
                if m == "highest_demand":
                    ax.text(0.95, 0.88, "all in decile 10 ↑", transform=ax.transAxes, ha="right", fontsize=6, color=INK2)
                if i == 0: ax.set_title(WRAP.get(m, SHORT[m]), color=INK)
                if j == 0: ax.set_ylabel(TITLE[area], fontsize=7, color=INK)
        fig.supxlabel("demand decile of the junction (1 = lowest, 10 = highest)", fontsize=7.5, color=INK, y=0.035)
        fig.supylabel("% of " + ("new " if exp == 1 else "") + "kW", fontsize=7.5, color=INK, x=0.005)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h + [plt.Line2D([], [], color=INK2, lw=0.8, ls=(0, (2, 2)))], l + ["random siting (10% per decile)"], loc="upper center",
                   ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.0))
        fig.suptitle(f"Experiment {exp}: which junctions get the {'new ' if exp == 1 else ''}capacity", fontsize=9, fontweight="bold", color=INK, y=1.035)
        fig.tight_layout(rect=(0.01, 0.03, 1, 0.97))
        _save(fig, "compare", f"demand_profile_exp{exp}"); plt.close(fig)


def station_size(df):
    plt = _plt()
    for exp in (1, 2):
        fig, axs = plt.subplots(1, len(METHODS), figsize=(7.4, 1.9), sharey=True)
        for j, m in enumerate(METHODS):
            ax = axs[j]
            for o, (impl, c) in enumerate((("1m", C1M), ("2", C2))):
                h = df[(df.exp == exp) & (df.impl == impl) & (df.method == m)]
                st = np.concatenate([np.asarray(s, int) for s in h.sizes if len(s)]) if len(h) else np.array([])
                share = np.bincount(np.clip(st, 1, 8), minlength=9)[1:] / max(len(st), 1) * 100
                ax.bar(np.arange(1, 9) + (o - 0.5) * 0.4, share, width=0.38, color=c, label=IMPL[impl], zorder=3)
            ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
            ax.set_title(WRAP.get(m, SHORT[m]), color=INK); ax.set_xticks(range(1, 9)); ax.tick_params(labelsize=6.5, length=2)
        axs[0].set_ylabel("% of stations", fontsize=7.5)
        fig.supxlabel("chargers per station (all 6 US areas; PCRL: 3 seeds × 5 episodes)", fontsize=7.5, color=INK, y=-0.06)
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.12))
        fig.suptitle(f"Experiment {exp}: station sizes", fontsize=9, fontweight="bold", color=INK, y=1.2)
        _save(fig, "compare", f"station_size_exp{exp}"); plt.close(fig)


def _overlap(pa, pb, area, n, ex, radius=100):
    """share of plan A's new kW within `radius` m (straight line) of a station of plan B"""
    nd = nodes(area); lat = np.radians(nd.y.mean())
    xy = np.c_[nd.x.values * 111320 * np.cos(lat), nd.y.values * 110540]
    ka = capacity(pa, n, ex)
    at = np.flatnonzero(ka); sb = np.array([p for p, _ in pb], int)
    if not len(at) or not len(sb):
        return np.nan
    d = np.sqrt(((xy[at, None, :] - xy[None, sb, :]) ** 2).sum(-1)).min(1)
    return float(ka[at][d <= radius].sum() / ka[at].sum())


def seed_overlap():
    plt = _plt()
    rows = []
    for exp in (1, 2):
        for area in US:
            n = len(nodes(area)); ex = plans("1m", area, 1, "existing")[0][1] if exp == 1 else None
            fixed = {int(p) for p, _ in (ex or [])}
            rng = np.random.default_rng(0)

            def shuffled(p):                               # the same stations, new ones moved to random free junctions
                free = np.setdiff1d(np.arange(n), list(fixed))
                new = [e for e in p if int(e[0]) not in fixed]
                to = rng.choice(free, len(new), replace=False)
                return [e for e in p if int(e[0]) in fixed] + [[int(t), x] for t, (_, x) in zip(to, new)]

            for impl in ("1m", "2"):
                es = plans(impl, area, exp, "pcrl")
                by = {}
                for sd, p, sc in es: by.setdefault(sd, []).append((sc, p))
                reps = [sorted(v, key=lambda t: t[0])[len(v) // 2][1] for v in by.values()]      # each seed's median episode
                v = [_overlap(a, b, area, n, ex) for i, a in enumerate(reps) for j, b in enumerate(reps) if i != j]
                rows.append(dict(exp=exp, area=area, impl=impl, method="pcrl", overlap=np.nanmean(v) if v else np.nan))
                v = [_overlap(shuffled(a), shuffled(b), area, n, ex) for _ in range(5) for i, a in enumerate(reps) for j, b in enumerate(reps) if i != j]
                rows.append(dict(exp=exp, area=area, impl=impl, method="random", overlap=np.nanmean(v) if v else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "compare", "seed_overlap.csv"), index=False)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for k, exp in enumerate((1, 2)):
        ax = axs[k]
        for i, area in enumerate(US):
            for impl, c, dy in (("1m", C1M, 0.12), ("2", C2, -0.12)):
                h = df[(df.exp == exp) & (df.area == area) & (df.impl == impl)].set_index("method").overlap * 100
                ax.plot([h.get("random", np.nan), h.get("pcrl", np.nan)], [i + dy] * 2, color=c, lw=0.8, alpha=0.5, zorder=2)
                ax.scatter(h.get("random", np.nan), i + dy, s=18, facecolors="white", edgecolors=c, lw=1.1, zorder=3)
                ax.scatter(h.get("pcrl", np.nan), i + dy, s=24, color=c, edgecolors="white", lw=0.5, zorder=4)
        ax.set_yticks(range(len(US))); ax.set_yticklabels([TITLE[a] for a in US]); ax.invert_yaxis()
        ax.set_xlim(0, 100); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
        ax.set_title(f"Experiment {exp}", color=INK); ax.set_xlabel("% of new kW within 100 m of another run's stations", fontsize=7)
    hs = [plt.Line2D([], [], marker="o", ls="", color=C1M, label="PCRL, 1-M"), plt.Line2D([], [], marker="o", ls="", color=C2, label="PCRL, Impl. 2"),
          plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="same plans, new stations at random junctions")]
    fig.legend(handles=hs, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.1))
    fig.suptitle("Do different PCRL seeds put capacity in the same places?", fontsize=9, fontweight="bold", color=INK, y=1.18)
    _save(fig, "compare", "seed_overlap"); plt.close(fig)


def compare():
    df = profile_data()
    density(); demand_profile(df); station_size(df); seed_overlap()
    df.drop(columns=["sizes"]).to_csv(os.path.join(OUT, "compare", "placement_profile.csv"), index=False)


# ---------------------------------------------------------------- controls
def controls_data():
    rows = []
    for impl, areas in (("1m", DE + US), ("2", US)):
        for exp in (1, 2):
            for area in areas:
                for m in ["pcrl"] + list(RULES):
                    for seed, p, sc in plans(impl, area, exp, m):
                        rows.append(dict(impl=impl, exp=exp, area=area, method=m, seed=seed, score=sc))
    df = pd.DataFrame(rows)
    ps = df.groupby(["impl", "exp", "area", "method", "seed"]).score.median().reset_index()    # per seed (PCRL) or per episode (controls)
    return df, ps


def controls():
    plt = _plt()
    df, ps = controls_data()
    for exp in (1, 2):
        fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), sharex=True)
        for k, impl in enumerate(("1m", "2")):
            ax = axs[k]; areas = DE + US if impl == "1m" else US
            c = C1M if impl == "1m" else C2
            for i, area in enumerate(areas):
                h = df[(df.impl == impl) & (df.exp == exp) & (df.area == area)]
                med = h.groupby("method").score.median()
                best = max(med[r] for r in RULES if r.startswith("rule"))
                xs = {r: float(np.clip(med[r] / best * 100, 0, 115)) for r in RULES}
                ax.scatter(xs["random"], i, s=16, facecolors="white", edgecolors=INK2, lw=0.9, zorder=3)
                groups = []                                   # rules within 3 points share one label ("2,3")
                for r in sorted((r for r in RULES if r != "random"), key=lambda r: xs[r]):
                    ax.scatter(xs[r], i, s=12, color="#b0b0b0", lw=0, zorder=2)
                    if groups and xs[r] - groups[-1][0] < 3:
                        groups[-1][1].append(r[-1])
                    else:
                        groups.append([xs[r], [r[-1]]])
                for x, labs in groups:
                    ax.annotate(",".join(sorted(labs)), (x, i), xytext=(0, 4.5), textcoords="offset points", ha="center", fontsize=5.5, color=INK2)
                pp = np.clip(ps[(ps.impl == impl) & (ps.exp == exp) & (ps.area == area) & (ps.method == "pcrl")].score.values / best * 100, 0, 115)
                ax.plot([pp.min(), pp.max()], [i, i], color=c, lw=1.2, zorder=4)
                ax.scatter(np.median(pp), i, s=34, marker="D", color=c, edgecolors="white", lw=0.6, zorder=5)
            ax.axvline(100, color=INK2, lw=0.7, ls=(0, (2, 2)), zorder=1)
            ax.set_yticks(range(len(areas))); ax.set_yticklabels([TITLE[a] for a in areas], fontsize=7); ax.set_ylim(len(areas) - 0.5, -0.7)
            ax.set_xlim(-3, 118); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
            ax.set_title(f"{IMPL[impl]} ({'paper' if impl == '1m' else 'Implementation 2'} score)", color=INK)
            ax.set_xlabel("score, % of the best one-rule control", fontsize=7)
        hs = [plt.Line2D([], [], marker="D", ls="-", color=C1M, label="PCRL 1-M (median, seed range)"),
              plt.Line2D([], [], marker="D", ls="-", color=C2, label="PCRL Impl. 2"),
              plt.Line2D([], [], marker="o", ls="", color="#b0b0b0", label="one rule every step (0-4: create ben./dem., increase ben./dem., relocate)"),
              plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="random actions")]
        fig.legend(handles=hs, loc="upper center", ncol=2, fontsize=6.5, bbox_to_anchor=(0.5, 1.08))
        fig.suptitle(f"Experiment {exp}: trained PCRL against playing one rule every step (scores below 0 clipped)", fontsize=9, fontweight="bold",
                     color=INK, y=1.13)
        fig.tight_layout()
        _save(fig, "impl2/analysis", f"controls_exp{exp}"); plt.close(fig)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["maps", "compare", "controls"]:
        globals()[w]()
