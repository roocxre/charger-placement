"""Presentation graphics in the paper's style.   python -m experiments.figures [tables] [maps] [areas]

figures/tables/   paper-style tables (LaTeX, Libertine, booktabs, as in the ACM template), PDF + PNG, each with and without caption
figures/maps/     Figure 3 style charging plans per area and experiment (matplotlib panels, captions set in LaTeX), PDF + PNG
figures/areas/    Figure 2 style study-area maps per city
Values: released accounting, median over 3 training seeds of the per-seed median over 5 evaluation episodes (as results/reports/performance_tables.md).
"""
import json, os, pickle, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from experiments.aggregate import ROOT, collect
from experiments.final_tables import DE, US, TITLE, PAPER, PAPER_T4, per_seed, BAD

OUT = os.path.join(ROOT, "figures")
NET = os.path.join(ROOT, "data", "raw", "networks")
RES = os.path.join(ROOT, "results", "impl1")
SC = {"existing": r"\textsc{Existing Charging}", "bounding_optimising": r"\textsc{Bounding\&Optimising}", "bounding_optimising_plus": r"\textsc{Bounding\&Optimising +}",
      "best_benefit": r"\textsc{BestBenefit}", "highest_demand": r"\textsc{Highest Demand}", "charger_greedy": r"\textsc{Charger-based Greedy}", "pcrl": "PCRL",
      "random": r"Random actions", "rule2": r"Increase by benefit only", "pcrl_untrained": r"PCRL, untrained network", "pcrl_final": r"PCRL, final network"}
ROWS = ["existing", "bounding_optimising", "bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy", "pcrl"]
COLS = ["score", "benefit", "wait", "travel", "charging", "travel_max", "wait_max"]
HIGHER = {"score", "benefit"}
LEGEND = (r"Evaluation metrics where higher values are better are marked with \textuparrow. Metrics where lower values are better are labelled with \textdownarrow. "
          r"Best scores are marked bold. ``-'' indicates that no valid solution was found.")
OURS = (r"Our runs (released accounting): median of 3 training seeds, each the median of 5 evaluation episodes. PCRL is the network selected by the released "
        r"checkpoint rule. \textsc{Charger-based Greedy} uses 50\,kW chargers.")

PRE = r"""\documentclass[border=4pt,varwidth=%(w)s]{standalone}
\usepackage[T1]{fontenc}\usepackage{libertine}\usepackage{textcomp}
\usepackage{booktabs,multirow,graphicx,xcolor}\definecolor{agree}{HTML}{1A7F37}\definecolor{disagree}{HTML}{CF222E}\usepackage{caption,subcaption}
\captionsetup{labelformat=empty,font={small,bf},justification=justified,singlelinecheck=false,skip=6pt}
\captionsetup[sub]{font={small,bf},labelformat=parens,labelsep=space,justification=centering}
\renewcommand{\thesubfigure}{\alph{subfigure}}
\begin{document}
"""


def tex_to(name, body, sub, width="17cm"):
    """compile a standalone LaTeX body to figures/<sub>/<name>.pdf and .png (300 dpi)"""
    import pymupdf
    d = os.path.join(OUT, sub); os.makedirs(d, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        open(os.path.join(tmp, "t.tex"), "w").write(PRE % dict(w=width) + body + "\n\\end{document}\n")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "t.tex"], cwd=tmp, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2500:]); raise SystemExit(f"LaTeX failed for {name}")
        shutil.copy(os.path.join(tmp, "t.pdf"), os.path.join(d, name + ".pdf"))
    doc = pymupdf.open(os.path.join(d, name + ".pdf"))
    doc[0].get_pixmap(dpi=300, alpha=False).save(os.path.join(d, name + ".png"))
    print("wrote", os.path.join(sub, name))


# ---------------------------------------------------------------- values
class Vals:
    def __init__(self):
        df = collect()
        self.df = df[~df.dataset.str.contains("_lodes")]
        self._p = {}

    def seeds(self, exp, ds, algo, col, acc="released"):
        k = (exp, ds, acc)
        if k not in self._p:
            self._p[k] = per_seed(self.df, exp, ds, acc)
        p = self._p[k]
        if algo not in p.index.get_level_values(0):
            return np.array([])
        return p.loc[algo][col].values.astype(float)

    def get(self, exp, ds, algo, col, acc="released"):
        v = self.seeds(exp, ds, algo, col, acc)
        v = v[~np.isnan(v)]
        return float(np.median(v)) if len(v) else np.nan

    def mean(self, exp, dss, algo, col):
        v = [self.get(exp, d, algo, col) for d in dss]
        return np.nan if any(np.isnan(v)) else float(np.mean(v))


def fmt(v, col):
    if v is None or np.isnan(v):
        return "-"
    if abs(v) > BAD:
        return "collapsed"
    if col in ("travel_max", "wait_max"):
        return f"{v:.2f}"
    s = f"{v:.0f}"
    return s.replace("-", "$-$") + r"\%"


def block_rows(get, rows=ROWS, cols=COLS):
    """rows of formatted cells; best value per column (excluding Existing Charging) in bold, ties included"""
    vals = {a: [get(a, c) for c in cols] for a in rows}
    out = {a: [fmt(v, c) for v, c in zip(vals[a], cols)] for a in rows}
    for j, c in enumerate(cols):
        cand = [(a, vals[a][j]) for a in rows if a != "existing" and not np.isnan(vals[a][j]) and abs(vals[a][j]) <= BAD]
        if not cand:
            continue
        shown = {a: float(fmt(v, c).replace(r"\%", "").replace("{,}", "").replace("$-$", "-")) for a, v in cand}
        best = (max if c in HIGHER else min)(shown.values())
        for a in shown:
            if shown[a] == best:
                out[a][j] = r"\textbf{" + out[a][j] + "}"
    return out


def results_table(sections, caption, cols=COLS):
    """sections: [(title, {algo: [cells]})]; paper layout of Tables 2-4"""
    head = (r"\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\n"
            r"\multirow{2}{*}{Algorithm} & \multicolumn{2}{c}{Score \textuparrow} & \multicolumn{5}{c}{Cost \textdownarrow}\\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-8}" "\n"
            r" & \textit{score} & \textit{benefit} & \textit{wait} & \textit{travel} & \textit{charging} & \textit{travel}\textsubscript{\textit{max}} [min] & \textit{wait}\textsubscript{\textit{max}} [min]\\" "\n")
    body = ""
    for i, (title, cells) in enumerate(sections):
        body += r"\midrule" "\n"
        if title:
            body += r"\multicolumn{%d}{c}{%s}\\" % (len(cols) + 1, title) + "\n" + r"\midrule" + "\n"
        for a, row in cells.items():
            body += SC[a] + " & " + " & ".join(row) + r"\\" + "\n"
    tab = r"{\footnotesize\setlength{\tabcolsep}{5pt}" + head + body + "\\bottomrule\n\\end{tabular}}"
    return tab, caption


def emit(name, tab, caption, sub="tables", width="17cm"):
    tex_to(name, r"\begin{minipage}{\linewidth}\captionof{table}{" + caption + r"}\centering" + "\n" + tab + r"\end{minipage}", sub, width)
    tex_to(name + "_nocaption", r"\centering " + tab, sub, width)


def tables():
    V = Vals()
    # ---- paper's own tables, typeset the same way, for side-by-side slides
    for name, areas, city in (("paper_table2_hannover", ["hannover_1", "hannover_2"], "Hannover"), ("paper_table3_dresden", ["dresden_1", "dresden_2"], "Dresden")):
        secs = [(TITLE[a], block_rows(lambda al, c, a=a: np.nan if al == "bounding_optimising" else PAPER[a][al][c])) for a in areas]
        emit(name, *results_table(secs, f"Paper, Table {2 if city == 'Hannover' else 3}: Results on the {city} datasets (published numbers). " + LEGEND))
    secs = [("", block_rows(lambda al, c: np.nan if al == "bounding_optimising" else PAPER_T4[al][c]))]
    emit("paper_table4_mean_exp2", *results_table(secs, "Paper, Table 4: Mean results for the non-incremental case (published numbers). " + LEGEND.replace(r" ``-'' indicates that no valid solution was found.", "")))

    # ---- ours, Experiment 1 (Tables 2-3 layout) and Experiment 2 per area
    groups = [("hannover", "Hannover", ["hannover_1", "hannover_2"]), ("dresden", "Dresden", ["dresden_1", "dresden_2"]),
              ("chicago", "Chicago", ["chicago_dense", "chicago_middle", "chicago_low"]), ("newyork", "New York", ["newyork_dense", "newyork_middle", "newyork_low"])]
    for exp, label in ((1, "incremental case (Experiment 1)"), (2, "non-incremental case (Experiment 2)")):
        for key, city, areas in groups:
            secs = [(TITLE[a], block_rows(lambda al, c, a=a: V.get(exp, a, al, c))) for a in areas]
            note = "" if city in ("Hannover", "Dresden") else r" Areas with 3--4 existing stations give very large percentages; compare absolute columns."
            emit(f"ours_exp{exp}_{key}", *results_table(secs, f"Results on the {city} datasets, {label}. " + LEGEND + " " + OURS + note))
    # ---- ours, means (Table 4 layout)
    for exp, label in ((1, "incremental case (Experiment 1)"), (2, "non-incremental case (Experiment 2)")):
        for key, place, areas in (("de", "four German areas", DE), ("us", "six US areas", US)):
            secs = [("", block_rows(lambda al, c: V.mean(exp, areas, al, c)))]
            note = r" The US mean is dominated by the areas with 3--4 existing stations." if key == "us" else ""
            emit(f"ours_mean_exp{exp}_{key}", *results_table(secs, f"Mean results over the {place}, {label}. " + LEGEND + " " + OURS + note))

    # ---- Table 1: dataset statistics
    def degree(a):
        f = os.path.join(NET, a + "_edges.pkl")
        if not os.path.exists(f):
            return np.nan
        g = pickle.load(open(f, "rb")); ids = {(round(x, 7), round(y, 7)): i for i, x, y in g["nodes"].itertuples(index=False)}
        nb = {}
        for ln in g["lines"]:
            u, v = ids.get((round(ln[0][0], 7), round(ln[0][1], 7))), ids.get((round(ln[-1][0], 7), round(ln[-1][1], 7)))
            if u is None or v is None:
                continue
            key = (min(u, v), max(u, v), round(float(np.hypot(*np.diff(ln, axis=0).T).sum()), 7))   # one undirected street per pair and geometry
            nb.setdefault(key, (u, v))
        deg = {}
        for u, v in nb.values():
            deg[u] = deg.get(u, 0) + 1; deg[v] = deg.get(v, 0) + 1
        return float(np.mean([deg.get(i, 0) for i in g["nodes"].id]))
    meta = {a: json.load(open(os.path.join(ROOT, "data", "processed", a, "meta.json"))) for a in DE + US}
    ex = {a: len(pd.read_csv(os.path.join(ROOT, "data", "processed", a, "existing.csv"))) for a in DE + US}
    nn = {a: len(pd.read_csv(os.path.join(ROOT, "data", "processed", a, "nodes.csv"))) for a in DE + US}
    paper_deg = {"hannover_1": 2.85, "hannover_2": 2.68, "dresden_1": 2.85, "dresden_2": 2.83}
    def t1(areas, with_paper):
        cols = "".join("c" * (2 if with_paper else 1) for _ in areas)
        top = " & ".join((r"\multicolumn{2}{c}{%s}" % TITLE[a]) if with_paper else TITLE[a] for a in areas)
        rules = "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(areas))) if with_paper else ""
        sub = (" & " + " & ".join("ours & paper" for _ in areas) + r"\\" + "\n") if with_paper else ""
        rows = []
        for lab, f in (("\\# nodes", lambda a: (f"{nn[a]}", f"{meta[a]['paper'][0]}" if meta[a].get('paper') else "")),
                       ("\\# exist. CS", lambda a: (f"{ex[a]}", f"{meta[a]['paper'][2]}" if meta[a].get('paper') else "")),
                       ("\\# of edges", lambda a: (f"{meta[a]['edges']}", f"{meta[a]['paper'][1]}" if meta[a].get('paper') else "")),
                       (r"\textit{nodedegree}", lambda a: (f"{degree(a):.2f}", f"{paper_deg.get(a, '')}"))):
            cells = [c for a in areas for c in (f(a) if with_paper else f(a)[:1])]
            rows.append(lab + " & " + " & ".join(cells) + r"\\")
        return (r"{\footnotesize\begin{tabular}{l" + cols + "}\n\\toprule\n & " + top + r"\\" + "\n" + rules + "\n" + sub + "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}")
    emit("ours_table1_datasets_de", t1(DE, True), "Statistics of the datasets: our reconstruction of the German areas next to the paper's Table 1. "
         r"Existing CS counts road nodes with at least one public charger (Bundesnetzagentur register, in service by 31 Dec 2021); the paper used Open Charge Map. \textit{nodedegree} is the mean number of streets per node.", width="15cm")
    emit("ours_table1_datasets_us", t1(US, False), "Statistics of the US datasets (OpenStreetMap 1 Jan 2026; existing CS from AFDC, public Level 2 and DC fast). "
         r"\textit{nodedegree} is the mean number of streets per node.", width="15cm")

    # ---- paper vs ours, scores
    def cmp_rows(exp):
        al = ["existing", "bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy", "pcrl"]
        lines = []
        for a in al:
            cells = []
            def pair(pv, ov):
                c = "" if a == "existing" else ("agree" if abs(ov - pv) <= 0.2 * abs(pv) else "disagree")   # within 20% of the paper's value
                return [(r"\textcolor{%s}{%s}" % (c, fmt(v, "score"))) if c else fmt(v, "score") for v in (pv, ov)]
            for d in DE:
                cells += pair(PAPER[d][a]["score"], V.get(exp, d, a, "score"))
            if exp == 1:
                cells += pair(np.mean([PAPER[d][a]["score"] for d in DE]), V.mean(1, DE, a, "score"))
            lines.append(SC[a] + " & " + " & ".join(cells) + r"\\")
        return lines
    top = " & ".join(r"\multicolumn{2}{c}{%s}" % TITLE[d] for d in DE) + r" & \multicolumn{2}{c}{Mean}"
    rules = "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(5))
    tab = (r"{\footnotesize\setlength{\tabcolsep}{4.5pt}\begin{tabular}{l" + "cc" * 5 + "}\n\\toprule\n & " + top + r"\\" + "\n" + rules + "\n & " +
           " & ".join("paper & ours" for _ in range(5)) + r"\\" + "\n\\midrule\n" + "\n".join(cmp_rows(1)) + "\n\\bottomrule\n\\end{tabular}}")
    emit("compare_paper_vs_ours_exp1_score", tab, r"\textit{score} in the incremental case: the paper's published numbers next to our runs on the reconstructed areas. "
         r"Green: ours within 20\% of the paper's value; red: further apart. The means agree closely (except \textsc{Charger-based Greedy}, whose published value does not follow from its own components); single areas do not.")
    al = ["existing", "bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy", "pcrl"]
    rows = [SC[a] + " & " + " & ".join([fmt(PAPER_T4[a][c], c) if c in ("travel_max", "wait_max") else fmt(PAPER_T4[a][c], c) for c in ("score", "benefit")] +
                                       [fmt(V.mean(2, DE, a, c), c) for c in ("score", "benefit")]) + r"\\" for a in al]
    tab = (r"{\footnotesize\begin{tabular}{lcccc}" "\n\\toprule\n" r" & \multicolumn{2}{c}{Paper (Table 4)} & \multicolumn{2}{c}{Ours}\\" "\n"
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n" r" & \textit{score} & \textit{benefit} & \textit{score} & \textit{benefit}\\" "\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}")
    emit("compare_paper_vs_ours_exp2_mean", tab, r"Mean over the four German areas in the non-incremental case: the paper's Table 4 next to our runs.", width="12cm")

    # ---- what the network adds: PCRL against controls (score)
    ctrl = ["pcrl", "pcrl_final", "pcrl_untrained", "random", "rule2", "bounding_optimising_plus"]
    hdr = " & ".join(r"\rotatebox{0}{%s}" % s for s in ("PCRL", "final net", "untrained net", "random", "incr.\\ by benefit", r"\textsc{B\&O +}"))
    lines = []
    for exp in (1, 2):
        lines.append(r"\midrule\multicolumn{7}{c}{%s}\\\midrule" % ("Incremental case (Experiment 1)" if exp == 1 else "Non-incremental case (Experiment 2)"))
        for d in DE + US:
            v = {a: V.get(exp, d, a, "score") for a in ctrl}
            best = max(round(x) for x in v.values() if abs(x) <= BAD)
            cells = [(r"\textbf{%s}" % fmt(v[a], "score")) if abs(v[a]) <= BAD and round(v[a]) == best else fmt(v[a], "score") for a in ctrl]
            lines.append(TITLE[d] + " & " + " & ".join(cells) + r"\\")
    tab = r"{\footnotesize\begin{tabular}{lcccccc}" "\n\\toprule\nArea & " + hdr + r"\\" + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}}"
    emit("ours_pcrl_vs_controls", tab, r"\textit{score} of PCRL against controls without learning. ``Final net'' is the network after 200,000 steps, ``untrained net'' the network before "
         r"any update, ``random'' picks one of the five actions uniformly, ``incr.\ by benefit'' always plays \textit{Increase by benefit}. Best per row in bold.", width="14cm")

    # ---- limitation: budget
    lines = []
    for d in DE + US:
        cells = [TITLE[d]]
        for exp in (1, 2):
            h = V.df[(V.df.exp == exp) & (V.df.dataset == d) & (V.df.algo == "pcrl") & (V.df.accounting == "corrected")]
            cells += [f"{100 * h.within_budget.mean():.0f}\\%", f"{h.cost.max() / 1e6:.2f}"]
        lines.append(" & ".join(cells) + r"\\")
    tab = (r"{\footnotesize\begin{tabular}{lcccc}" "\n\\toprule\n" r" & \multicolumn{2}{c}{Experiment 1} & \multicolumn{2}{c}{Experiment 2}\\" "\n"
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n" r"Area & within budget & max cost [M\texteuro] & within budget & max cost [M\texteuro]\\" "\n\\midrule\n" +
           "\n".join(lines[:4]) + "\n\\midrule\n" + "\n".join(lines[4:]) + "\n\\bottomrule\n\\end{tabular}}")
    emit("limitation_pcrl_budget", tab, r"PCRL evaluation episodes (3 seeds $\times$ 5) whose installed chargers cost at most the \texteuro{}5M budget, and the highest cost. "
         r"The released environment gives some chargers away (shared charger lists, refunded relocations). Every baseline stays within budget.", width="13cm")


# ---------------------------------------------------------------- maps
MAP_ALGOS = [("existing", "Existing Charging"), ("bounding_optimising_plus", "Bounding\\&Optimising +"), ("best_benefit", "BestBenefit"),
             ("highest_demand", "Highest Demand"), ("charger_greedy", "Charger-based Greedy"), ("pcrl", "PCRL")]


def pick_plan(V, exp, ds, algo):
    """plan as evaluated: baselines have one; PCRL and controls take the median seed, then its median evaluation episode"""
    if algo in ("existing", "bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy"):
        j = json.load(open(os.path.join(RES, ds, f"exp{1 if algo == 'existing' else exp}", f"{algo}_s0.json")))
        return j["runs"][0]["plan"], j["runs"][0]["released"]["score"]
    sc = V.seeds(exp, ds, algo, "score")
    seed = 1 + int(np.argsort(sc)[len(sc) // 2])
    j = json.load(open(os.path.join(RES, ds, f"exp{exp}", f"pcrl_s{seed}.json")))
    eps = j[{"pcrl": "released_best", "pcrl_final": "final"}[algo]]
    e = int(np.argsort([r["released"]["score"] for r in eps])[len(eps) // 2])
    return eps[e]["plan"], eps[e]["released"]["score"]


def panel(ds, plan, path, legend=True):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    g = pickle.load(open(os.path.join(NET, ds + "_edges.pkl"), "rb"))
    nodes = pd.read_csv(os.path.join(ROOT, "data", "processed", ds, "nodes.csv"))      # plans store row positions (pcrl.instance order)
    lat = nodes.y.mean()
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.add_collection(LineCollection(g["lines"], colors="#b5b5b5", linewidths=0.45, zorder=1))
    ax.scatter(nodes.x, nodes.y, s=0.6, c="#9a9a9a", lw=0, zorder=2, label="Normal road junction")
    if plan:
        pos = nodes[["x", "y"]].values[[n for n, _ in plan]]
        cap = np.array([7 * x[0] + 22 * x[1] + 50 * x[2] for _, x in plan], float)
        ax.scatter(pos[:, 0], pos[:, 1], s=0.3 + cap / 70.0, c="#ff0000", lw=0, zorder=3)   # filled, sized like the paper's Figure 3 at this panel size
    ax.scatter([], [], s=2.5, c="#ff0000", lw=0, label="Charging station")
    ax.set_aspect(1 / np.cos(np.radians(lat)))
    ax.autoscale_view(); ax.axis("off")
    if legend:
        h, l = ax.get_legend_handles_labels()
        corner = "lower right"
        if plan:                                    # as in the paper (lower right) unless stations sit there; then the emptiest corner
            px = (pos[:, 0] - nodes.x.min()) / np.ptp(nodes.x); py = (pos[:, 1] - nodes.y.min()) / np.ptp(nodes.y)
            cnt = {"lower right": ((px > .6) & (py < .25)).sum(), "lower left": ((px < .4) & (py < .25)).sum(),
                   "upper right": ((px > .6) & (py > .75)).sum(), "upper left": ((px < .4) & (py > .75)).sum()}
            if cnt["lower right"] > 0:
                corner = min(cnt, key=lambda k: (cnt[k], k != "lower right"))
        ax.legend(h[::-1], l[::-1], loc=corner, fontsize=6, markerscale=1.5, frameon=True, framealpha=1, edgecolor="#cccccc", borderpad=0.5)
    fig.savefig(path + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def maps():
    V = Vals()
    pdir = os.path.join(OUT, "maps", "panels"); os.makedirs(pdir, exist_ok=True)
    log = []
    for exp in (1, 2):
        for ds in DE + US:
            subs = []
            for k, (algo, label) in enumerate(MAP_ALGOS):
                if exp == 2 and algo == "existing":
                    plan, score = pick_plan(V, 1, ds, "existing")
                else:
                    plan, score = pick_plan(V, exp, ds, algo)
                f = os.path.join(pdir, f"{ds}_exp{exp}_{chr(97 + k)}_{algo}")
                panel(ds, plan, f)
                log.append(dict(exp=exp, area=ds, algo=algo, stations=len(plan), score=round(score)))
                lab = r"\textsc{" + label + "}." if algo != "pcrl" else "PCRL."
                subs.append(r"\begin{minipage}[t]{0.32\linewidth}\centering\includegraphics[width=\linewidth]{%s.pdf}\\[4pt]{\small\bfseries (%s) %s}\end{minipage}" % (f, chr(97 + k), lab))
            what = "Charging plans after applying different algorithms on %s%s. The thickness of the circle symbolises the capacity at the charging station." % (
                TITLE[ds], "" if exp == 1 else r" when starting without chargers (non-incremental case; (a) shows the existing chargers for reference)")
            body = (r"\begin{minipage}{\linewidth}\centering" + "\n" + "\\hfill".join(subs[:3]) + "\n\n\\vspace{6pt}\n" + "\\hfill".join(subs[3:]) + "\n"
                    r"\captionof{figure}{" + what + r"}\end{minipage}")
            tex_to(f"{ds}_exp{exp}", body, "maps", "17cm")
            tex_to(f"{ds}_exp{exp}_nocaption", body.split(r"\captionof")[0] + r"\end{minipage}", "maps", "17cm")
    pd.DataFrame(log).to_csv(os.path.join(OUT, "maps", "plans_shown.csv"), index=False)


# ---------------------------------------------------------------- study areas (Figure 2)
CITY = {"hannover": ["hannover_1", "hannover_2"], "dresden": ["dresden_1", "dresden_2"],
        "chicago": ["chicago_dense", "chicago_middle", "chicago_low"], "newyork": ["newyork_dense", "newyork_middle", "newyork_low"]}
COLOR = ["#1f1fff", "#ff1f1f", "#00a03c"]


def areas():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    d = os.path.join(OUT, "areas"); os.makedirs(d, exist_ok=True)
    for city, names in CITY.items():
        ctx = pickle.load(open(os.path.join(NET, f"_context_{city}.pkl"), "rb"))
        x0, y0, x1, y1 = ctx["box"]
        lat = (y0 + y1) / 2
        w = 6.0; h = w * (y1 - y0) / ((x1 - x0) * np.cos(np.radians(lat)))
        fig, ax = plt.subplots(figsize=(w, h))
        ax.add_collection(LineCollection(ctx["lines"], colors="#d4d4d4", linewidths=0.25, zorder=1))
        ax.add_collection(LineCollection(ctx["major"], colors="#8c8c8c", linewidths=0.7, zorder=2))
        gs = [pickle.load(open(os.path.join(NET, n + "_edges.pkl"), "rb")) for n in names]
        for i, g in enumerate(gs):
            ax.add_collection(LineCollection(g["lines"], colors=COLOR[i], linewidths=0.55, zorder=3))
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect(1 / np.cos(np.radians(lat))); ax.axis("off")
        fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
        pts = np.vstack([g["nodes"][["x", "y"]].values for g in gs]); placed = []
        hit = lambda a, b: not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])
        for i, (n, g) in enumerate(zip(names, gs)):
            own = g["nodes"][["x", "y"]].values; cx, cy = np.median(own, axis=0)
            rad = max(np.ptp(own[:, 0]) * np.cos(np.radians(lat)), np.ptp(own[:, 1])) / 2
            best = None
            for k in (0.6, 0.9, 1.2, 1.6):
                for ang in np.radians(np.arange(0, 360, 22.5)):
                    x, y = cx + k * rad * np.cos(ang) / np.cos(np.radians(lat)), cy + k * rad * np.sin(ang)
                    t = ax.text(x, y, TITLE[n], color=COLOR[i], fontsize=11, fontweight="bold", ha="center", va="center", zorder=4,
                                bbox=dict(facecolor="white", alpha=0.85, lw=0, pad=1))
                    e = inv.transform(t.get_window_extent(r).get_points()); tb = (e[0, 0], e[0, 1], e[1, 0], e[1, 1])
                    over = int(((pts[:, 0] >= tb[0]) & (pts[:, 0] <= tb[2]) & (pts[:, 1] >= tb[1]) & (pts[:, 1] <= tb[3])).sum())
                    out = not (tb[0] >= x0 and tb[2] <= x1 and tb[1] >= y0 and tb[3] <= y1)
                    sc = over + 1000 * out + 1000 * sum(hit(tb, o) for o in placed) + 5 * k
                    if best is None or sc < best[0]:
                        if best: best[1].remove()
                        best = (sc, t, tb)
                    else:
                        t.remove()
            placed.append(best[2])
        f = os.path.join(d, f"{city}_areas")
        fig.savefig(f + ".pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(f + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02, facecolor="white")
        plt.close(fig); print("wrote", f)


if __name__ == "__main__":
    what = sys.argv[1:] or ["tables", "maps", "areas"]
    for w in what:
        globals()[w]()
