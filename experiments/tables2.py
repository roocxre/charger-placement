"""Paper-style tables (as figures/tables/, experiments/figures.py) comparing the implementations.

    python -m experiments.tables2          (needs pdflatex on PATH)

figures/impl1m/tables/   Implementation 1 against Implementation 1-M, paper score (corrected accounting), all 10 areas
    exp<e>_<city>            Tables 2-3 layout per city: existing, the four baselines (the same plans in both), PCRL 1 and PCRL 1-M
    mean_exp<e>_<de|us>      Table 4 layout: mean over the German / US areas
    pcrl_vs_controls         PCRL 1 and 1-M against the one-rule controls in 1-M's environment
    budget                   PCRL evaluation episodes within the 5 M EUR budget, highest cost
figures/impl2/tables/    Implementation 1-M against Implementation 2, 6 US areas, Implementation 2's score (+ paper and LODES score)
    exp<e>_<city>            per city: each baseline and PCRL in both implementations
    mean_exp<e>_us           mean over the US areas
    success                  the success criterion: best baseline and PCRL, Implementation 2 / 1-M, three scores
    pcrl_vs_controls         PCRL against the one-rule controls, each implementation in its own environment
    location_shuffle         the same plans with their new stations at random junctions

Values: per seed the median of 5 evaluation episodes, then the median over 3 seeds (baselines: one plan). Empty plans score 0 %.
"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from experiments.final_tables import DE, US, TITLE, BAD
from experiments.figures import tex_to, SC
from experiments import figures2 as F

ROOT = F.ROOT
BASE = F.BASE
GROUPS = [("hannover", "Hannover", ["hannover_1", "hannover_2"]), ("dresden", "Dresden", ["dresden_1", "dresden_2"]),
          ("chicago", "Chicago", ["chicago_dense", "chicago_middle", "chicago_low"]), ("newyork", "New York", ["newyork_dense", "newyork_middle", "newyork_low"])]
CASE = {1: "incremental case (Experiment 1)", 2: "non-incremental case (Experiment 2)"}
LEG = (r"\textuparrow: higher is better, \textdownarrow: lower is better. Best value per column in bold (Existing Charging excluded). "
       r"Median over 3 training seeds, each the median of 5 evaluation episodes; baselines have one plan.")
HIGHER = {"score", "benefit", "paper", "lodes"}


def fmt(v, c):
    if v is None or v != v:
        return "-"
    if abs(v) > BAD:
        return "collapsed"
    if c in ("travel_max", "wait_max"):
        return f"{v:.2f}"
    if c == "cost":
        return f"{v:.2f}"
    return f"{v:.0f}".replace("-", "$-$") + r"\%"


def bold(rows, cols):
    """rows: [(label, impl_tag, {col: value})]; returns formatted cells with the best per column in bold"""
    out = [[fmt(v[c], c) for c in cols] for _, _, v in rows]
    for j, c in enumerate(cols):
        if c == "cost":
            continue
        cand = [(i, float(out[i][j].replace(r"\%", "").replace("$-$", "-"))) for i, (lab, _, v) in enumerate(rows)
                if lab != "existing" and out[i][j] not in ("-", "collapsed")]
        if not cand:
            continue
        best = (max if c in HIGHER else min)(x for _, x in cand)
        for i, x in cand:
            if x == best:
                out[i][j] = r"\textbf{" + out[i][j] + "}"
    return out


def table(sections, heads, cols, tagname="Impl."):
    """sections: [(title, rows)], rows as for bold(); consecutive rows with the same label share a \\multirow"""
    n = len(cols) + 2
    body = ""
    for title, rows in sections:
        body += r"\midrule" "\n"
        if title:
            body += r"\multicolumn{%d}{c}{%s}\\" % (n, title) + "\n" + r"\midrule" + "\n"
        cells = bold(rows, cols)
        i = 0
        while i < len(rows):
            lab = rows[i][0]
            k = 1
            while i + k < len(rows) and rows[i + k][0] == lab:
                k += 1
            for m in range(k):
                name = (r"\multirow{%d}{*}{%s}" % (k, SC.get(lab, lab)) if k > 1 else SC.get(lab, lab)) if m == 0 else ""
                body += name + " & " + rows[i + m][1] + " & " + " & ".join(cells[i + m]) + r"\\" + "\n"
            if k > 1 and i + k < len(rows):
                body += r"\cmidrule(lr){2-%d}" % n + "\n"
            i += k
    return (r"{\footnotesize\setlength{\tabcolsep}{4.5pt}\begin{tabular}{ll" + "c" * len(cols) + "}\n\\toprule\n" + heads + body + "\\bottomrule\n\\end{tabular}}")


def emit(sub, name, tab, caption, width="17cm"):
    tex_to(name, r"\begin{minipage}{\linewidth}\captionof{table}{" + caption + r"}\centering" + "\n" + tab + r"\end{minipage}", sub, width)
    tex_to(name + "_nocaption", r"\centering " + tab, sub, width)


def med(df, keys, cols):
    """per seed median over episodes, then median over seeds. Cost columns of an empty plan are undefined: a seed whose median
    episode is empty makes them undefined, and so does a median over seeds that needs that seed ("-", not another seed's value)."""
    per = df.groupby(keys + ["seed"])[cols].median()
    return per.groupby(keys)[cols].agg(lambda v: v.median(skipna=False) if v.isna().sum() * 2 >= len(v) else v.median())


# ---------------------------------------------------------------- Implementation 1 against 1-M
C1 = ["score", "benefit", "wait", "travel", "charging", "travel_max", "wait_max", "cost"]
HEAD1 = (r"\multirow{2}{*}{Algorithm} & \multirow{2}{*}{Impl.} & \multicolumn{2}{c}{Score \textuparrow} & \multicolumn{5}{c}{Cost \textdownarrow} & \multirow{2}{*}{spent [M\texteuro]}\\" "\n"
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}" "\n"
         r" & & \textit{score} & \textit{benefit} & \textit{wait} & \textit{travel} & \textit{charging} & \textit{travel}\textsubscript{\textit{max}} [min] & \textit{wait}\textsubscript{\textit{max}} [min] & \\" "\n")


def data_1m():
    d = pd.read_csv(os.path.join(ROOT, "results/impl1/runs.csv"))
    d = d[(d.accounting == "corrected") & d.dataset.isin(DE + US) & d.algo.isin(["existing", "pcrl"] + BASE)].copy()
    d["method"] = d.algo.replace({"pcrl": "pcrl_1"})
    d = d.rename(columns={"dataset": "area"})[["area", "exp", "method", "seed", "cost", "within_budget"] + C1[:-1]]
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results/impl1m/*/exp*/pcrl_r1_s*.json"))):
        j = json.load(open(f))
        for r in j["selected"]:
            p = r.get("paper") or dict(score=0.0, benefit=0.0)
            rows.append(dict(area=j["area"], exp=j["exp"], method="pcrl_1m", seed=j["seed"], cost=r["cost"], within_budget=r["within_budget"],
                             **{c: p.get(c, np.nan) for c in C1[:-1]}))
    d = pd.concat([d, pd.DataFrame(rows)], ignore_index=True)
    d["cost"] = d.cost / 1e6
    return d


def rows_1m(V, exp, area):
    get = lambda m: {c: V.get((area, exp, m), pd.Series(dtype=float)).get(c, np.nan) for c in C1}
    out = [("existing", "", get("existing"))]
    out += [(b, "1 = 1-M", get(b)) for b in BASE]
    out += [("pcrl", "1", get("pcrl_1")), ("pcrl", "1-M", get("pcrl_1m"))]
    return out


def impl1m_tables():
    sub = "impl1m/tables"
    d = data_1m()
    m = med(d, ["area", "exp", "method"], C1)
    V = {k: m.loc[k] for k in m.index}
    note = (r" Paper score as Implementation 1 computes it (corrected accounting), \% of the existing chargers. The baselines never had the budget leak, so "
            r"Implementation 1-M uses Implementation 1's plans. Implementation 1's PCRL often spends more than the \texteuro{}5M budget (column spent).")
    for exp in (1, 2):
        for key, city, areas in GROUPS:
            secs = [(TITLE[a], rows_1m(V, exp, a)) for a in areas]
            emit(sub, f"exp{exp}_{key}", table(secs, HEAD1, C1), f"Implementation 1 against Implementation 1-M on the {city} datasets, {CASE[exp]}. " + LEG + note)
        for key, place, areas in (("de", "four German areas", DE), ("us", "six US areas", US)):
            per = [dict(rows_1m(V, exp, a)[i][2]) for a in areas for i in range(7)]
            labs = rows_1m(V, exp, areas[0])
            rows = []
            for i, (lab, tag, _) in enumerate(labs):
                vals = [rows_1m(V, exp, a)[i][2] for a in areas]
                rows.append((lab, tag, {c: (np.nan if any(v[c] != v[c] for v in vals) else float(np.mean([v[c] for v in vals]))) for c in C1}))
            extra = r" The US mean is dominated by the areas with 3--4 existing stations." if key == "us" else ""
            if exp == 2 and key == "us":
                extra += r" Implementation 1-M's PCRL leaves New York dense empty in 2 of 3 seeds (score 0\%, other columns undefined, so its means show ``-'')."
            emit(sub, f"mean_exp{exp}_{key}", table([("", rows)], HEAD1, C1), f"Mean over the {place}, {CASE[exp]}: Implementation 1 against Implementation 1-M. " + LEG + note + extra)

    # PCRL against controls (1-M environment)
    df, ps = F.controls_data()
    cols = ["pcrl_1", "pcrl", "random", "rule0", "rule1", "rule2", "rule4"]
    hdr = " & ".join(("PCRL 1", "PCRL 1-M", "random", "create (ben.)", "create (dem.)", "increase", "relocate"))
    p1 = d[d.method == "pcrl_1"].groupby(["area", "exp", "seed"]).score.median().groupby(["area", "exp"]).median()
    lines = []
    for exp in (1, 2):
        lines.append(r"\midrule\multicolumn{%d}{c}{%s}\\\midrule" % (len(cols) + 1, CASE[exp][0].upper() + CASE[exp][1:]))
        for a in DE + US:
            h = df[(df.impl == "1m") & (df.exp == exp) & (df.area == a)]
            v = h.groupby("method").score.median().to_dict()
            v["pcrl"] = float(np.median(ps[(ps.impl == "1m") & (ps.exp == exp) & (ps.area == a) & (ps.method == "pcrl")].score))
            v["pcrl_1"] = float(p1.loc[(a, exp)])
            best = max(round(v[c]) for c in cols[1:])
            cells = [(r"\textbf{%s}" % fmt(v[c], "score")) if c != "pcrl_1" and round(v[c]) == best else fmt(v[c], "score") for c in cols]
            lines.append(TITLE[a] + " & " + " & ".join(cells) + r"\\")
    tab = r"{\footnotesize\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\nArea & " + hdr + r"\\" + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}}"
    emit(sub, "pcrl_vs_controls", tab, r"Paper \textit{score} of PCRL against playing one rule every step in Implementation 1-M's environment (5 evaluation episodes, median). "
         r"``Increase'' stands for both increase rules, which score identically; once every station has 8 chargers it opens stations at random junctions. "
         r"Best per row in bold among the 1-M columns. PCRL 1 ran in the released environment, which gives chargers away, and is shown for reference.", "15cm")

    # budget
    lines = []
    for a in DE + US:
        cells = [TITLE[a]]
        for exp in (1, 2):
            for mth in ("pcrl_1", "pcrl_1m"):
                h = d[(d.area == a) & (d.exp == exp) & (d.method == mth)]
                cells += [f"{100 * h.within_budget.astype(float).mean():.0f}\\%", f"{h.cost.max():.2f}"]
        lines.append(" & ".join(cells) + r"\\")
    tab = (r"{\footnotesize\begin{tabular}{lcccccccc}" "\n\\toprule\n"
           r" & \multicolumn{4}{c}{Experiment 1} & \multicolumn{4}{c}{Experiment 2}\\" "\n" r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}" "\n"
           r" & \multicolumn{2}{c}{Impl.~1} & \multicolumn{2}{c}{Impl.~1-M} & \multicolumn{2}{c}{Impl.~1} & \multicolumn{2}{c}{Impl.~1-M}\\" "\n"
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
           r"Area & in budget & max [M\texteuro] & in budget & max [M\texteuro] & in budget & max [M\texteuro] & in budget & max [M\texteuro]\\" "\n\\midrule\n" +
           "\n".join(lines[:4]) + "\n\\midrule\n" + "\n".join(lines[4:]) + "\n\\bottomrule\n\\end{tabular}}")
    emit(sub, "budget", tab, r"PCRL evaluation episodes (3 seeds $\times$ 5) whose installed chargers cost at most the \texteuro{}5M budget, and the highest cost: "
         r"Implementation 1 (released environment, which gives chargers away) against Implementation 1-M (budget leak fixed).", "15cm")


# ---------------------------------------------------------------- Implementation 1-M against Implementation 2
C2 = ["score", "benefit", "wait", "travel", "charging", "travel_max", "wait_max", "paper", "lodes"]
SRC2 = {"score": "imp2_score", "benefit": "imp2_benefit", "wait": "imp2_wait", "travel": "imp2_travel", "charging": "imp2_charging",
        "travel_max": "imp2_drive_max_min", "wait_max": "imp2_wait_max_min", "paper": "paper_score", "lodes": "lodes_score"}
HEAD2 = (r"\multirow{2}{*}{Algorithm} & \multirow{2}{*}{Impl.} & \multicolumn{2}{c}{Score \textuparrow} & \multicolumn{5}{c}{Cost \textdownarrow} & \multicolumn{2}{c}{Other scores \textuparrow}\\" "\n"
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-9}\cmidrule(lr){10-11}" "\n"
         r" & & \textit{score} & \textit{benefit} & \textit{wait} & \textit{travel} & \textit{charging} & \textit{drive}\textsubscript{\textit{max}} [min] & \textit{wait}\textsubscript{\textit{max}} [min] & paper & LODES\\" "\n")
NOTE2 = (r" Columns score to wait\textsubscript{max}: Implementation 2's model (road-network distances and speeds, demand-weighted benefit), \% of the existing chargers "
         r"under the same model; drive\textsubscript{max} is the longest drive to the assigned station. Paper: the paper's score (Implementation 1's model). "
         r"LODES: Implementation 2's score with jobs-based demand that no method trained on. Baselines: Implementation 1-M uses Implementation 1's plans; "
         r"Implementation 2 reruns the paper's four rules in its own model.")


def data_2():
    d = pd.read_csv(os.path.join(ROOT, "results/impl2/runs.csv"))
    keep = ["existing", "pcrl_1m", "pcrl_r6"] + BASE + [b + "_imp2model" for b in BASE]
    d = d[d.method.isin(keep)].copy()
    for c, src in SRC2.items():
        d[c] = d[src]
    d.loc[d.stations == 0, "benefit"] = 0.0             # an empty plan covers nothing
    return d


def rows_2(V, exp, area):
    get = lambda m: {c: V[(area, exp, m)][c] if (area, exp, m) in V else np.nan for c in C2}
    out = [("existing", "", get("existing"))]
    for b in BASE:
        out += [(b, "1-M", get(b)), (b, "2", get(b + "_imp2model"))]
    return out + [("pcrl", "1-M", get("pcrl_1m")), ("pcrl", "2", get("pcrl_r6"))]


def impl2_tables():
    sub = "impl2/tables"
    d = data_2()
    m = med(d, ["area", "exp", "method"], C2)
    V = {k: m.loc[k] for k in m.index}
    for exp in (1, 2):
        for key, city, areas in GROUPS[2:]:
            secs = [(TITLE[a], rows_2(V, exp, a)) for a in areas]
            emit(sub, f"exp{exp}_{key}", table(secs, HEAD2, C2), f"Implementation 1-M against Implementation 2 on the {city} datasets, {CASE[exp]}. " + LEG + NOTE2, "18.5cm")
        labs = rows_2(V, exp, US[0])
        rows = []
        for i, (lab, tag, _) in enumerate(labs):
            vals = [rows_2(V, exp, a)[i][2] for a in US]
            rows.append((lab, tag, {c: (np.nan if any(v[c] != v[c] for v in vals) else float(np.mean([v[c] for v in vals]))) for c in C2}))
        extra = r" The mean is dominated by the areas with 3--4 existing stations."
        if exp == 2:
            extra += r" Implementation 1-M's PCRL leaves New York dense empty in 2 of 3 seeds (score 0\%, cost columns undefined, so those means show ``-'')."
        emit(sub, f"mean_exp{exp}_us", table([("", rows)], HEAD2, C2), f"Mean over the six US areas, {CASE[exp]}: Implementation 1-M against Implementation 2. " + LEG + NOTE2 + extra, "18.5cm")

    # success criterion: ratios Impl. 2 / 1-M, geometric mean over areas
    def gm(v):
        v = np.asarray(v, float); ok = v[np.isfinite(v) & (v > 0)]
        return (f"{np.exp(np.log(ok).mean()):.2f}" + (r"$^{*}$" if len(ok) < len(v) else "")) if len(ok) else "-"
    lines = []
    for what, key1, key2 in (("Best paper baseline", "base", "base"), ("PCRL", "pcrl_1m", "pcrl_r6")):
        cells = []
        for exp in (1, 2):
            for c in ("score", "lodes", "paper"):
                r = []
                for a in US:
                    if key1 == "base":
                        v1 = max(V[(a, exp, b)][c] for b in BASE); v2 = max(V[(a, exp, b + "_imp2model")][c] for b in BASE)
                    else:
                        v1, v2 = V[(a, exp, key1)][c], V[(a, exp, key2)][c]
                    r.append(v2 / v1 if v1 > 0 else np.nan)
                g = gm(r)
                cells.append(r"\textbf{%s}" % g if g[:4].replace(".", "").isdigit() and float(g[:4]) > 1 else g)
        lines.append(what + " & " + " & ".join(cells) + r"\\")
    hd = " & ".join(["Impl.~2 score", "LODES", "paper"] * 2)
    tab = (r"{\footnotesize\begin{tabular}{lcccccc}" "\n\\toprule\n" r" & \multicolumn{3}{c}{Experiment 1} & \multicolumn{3}{c}{Experiment 2}\\" "\n"
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n" r"Implementation 2 $\div$ 1-M & " + hd + r"\\" "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}}")
    emit(sub, "success", tab, r"The success criterion: Implementation 2 against Implementation 1-M, geometric mean over the six US areas of the ratio Implementation 2 $\div$ 1-M "
         r"(above 1 in bold: Implementation 2 better). Baselines: the best of the paper's four in each area. Each column scores every plan with the same model. "
         r"$^{*}$ Five areas: in New York dense, Experiment 2, Implementation 1-M's PCRL plan is empty (0\%), so the ratio is undefined.", "15cm")

    # PCRL against controls, each implementation in its own environment and on its own score
    df, ps = F.controls_data()
    cols = ["pcrl", "random", "rule0", "rule1", "rule2", "rule4"]
    lines = []
    for exp in (1, 2):
        lines.append(r"\midrule\multicolumn{13}{c}{%s}\\\midrule" % (CASE[exp][0].upper() + CASE[exp][1:]))
        for a in US:
            cells = []
            for impl in ("1m", "2"):
                h = df[(df.impl == impl) & (df.exp == exp) & (df.area == a)]
                v = h.groupby("method").score.median().to_dict()
                v["pcrl"] = float(np.median(ps[(ps.impl == impl) & (ps.exp == exp) & (ps.area == a) & (ps.method == "pcrl")].score))
                best = max(round(v[c]) for c in cols)
                cells += [(r"\textbf{%s}" % fmt(v[c], "score")) if round(v[c]) == best else fmt(v[c], "score") for c in cols]
            lines.append(TITLE[a] + " & " + " & ".join(cells) + r"\\")
    sh = " & ".join(("PCRL", "random", "create (ben.)", "create (dem.)", "increase", "relocate"))
    tab = (r"{\scriptsize\setlength{\tabcolsep}{3.5pt}\begin{tabular}{l" + "c" * 12 + "}\n\\toprule\n"
           r" & \multicolumn{6}{c}{Implementation 1-M (paper score)} & \multicolumn{6}{c}{Implementation 2 (Implementation 2 score)}\\" "\n"
           r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}" "\n" "Area & " + sh + " & " + sh + r"\\" + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}}")
    emit(sub, "pcrl_vs_controls", tab, r"PCRL against playing one rule every step, each implementation in its own environment and on its own training score "
         r"(controls: 5 evaluation episodes, median). ``Increase'' stands for both increase rules, which score identically; once every station has 8 chargers "
         r"it opens stations at random junctions. Best per row and implementation in bold.", "18cm")

    # location shuffle
    sh = pd.read_csv(os.path.join(ROOT, "results", "shuffle_test.csv"))
    lines = []
    for exp in (1, 2):
        lines.append(r"\midrule\multicolumn{7}{c}{%s}\\\midrule" % (CASE[exp][0].upper() + CASE[exp][1:]))
        for a in US:
            cells = []
            for impl in ("1m", "2"):
                for what in ("best baseline", "PCRL", "increase rule"):
                    h = sh[(sh.impl == impl) & (sh.area == a) & (sh.exp == exp) & (sh.plan == what)]
                    r = float(np.median(h.shuffled / h.original)) if len(h) and h.original.iloc[0] > 0 else np.nan
                    cells.append("-" if r != r else (r"\textbf{%.2f}" % r if r >= 1.05 else f"{r:.2f}"))
            lines.append(TITLE[a] + " & " + " & ".join(cells) + r"\\")
    hd = " & ".join(["best baseline", "PCRL", "increase"] * 2)
    tab = (r"{\footnotesize\begin{tabular}{lcccccc}" "\n\\toprule\n" r" & \multicolumn{3}{c}{Implementation 1-M (paper score)} & \multicolumn{3}{c}{Implementation 2 (Impl.~2 score)}\\" "\n"
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}" "\n" "Area & " + hd + r"\\" + "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}}")
    emit(sub, "location_shuffle", tab, r"Does location matter? Score of each plan with its new stations moved to random free junctions (same chargers, same cost; "
         r"existing stations kept), divided by the original score; median of 5 random draws. 1.00: location does not matter; bold: random sites score at least 5\% higher. "
         r"Best baseline: the best of the paper's four in that implementation; PCRL: median seed, median episode; increase: the increase control.", "16cm")


# ---------------------------------------------------------------- PCRL's advantage against seed spread (figures/impl2/analysis/)
def seed_advantage_tables():
    from experiments.analysis2 import seed_advantage, SCORES
    sub = "impl2/analysis"
    for col, name in (("imp2_score", "seed_advantage"), ("lodes_score", "seed_advantage_lodes"), ("paper_score", "seed_advantage_paper")):
        sa = seed_advantage(col)
        lines = []
        for exp in (1, 2):
            lines.append(r"\midrule\multicolumn{8}{c}{%s}\\\midrule" % (CASE[exp][0].upper() + CASE[exp][1:]))
            for r in sa[sa.exp == exp].itertuples(index=False):
                seeds = lambda v: ", ".join(f"{x:.0f}" for x in sorted(v))
                d = "-" if r.delta != r.delta else f"{100 * r.delta:+.0f}".replace("-", "$-$") + r"\%"
                if r.verdict != "within seed spread":
                    d = r"\textbf{%s}" % d
                rng = lambda v: "-" if v != v else f"{100 * v:.0f}" + r"\%"
                lines.append(" & ".join([TITLE[r.area], seeds(r.s1m), seeds(r.s2), d, rng(r.range1m), rng(r.range2), f"{r.pairs:g}/9", r.verdict]) + r"\\")
            c = sa[sa.exp == exp].verdict.value_counts()
            lines.append(r"\midrule\multicolumn{8}{l}{\textit{Implementation 2 ahead in %d of 6, 1-M ahead in %d, within the seed spread in %d}}\\" % (
                c.get("Impl. 2 ahead", 0), c.get("1-M ahead", 0), c.get("within seed spread", 0)))
        tab = (r"{\footnotesize\setlength{\tabcolsep}{4.5pt}\begin{tabular}{lccccccl}" "\n\\toprule\n"
               r"Area & 1-M seeds & Impl.~2 seeds & $\Delta$ & 1-M range & Impl.~2 range & pairs & verdict\\" "\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}}")
        emit(sub, name, tab, r"PCRL's advantage against the spread between training seeds, Implementation 2 against Implementation 1-M (%s, \%% of the existing chargers). "
             r"Seeds: each the median of its 5 evaluation episodes, lowest first. $\Delta$: Implementation 2's median seed $\div$ 1-M's median seed $-$ 1. "
             r"Range: (best $-$ worst seed) $\div$ median seed. Pairs: how many of the $3 \times 3$ seed pairs Implementation 2 wins (ties count half; the Mann--Whitney $U$). "
             r"9/9 is the strongest evidence three seeds can give (one-sided exact $p = 0.05$), 0/9 the same for 1-M; $\Delta$ in bold. "
             r"In New York dense, Experiment 2, two of 1-M's seeds leave the plan empty (0\%%), so $\Delta$ is undefined." % SCORES[col], "17cm")


if __name__ == "__main__":
    for w in sys.argv[1:] or ["impl1m_tables", "impl2_tables", "seed_advantage_tables"]:
        globals()[w]()
