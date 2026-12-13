"""Run the whole study with one command: download the data, build the datasets, test, train and evaluate all three
implementations, then write the reports, analysis and figures.

    python run_all.py                       everything, in order (stops at the first failing step)
    python run_all.py --workers 6           parallel training jobs (default: up to 5; each needs about 2 GB of memory)
    python run_all.py --from impl1m         resume from a stage
    python run_all.py --stages reports analysis figures      only these stages
    python run_all.py --list                show the stages and their commands

Every step can be stopped and restarted: downloads, datasets and finished training jobs are kept and skipped. A full run takes
roughly a day on 8 cores, almost all of it DQN training (Implementation 1: 400 jobs, 1-M: 60 trainings plus controls,
Implementation 2: 81 trainings plus baselines and controls).

Stages:
  download   raw inputs into data/raw                                          pipeline.download
  prepare    road networks, processed datasets, road geometry with speeds    pipeline.networks, pipeline.build, pipeline.geometry
  test       unit and equivalence tests against the released code            pytest tests
  impl1      Implementation 1: the released method on 4 German + 6 US areas  experiments.run, experiments.aggregate
  impl1m     Implementation 1-M: the budget leak fixed (rung r1), 10 areas     experiments.run2 --impl1m
  impl2      Implementation 2: ablation ladder and final configuration (US)   experiments.run2
  reports    Markdown tables in results/reports                              experiments.final_tables, report1m, report2
  analysis   placement comparison, one-rule controls, location shuffle       experiments.figures2 compare controls, analysis2
  figures    paper-style tables and maps (needs pdflatex; skipped without it) experiments.figures, figures2 maps, tables2
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = [sys.executable, "-W", "ignore"]


def find_latex():
    """pdflatex on the PATH, or in a TinyTeX install (which is often left off the PATH); returns its folder or None"""
    hit = shutil.which("pdflatex")
    if hit:
        return os.path.dirname(hit)
    home = os.path.expanduser("~")
    for pat in ("Library/TinyTeX/bin/*/pdflatex", ".TinyTeX/bin/*/pdflatex", "AppData/Roaming/TinyTeX/bin/*/pdflatex.exe"):
        for f in glob.glob(os.path.join(home, pat)):
            return os.path.dirname(f)
    return None


def stages(workers, latex):
    w = ["--workers", str(workers)]
    run2 = PY + ["-m", "experiments.run2"]
    s = {
        "download": [PY + ["-m", "pipeline.download"]],
        "prepare": [PY + ["-m", "pipeline.networks"], PY + ["-m", "pipeline.build"], PY + ["-m", "pipeline.geometry"]],
        "test": [PY + ["-m", "pytest", "-q", "tests"]],
        "impl1": [PY + ["-m", "experiments.run", "--algos", "baselines", "controls"] + w,
                  PY + ["-m", "experiments.run", "--algos", "pcrl"] + w,
                  PY + ["-m", "experiments.run"] + w,                                   # second pass: retries anything that failed
                  PY + ["-m", "experiments.aggregate"]],
        "impl1m": [run2 + ["--impl1m", "--kind", "train"] + w,
                   run2 + ["--impl1m", "--kind", "train"] + w,                          # retry pass
                   run2 + ["--impl1m", "--kind", "other"] + w],
        "impl2": [run2 + ["--kind", "train"] + w,
                  run2 + ["--kind", "other"] + w,                                       # needs Implementation 1's results
                  run2 + ["--kind", "all"] + w],                                        # retry pass
        "reports": [PY + ["-m", "experiments.final_tables"], PY + ["-m", "experiments.report1m"], PY + ["-m", "experiments.report2"]],
        "analysis": [PY + ["-m", "experiments.figures2", "compare", "controls"], PY + ["-m", "experiments.analysis2", "shuffle"]],
        "figures": [PY + ["-m", "experiments.figures", "areas"]] + (
            [PY + ["-m", "experiments.figures", "tables", "maps"], PY + ["-m", "experiments.figures2", "maps"], PY + ["-m", "experiments.tables2"]]
            if latex else []),
    }
    return s


def main():
    ap = argparse.ArgumentParser(description="Run the whole study.", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--workers", type=int, default=max(1, min(5, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--from", dest="start", help="first stage to run")
    ap.add_argument("--stages", nargs="+", help="run only these stages")
    ap.add_argument("--list", action="store_true", help="show the stages and their commands, then stop")
    a = ap.parse_args()
    texdir = find_latex()
    latex = texdir is not None
    env = dict(os.environ)
    if latex and texdir not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = texdir + os.pathsep + env.get("PATH", "")
    plan = stages(a.workers, latex)
    names = list(plan)
    for n in (a.stages or []) + ([a.start] if a.start else []):
        if n not in plan:
            ap.error(f"unknown stage {n!r}; stages: {', '.join(names)}")
    if a.stages:
        names = [n for n in names if n in a.stages]
    elif a.start:
        names = names[names.index(a.start):]
    if a.list:
        for n in names:
            print(n)
            for cmd in plan[n]:
                print("   ", " ".join(c for c in cmd if c not in PY[:3] or c == "-m"))
        return 0
    if "figures" in names and not latex:
        print("note: pdflatex not found, so the figures stage makes only the study-area maps (Matplotlib). Install TeX Live or TinyTeX "
              "for the paper-style tables and composed plan maps, then run: python run_all.py --stages figures\n")
    t0 = time.time()
    for n in names:
        print(f"\n=== {n} ({time.strftime('%H:%M')})", flush=True)
        for cmd in plan[n]:
            print("$", " ".join(cmd[3:] if cmd[:3] == PY else cmd), flush=True)
            r = subprocess.run(cmd, cwd=ROOT, env=env)
            if r.returncode:
                print(f"\nStage {n!r} failed (exit code {r.returncode}). Fix the problem, then resume with: python run_all.py --from {n}")
                return r.returncode
    print(f"\nDone in {(time.time() - t0) / 3600:.1f} h. Reports: results/reports/, figures: figures/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
