"""Implementation 2 jobs (US areas). Finished jobs are skipped, so a run can be stopped and restarted.

  python -m experiments.run2 --list
  python -m experiments.run2 --kind train --workers 5          ablation ladder (3 areas, Exp. 1, r1-r6) and the final rung on all areas
  python -m experiments.run2 --kind other --workers 2          baselines, controls, Implementation 1 plans re-scored
  python -m experiments.run2 --impl1m --kind train --workers 5 Implementation 1-M (r1 on all 10 areas) -> results/impl1m/
Results: results/impl2/<area>/exp<e>/<name>.json
"""
import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pcrl2.config import ABLATION_AREAS, FINAL, RUNGS, US

IMPL1M = os.environ.get("PCRL_IMPL1M") == "1"                   # Implementation 1-M: r1 on Implementation 1's 10 areas
RES = os.path.join(ROOT, "results", "impl1m" if IMPL1M else "impl2")
IMPL1_AREAS = ["dresden_1", "dresden_2", "hannover_1", "hannover_2"] + list(US)
R1 = os.path.join(ROOT, "results", "impl1")
START = {1: "existing", 2: "empty"}
EVAL_EPISODES = 5
SEEDS = (1, 2, 3)


def path(area, exp, name):
    return os.path.join(RES, area, f"exp{exp}", name + ".json")


def impl1m_jobs():
    """Implementation 1-M: Implementation 1 (paper model, released action rules, checkpoint rule, observations and reward)
    with only the bookkeeping defects fixed (A1-A3, rung r1), on all 10 areas, both experiments, 3 seeds."""
    return [("train", a, e, "r1", seed) for seed in SEEDS for a in IMPL1_AREAS for e in (1, 2)]


def train_jobs():
    if IMPL1M:
        return impl1m_jobs()
    jobs = []
    for seed in SEEDS:
        for rung in RUNGS:
            for a in ABLATION_AREAS:
                jobs.append(("train", a, 1, rung, seed))
        for a in US:
            for e in (1, 2):
                if not (e == 1 and a in ABLATION_AREAS):
                    jobs.append(("train", a, e, FINAL, seed))
    return jobs


CONTROLS = ("random", "rule0", "rule1", "rule2", "rule3", "rule4")


def other_jobs():
    if IMPL1M:                                  # Implementation 1-M: the one-rule controls in its own environment (r1)
        return [("control", a, e, "r1", algo) for a in IMPL1_AREAS for e in (1, 2) for algo in CONTROLS]
    jobs = []
    for a in US:
        for e in (1, 2):
            jobs.append(("impl1", a, e, None, None))
            for obj in ("paper", "imp2"):
                for algo in ("coverage_greedy", "coverage_ilp", "score_greedy"):
                    jobs.append(("baseline", a, e, obj, algo))
            for rung in ("r4", FINAL):
                for algo in CONTROLS:
                    jobs.append(("control", a, e, rung, algo))
            for algo in ("bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy"):
                jobs.append(("paperbase", a, e, "imp2", algo))           # the paper's baselines rerun in Implementation 2's model
    return jobs


def name_of(job):
    kind, a, e, x, y = job
    if kind == "train":
        return f"pcrl_{x}_s{y}"
    if kind == "baseline":
        return f"{y}_{x}"
    if kind == "control":
        return f"{y}_{x}"
    if kind == "paperbase":
        return f"{y}_{x}model"
    return "impl1_rescored"


def problem(inst, rung):
    from pcrl2.model import Problem
    return Problem(inst, network=rung.network, demand_benefit=rung.demand_benefit)


def plan_out(su, pos, x, extra=None):
    ev = su.evaluate(pos, x)
    ev["plan"] = [[int(p), [int(v) for v in xi]] for p, xi in zip(pos, x)]
    if extra:
        ev.update(extra)
    return ev


def run(job):
    kind, a, e, x, y = job
    from pcrl.instance import Instance
    from pcrl2.evaluate import Suite
    t0 = time.time()
    su = Suite(a)
    inst = su.inst
    out = dict(area=a, exp=e, kind=kind, name=name_of(job))
    if kind == "train":
        from pcrl2 import dqn
        rung = RUNGS[x]
        prob = problem(inst, rung)
        tag = lambda m: print(f"[{a} exp{e} {x} s{y}] {m}", flush=True)
        model, params, info = dqn.train(prob, START[e], rung, y, log=tag)
        out.update(rung=x, seed=y, flags=rung.as_dict(), train=info)
        for t, p in params.items():
            pol = dqn.model_policy(model, p)
            eps = []
            for k in range(EVAL_EPISODES):
                r = dqn.rollout(prob, START[e], rung, pol, 100 * y + k)
                eps.append(plan_out(su, r["best_pos"], r["best_x"], dict(actions=r["actions"], steps=r["steps"], train_score=r["train_score"], random_sites=r["random_sites"],
                                                                        final_cost=su.paper_model.plan_cost(r["final_pos"], r["final_x"]) if START[e] == "existing" else r["spent"])))
            out[t] = eps
    elif kind == "control":
        from pcrl import dqn as d1
        from pcrl2 import dqn
        rung = RUNGS[x]
        prob = problem(inst, rung)
        eps = []
        for k in range(EVAL_EPISODES):
            pol = d1.fixed_policy(y, 100 + k)
            r = dqn.rollout(prob, START[e], rung, pol, 100 + k)
            eps.append(plan_out(su, r["best_pos"], r["best_x"], dict(actions=r["actions"], train_score=r["train_score"], random_sites=r["random_sites"])))
        out.update(rung=x, algo=y, runs=eps)
    elif kind == "paperbase":
        from pcrl2 import paper_baselines
        from pcrl2.model import Problem
        prob = Problem(inst, network=(x == "imp2"), demand_benefit=(x == "imp2"))
        pos, xx = paper_baselines.run(y, prob, START[e])
        out.update(model=x, algo=y, runs=[plan_out(su, pos, xx)])
    elif kind == "baseline":
        from pcrl2 import baselines
        from pcrl2.model import Problem
        prob = Problem(inst, network=(x == "imp2"), demand_benefit=(x == "imp2"))
        if y == "coverage_ilp":
            res, info = baselines.coverage_ilp(prob, START[e])
            out["solver"] = info
            out["runs"] = [plan_out(su, *res)] if res else []
        else:
            pos, xx = getattr(baselines, y)(prob, START[e])
            out["runs"] = [plan_out(su, pos, xx)]
        out.update(objective=x, algo=y)
    else:                                       # Implementation 1's plans, scored on the same yardstick
        import glob
        res = {}
        for f in sorted(glob.glob(os.path.join(R1, a, f"exp{e}", "*.json"))):
            d = json.load(open(f))
            for key in (["runs"] if "runs" in d else ["released_best", "final", "untrained"]):
                for r in d.get(key) or []:
                    if not r.get("plan"):
                        continue
                    tag = d["algo"] if key in ("runs", "released_best") else ("pcrl_final" if key == "final" else "pcrl_untrained")
                    pos = [p for p, _ in r["plan"]]; xx = [v for _, v in r["plan"]]
                    ev = su.evaluate(pos, xx)
                    ev["impl1_released_score"] = r["released"]["score"]
                    res.setdefault(tag, []).append(dict(ev, seed=d["seed"]))
        out["algos"] = res
    out["seconds"] = time.time() - t0
    f = path(a, e, out["name"])
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f + ".tmp", "w") as h:
        json.dump(out, h)
    os.replace(f + ".tmp", f)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["train", "other", "all"], default="all")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="*", help="job names to run (e.g. pcrl_r1_s1)")
    ap.add_argument("--impl1m", action="store_true", help="Implementation 1-M trainings (results/impl1m)")
    args = ap.parse_args()
    if args.impl1m and not IMPL1M:                              # workers read the flag from the environment
        os.environ["PCRL_IMPL1M"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)
    jobs = (train_jobs() if args.kind in ("train", "all") else []) + (other_jobs() if args.kind in ("other", "all") else [])
    todo = [j for j in jobs if not os.path.exists(path(j[1], j[2], name_of(j)))]
    if args.only:
        todo = [j for j in todo if name_of(j) in args.only]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    if args.list:
        for j in todo[:40]:
            print(" ", j)
        return
    if args.workers == 1:
        for j in todo:
            print("done", run(j), flush=True)
        return
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run, j): j for j in todo}
        for f in as_completed(futs):
            try:
                print("done", f.result(), flush=True)
            except Exception as e:
                print("FAILED", futs[f], repr(e), flush=True)


if __name__ == "__main__":
    main()
