"""Run one job or the whole Implementation 1 matrix. Finished jobs are skipped, so an interrupted run can be restarted.

  python -m experiments.run --list                                  what would run, what is done
  python -m experiments.run --datasets chicago_1 --exps 1 --algos baselines controls
  python -m experiments.run --algos pcrl --seeds 1 2 3 --workers 2
"""
import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results", "impl1")
DATASETS = ["hannover_1", "hannover_2", "dresden_1", "dresden_2", 
            "chicago_dense", "chicago_middle", "chicago_low", "newyork_dense", "newyork_middle", "newyork_low"]
START = {1: "existing", 2: "empty"}
EVAL_EPISODES = 5


def path(ds, exp, algo, seed):
    return os.path.join(RESULTS, ds, f"exp{exp}", f"{algo}_s{seed}.json")


def current(ds, exp, algo, seed):
    """result exists and was made from the current data"""
    from pcrl.instance import data_hash
    f = path(ds, exp, algo, seed)
    if not os.path.exists(f):
        return False
    with open(f) as h:
        return json.load(h).get("data") == data_hash(ds)


def job(ds, exp, algo, seed, timesteps):
    from pcrl import baselines, dqn
    from pcrl.instance import Instance, data_hash
    from pcrl.metrics import existing_norms, report

    t0 = time.time()
    inst, start = Instance.load(ds), START[exp]
    out = dict(dataset=ds, exp=exp, algo=algo, seed=seed, nodes=inst.n, existing=len(inst.existing), data=data_hash(ds))
    if algo in baselines.BASELINES:
        st = baselines.run(algo, inst, start)
        out["runs"] = [] if st is None else [report(inst, st, existing_norms(inst), start="existing" if algo == "existing" else start)]
        out["valid"] = st is not None
    elif algo in dqn.CONTROLS:
        out["runs"] = [dqn.rollout(inst, start, dqn.fixed_policy(algo, 100 * seed + e), 100 * seed + e) for e in range(EVAL_EPISODES)]
    else:
        tag = lambda m: print(f"[{ds} exp{exp} seed{seed}] {m}", flush=True)
        model, params, info = dqn.train(inst, start, seed, timesteps, log=tag)
        out["train"] = dict(info, timesteps=timesteps)
        for name, p in params.items():
            pol = dqn.model_policy(model, p)
            out[name] = [dqn.rollout(inst, start, pol, 100 * seed + e) for e in range(EVAL_EPISODES)]
    out["seconds"] = time.time() - t0
    f = path(ds, exp, algo, seed)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    with open(f + ".tmp", "w") as h:
        json.dump(out, h)
    os.replace(f + ".tmp", f)
    return f, out["seconds"]


def main():
    from pcrl.baselines import BASELINES
    from pcrl.dqn import CONTROLS
    from pcrl.params import TOTAL_TIMESTEPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--exps", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--algos", nargs="+", default=["baselines", "controls", "pcrl"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    algos = list(itertools.chain.from_iterable(BASELINES if x == "baselines" else CONTROLS if x == "controls" else [x] for x in a.algos))
    jobs = []
    for ds, exp, algo in itertools.product(a.datasets, a.exps, algos):
        for seed in ([0] if algo in BASELINES else [1] if algo in CONTROLS and algo != "random" else a.seeds):
            jobs.append((ds, exp, algo, seed, a.timesteps))
    todo = [j for j in jobs if not current(*j[:4])]
    todo.sort(key=lambda j: j[2] == "pcrl")             # cheap jobs first
    print(f"{len(jobs)} jobs, {len(todo)} to run")
    if a.list:
        for j in todo:
            print(*j[:4])
        return
    with ProcessPoolExecutor(a.workers) as pool:
        futs = {pool.submit(job, *j): j for j in todo}
        for f in as_completed(futs):
            try:
                print("done", *f.result(), flush=True)
            except Exception as e:
                print("FAILED", futs[f][:4], type(e).__name__, e, flush=True)


if __name__ == "__main__":
    main()
