"""Full-size equality and speed check (not collected by pytest; needs the scratch Hannover files as argv[1])."""
import sys, pickle, time, random, copy, importlib
sys.path[:0] = ["tests", "."]
import numpy as np
import conftest
from pcrl.instance import Instance
from pcrl.env import StationPlacement
from test_equivalence import reference_env
import pathlib, tempfile
G = sys.argv[1]
N = pickle.load(open(G + "/hann_nodes.pkl", "rb")); ex = pickle.load(open(G + "/plans.pkl", "rb"))["Existing"]
x = [d["x"] for _, d in N]; y = [d["y"] for _, d in N]
r2 = ((np.array(x) - 9.7386) * 68) ** 2 + ((np.array(y) - 52.3744) * 111.3) ** 2
t = time.time(); inst = Instance([n for n, _ in N], x, y, np.clip(.6 * np.exp(-r2 / 4) + .05, 0, 1), np.full(len(N), 9.), np.full(len(N), .3), [(i, [0, 2, 0]) for i in dict.fromkeys(ex)])
print("instance", inst.n, "%.1fs" % (time.time() - t))
up = conftest.upstream.__wrapped__() if hasattr(conftest.upstream, "__wrapped__") else conftest.upstream._get_wrapped_function()()
ref = reference_env(up, inst, pathlib.Path(tempfile.mkdtemp())); mine = StationPlacement(inst, rng=random.Random(5))
random.setstate(random.Random(5).getstate()); ref.reset(); st = random.getstate(); mine.reset()
pick = random.Random(0); tr = tm = 0
for i in range(120):
    a = pick.randrange(5); random.setstate(st); q = time.time(); o1, r1, d1, _ = ref.step(a); tr += time.time() - q; st = random.getstate()
    q = time.time(); o2, rr, d2, _, _ = mine.step(a); tm += time.time() - q
    assert r1 == rr and d1 == d2 and np.array_equal(o1, o2) and ref.budget == mine.sim.budget, i
print("120 steps identical; released %.0f ms/step, fast %.2f ms/step, %.0fx" % (tr / 120 * 1e3, tm / 120 * 1e3, tr / tm))
from pcrl import dqn, params as P
P.DQN["learning_starts"] = 500; P.DQN["buffer_size"] = 2000
t = time.time(); _, _, info = dqn.train(inst, "existing", 1, 4500, threads=1); print("DQN 4500 steps (4000 with updates): %.1f s -> about %.0f min per 200k" % (info["seconds"], info["seconds"] / 4500 * 200000 / 60))
