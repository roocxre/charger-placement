"""Step-for-step comparison of pcrl.core with the released environment on random cities and action sequences."""
import copy, pickle, random
import numpy as np
import pytest
from pcrl.instance import Instance
from pcrl.env import StationPlacement
from pcrl import params as P


def city(n_side, n_exist, seed, price=1.0, dense=1.0):
    r = np.random.default_rng(seed); N = n_side * n_side
    gi, gj = np.divmod(np.arange(N), n_side)
    y = 41.88 + gi * .0030 * dense + r.normal(0, 5e-4, N); x = -87.65 + gj * .0040 * dense + r.normal(0, 5e-4, N)
    dem = np.clip(.75 * np.exp(-((gi - n_side * .3) ** 2 + (gj - n_side * .6) ** 2) / (n_side * .25) ** 2) + .05 + .1 * r.random(N), 0, 1)
    est = (8 + 6 * dem) * price; home = np.clip(.6 - .5 * dem, 0, 1)
    ex = [(int(i), [0, int(r.integers(1, 5)), 0]) for i in r.choice(N, n_exist, replace=False)]
    return Instance(list(range(100, 100 + N)), x, y, dem, est, home, ex)


def reference_env(upstream, inst, tmp_path):
    ef, ev = upstream
    nodes = [(inst.ids[i], {"x": float(inst.x[i]), "y": float(inst.y[i]), "demand": float(inst.demand[i]), "estate price": float(inst.estate[i]),
              "private CS": float(inst.home[i]), "upper bound": float(inst.upper[i])}) for i in range(inst.n)]
    f = tmp_path / "plan.pkl"
    f.write_bytes(pickle.dumps([[copy.deepcopy(nodes[i]), c.copy(), {}] for i, c in inst.existing]))
    ef.prepare_graph = lambda a, b: (None, copy.deepcopy(nodes))
    ev.StationPlacement.node_dict, ev.StationPlacement.cost_dict = {}, {}
    return ev.StationPlacement("", "", str(f))


CASES = [(8, 4, 0, 1.0, 1.0, None), (10, 5, 1, 12.0, 1.0, None), (10, 5, 2, 25.0, .25, None), (9, 3, 3, 12.0, .5, (.1, .1, .1, .1, .6)),
         (9, 3, 4, 8.0, 1.0, (.2, .2, .3, .3, 0)), (12, 8, 5, 15.0, .7, (.3, .05, .2, .05, .4))]


@pytest.mark.parametrize("n,ex,seed,price,dense,weights", CASES)
def test_matches_released_env(upstream, tmp_path, n, ex, seed, price, dense, weights):
    inst = city(n, ex, seed, price, dense)
    ref = reference_env(upstream, inst, tmp_path)
    mine = StationPlacement(inst, rng=random.Random(99))
    pick = random.Random(seed); compared = 0
    for episode in range(4):                                # several episodes: caches and assignments persist
        ref_state = random.Random(99).getstate() if episode == 0 else ref_state
        random.setstate(ref_state)
        o_ref = ref.reset(); ref_state = random.getstate()
        o, _ = mine.reset()
        assert np.array_equal(o_ref, o)
        done = False
        while not done:
            a = pick.choices(range(5), weights)[0] if weights else pick.randrange(5)
            random.setstate(ref_state)
            err = None
            try:
                o_ref, r_ref, done_ref, _ = ref.step(a)
            except Exception as e:                          # the released code can raise; mine must then raise too
                err = e
            ref_state = random.getstate()
            if err is not None:
                with pytest.raises(Exception):
                    mine.step(a)
                return
            o, r, done, _, _ = mine.step(a)
            s = mine.sim
            assert [inst.ids[q.pos] for q in s.state.plan] == [q[0][0] for q in ref.plan_instance.plan]
            assert [list(map(int, q.x)) for q in s.state.plan] == [list(map(int, q[1])) for q in ref.plan_instance.plan]
            assert done == done_ref and s.budget == ref.budget
            assert r == r_ref, (a, r, r_ref)
            assert s.best_score == ref.best_score
            assert [inst.ids[i] for i in s.state.assign] == [q[1]["charging station"] for q in ref.node_list]
            assert np.array_equal(o_ref, o)
            compared += 1
    assert compared > 20
