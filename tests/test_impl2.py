"""Implementation 2 invariants on real US areas (fast; no training)."""
import json
import os
import random

import numpy as np
import pytest

from pcrl import params as P
from pcrl.instance import Instance
from pcrl2.config import RUNGS
from pcrl2.evaluate import Suite
from pcrl2.model import Problem, existing_plan, pct
from pcrl2.sim import Sim2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AREAS = ["chicago_low", "newyork_middle"]


@pytest.fixture(scope="module", params=AREAS)
def inst(request):
    return Instance.load(request.param)


@pytest.mark.parametrize("network", [False, True])
def test_existing_plan_is_100(inst, network):
    prob = Problem(inst, network=network, demand_benefit=network)
    s = Sim2(prob, "existing", random.Random(0)); s.reset()
    assert pct(s.best) == pytest.approx(100.0, abs=1e-9)


@pytest.mark.parametrize("start", ["existing", "empty"])
@pytest.mark.parametrize("network", [False, True])
def test_budget_equals_installed_cost_and_rewards_add_up(inst, start, network):
    prob = Problem(inst, network=network, demand_benefit=network)
    for seed in range(3):
        s = Sim2(prob, start, random.Random(seed), dense=True); s.reset()
        r, total, done, s0 = random.Random(seed), 0.0, False, s.prev
        while not done:
            rew, done = s.step(r.randrange(5))
            total += rew
            pos, x = s.POS[:s.m], s.X[:s.m]
            cost = prob.plan_cost(pos, x) if start == "existing" else sum(prob.fee(p, xi) for p, xi in zip(pos, x))
            assert s.spent() == pytest.approx(cost, abs=1e-6)          # A1/A3: no free chargers, exact refunds
            assert s.spent() <= P.BUDGET
            assert (x >= 0).all()
        assert total == pytest.approx(s.prev - s0, abs=1e-9)          # A5: dense rewards telescope to the score change


def test_stations_own_their_chargers(inst):
    prob = Problem(inst)
    s = Sim2(prob, "empty", random.Random(0)); s.reset()
    for _ in range(30):
        s.step(0)
    before = s.X[:s.m].copy()
    s.step(2)                                                          # one increase changes exactly one station by one charger
    after = s.X[:s.m]
    assert (after != before).sum() == 1 and after.sum() == before.sum() + 1


def test_sim_score_matches_from_scratch_model(inst):
    prob = Problem(inst, network=True, demand_benefit=True)
    s = Sim2(prob, "existing", random.Random(1), passes=2); s.reset()
    r = random.Random(1)
    for _ in range(60):
        s.step(r.choice([0, 1, 2, 3]))
    # the simulator warm-starts waiting times; from scratch with the same passes they agree closely
    fresh = prob.score(prob.parts(s.POS[:s.m], s.X[:s.m])[0])[0]
    assert pct(fresh) == pytest.approx(pct(s.prev), rel=0.02)


def test_impl1_plans_rescore_identically(inst):
    su = Suite(inst.name)
    for algo in ("pcrl_s1", "bounding_optimising_plus_s0"):
        f = os.path.join(ROOT, "results", "impl1", inst.name, "exp1", algo + ".json")
        if not os.path.exists(f):
            pytest.skip("Implementation 1 results not present")
        d = json.load(open(f))
        r = (d.get("released_best") or d["runs"])[0]
        ev = su.evaluate([p for p, _ in r["plan"]], [x for _, x in r["plan"]])
        assert ev["paper"]["score"] == pytest.approx(r["corrected"]["score"], rel=1e-9)


def test_rungs_are_cumulative():
    keys = list(RUNGS)
    for a, b in zip(keys, keys[1:]):
        da, db = RUNGS[a].as_dict(), RUNGS[b].as_dict()
        assert sum(da[k] != db[k] for k in da) == 1 and all(db[k] for k in da if da[k])


def test_score_greedy_from_scratch_builds_a_plan():
    # regression: from an empty plan the first station scores below zero; the greedy must not stop there
    from pcrl2 import baselines
    prob = Problem(Instance.load("newyork_middle"), network=True, demand_benefit=True)
    pos, x = baselines.score_greedy(prob, "empty")
    assert len(pos) > 50
    assert pct(baselines._score(prob, list(pos), list(x))) > 100
    assert sum(prob.fee(p, xi) for p, xi in zip(pos, x)) <= P.BUDGET


@pytest.mark.parametrize("name", ["best_benefit", "highest_demand", "charger_greedy"])
def test_paper_baselines_port_reproduces_impl1(name):
    # the Implementation 2 port of the paper's baselines, run in the paper's model with Implementation 1's reading,
    # builds exactly Implementation 1's plans (B&O+ differs by at most a station: its growth test uses exact waiting times)
    from pcrl2 import paper_baselines as PB
    a = "chicago_low"
    f = os.path.join(ROOT, "results", "impl1", a, "exp1", name + "_s0.json")
    if not os.path.exists(f):
        pytest.skip("Implementation 1 results not present")
    pos, x = PB.run(name, Problem(Instance.load(a)), "existing", reading="impl1")
    r = json.load(open(f))
    old = sorted((int(p), tuple(xi)) for p, xi in (r.get("released_best") or r["runs"])[0]["plan"] if sum(xi) > 0)
    assert sorted((int(p), tuple(int(v) for v in xi)) for p, xi in zip(pos, x) if xi.sum() > 0) == old


def test_random_fallback_sites_are_counted():
    """an "increase" from scratch has no station to add to, so every site comes from the released random fallback;
    a "create" rule never uses it"""
    from pcrl2 import dqn
    prob = Problem(Instance.load("chicago_low"))
    inc = dqn.rollout(prob, "empty", RUNGS["r6"], lambda obs: 2, 0)
    assert inc["random_sites"] == len(inc["best_pos"]) > 0
    cre = dqn.rollout(prob, "empty", RUNGS["r6"], lambda obs: 0, 0)
    assert cre["random_sites"] == 0 and len(cre["best_pos"]) > 0
