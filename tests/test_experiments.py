import copy, random
import numpy as np
import pytest
from pcrl import baselines, dqn, params as P
from pcrl.core import Simulator, fresh_config, prepare_config, _TABLE, Station
from pcrl.metrics import existing_norms, existing_state, rebuild, report, describe
from test_equivalence import city


@pytest.fixture(scope="module")
def inst():
    return city(14, 6, 11, 8.0)


def test_existing_plan_scores_100(inst):
    r = report(inst, existing_state(inst), existing_norms(inst))
    for acc in ("released", "corrected"):
        for m in ("score", "benefit", "wait", "travel", "charging"):
            assert r[acc][m] == pytest.approx(100)


def test_paper_score_formula():
    # published components reproduce published scores (Hannover I PCRL, Dresden II PCRL, Hannover II B&O+)
    for score, b, w, t, c in ((376, 202, 18, 57, 80), (914, 442, 3, 28, 56), (353, 204, 61, 87, 78)):
        s = .5 * b / 100 - .5 * (.4 * t + .6 * (c + w)) / 300
        assert abs(100 * s / P.EXISTING_SCORE - score) < 2


def test_fresh_config_keeps_sharing_pattern():
    a, b = prepare_config(), fresh_config()
    assert a == b
    ks = sorted(a)
    assert [[a[i] is a[j] for j in ks[:40]] for i in ks[:40]] == [[b[i] is b[j] for j in ks[:40]] for i in ks[:40]]


@pytest.mark.parametrize("start", ["existing", "empty"])
@pytest.mark.parametrize("name", baselines.BASELINES)
def test_baselines_respect_constraints(inst, name, start):
    s = baselines.run(name, inst, start)
    if name == "bounding_optimising":
        assert s is None            # needs more than K chargers, as in the paper
        return
    r = report(inst, s, existing_norms(inst), start="existing" if name == "existing" else start)
    assert r["within_budget"] and r["corrected"]["over_k"] == 0
    if name != "existing":
        assert r["cost"] > 0.9 * P.BUDGET
    # accounting agrees when nothing is stale
    assert r["released"]["benefit"] == pytest.approx(r["corrected"]["benefit"])


def test_trial_matches_add(inst):
    b = baselines.Builder(inst, "existing")
    node = int(np.flatnonzero(~b.occ)[5]); x = [0, 4, 0]
    t = b.trial(node, x); b.add(node, x)
    assert t == pytest.approx(b.score, rel=1e-9)


@pytest.mark.parametrize("policy", dqn.CONTROLS)
def test_experiment_2_from_empty(inst, policy):
    r = dqn.rollout(inst, "empty", dqn.fixed_policy(policy), 3)
    assert r["steps"] > 0
    if policy != "rule4":
        assert r["released"]["stations"] > 5
    norms = existing_norms(inst)
    sim = Simulator(inst, "empty"); sim.reset()
    assert sim.norms == norms and sim.state.plan == [] and sim.best_score == 0 and sim.budget == P.BUDGET


def test_experiment_2_budget_counts_all_stations(inst):
    sim = Simulator(inst, "empty", random.Random(0)); sim.reset()
    over = False
    while not over:
        _, over = sim.step(0)
    assert sum(s.fee for s in sim.state.plan) == pytest.approx(P.BUDGET - sim.budget)


def test_training_smoke(inst):
    old = dict(P.DQN)
    P.DQN.update(learning_starts=200, buffer_size=500)
    try:
        model, params, info = dqn.train(inst, "existing", 1, 1500)
    finally:
        P.DQN.update(old)
    assert set(params) == {"untrained", "released_best", "final"} and info["episodes"] > 3
    r = dqn.rollout(inst, "existing", dqn.model_policy(model, params["final"]), 0)
    assert np.isfinite(r["released"]["score"])
