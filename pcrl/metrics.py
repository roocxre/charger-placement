"""Evaluation metrics of Sec. 5.4, under two accountings.

released : what test_solution.py prints for a plan: the stored (possibly stale) station values and the final assignment.
corrected: capacity, radius, service rate and assignment recomputed from the chargers actually installed
           (the procedure test_solution.py itself applies to the existing plan).
Percentages are relative to the instance's existing plan, as in the paper; absolute values are given as well.
"""
from math import ceil

import numpy as np

from . import params as P
from .core import State, Station, _fee, norm_score


def existing_state(inst):
    s = State(inst)
    s.plan = [Station(i, x.copy()) for i, x in inst.existing]
    for st in s.plan:
        s.fill(st)
    s.seek()
    for st in s.plan:
        s.fill(st)
    return s


def existing_norms(inst):
    return existing_state(inst).parts()


def rebuild(inst, plan):
    """Fresh state for the same positions and chargers; stations left without capacity are dropped."""
    with np.errstate(all="ignore"):
        s = State(inst)
        s.plan = [Station(st.pos, [int(v) for v in st.x]) for st in plan if sum(st.x) > 0 and min(st.x) >= 0]
        if s.plan:
            for st in s.plan:
                s.fill(st)
            s.seek()
            for st in s.plan:
                s.fill(st)
    return s


def describe(state, norms):
    inst = state.inst
    if not state.plan:
        return dict(score=float("nan"), stations=0)
    with np.errstate(all="ignore"):
        cov = state.coverage()
        raw = state.parts(cov)
        score, b, t, c, w = norm_score(raw, norms)
        waits = [st.W * 60 for st in state.plan if ceil(st.D if np.isfinite(st.D) else 0) > 0]
        out = dict(score=100 * score / P.EXISTING_SCORE, benefit=100 * b, wait=100 * w, travel=100 * t, charging=100 * c,
                   travel_max=float(np.max(state.adist[inst.weak > 0]) / P.VELOCITY * 60), wait_max=float(max(waits)) if waits else 0.0,
                   raw_benefit=raw[0], raw_travel=raw[1], raw_charging=raw[2], raw_wait=raw[3],
                   uncovered=100 * float((cov == 0).mean()), stations=len(state.plan),
                   chargers=int(sum(int(sum(st.x)) for st in state.plan)), saturated=int(sum(st.W == P.INF for st in state.plan)),
                   over_k=int(sum(sum(st.x) > P.K for st in state.plan)))
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


def spent(inst, plan):
    """Cost of the plan beyond the existing one, from the chargers installed."""
    total = sum(_fee(inst, st) for st in plan)
    kept = {st.pos for st in plan}
    return float(total - sum(_fee(inst, Station(i, x)) for i, x in inst.existing if i in kept))


def report(inst, state, norms, plan=None, start="existing"):
    """state carries the final assignment; plan is the list of stations to score (default: the state's own)."""
    plan = state.plan if plan is None else plan
    view = State(inst) if plan is not state.plan else state
    if view is not state:
        view.plan, view.assign, view.adist = plan, state.assign, state.adist
    base = set() if start == "empty" else {i for i, _ in inst.existing}
    fix = rebuild(inst, plan)
    cost = sum(_fee(inst, st) for st in fix.plan) - sum(_fee(inst, Station(i, x)) for i, x in inst.existing if i in base)
    return dict(released=describe(view, norms), corrected=describe(fix, norms), cost=float(cost),
                within_budget=bool(cost <= P.BUDGET),
                plan=[[int(st.pos), [int(v) for v in st.x]] for st in plan])
