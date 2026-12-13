"""Baselines of Sec. 5.2. The authors' baseline code is not public, so these follow the paper's text and the papers it cites.

bounding_optimising       [14] Alg. 2-3: capacity must cover the demand within r_max by an unbounded knapsack. Fails when that needs
                          more than K chargers (the paper reports "no valid solution" on every dataset).
bounding_optimising_plus  node with the highest upper bound (static, [14] Eq. 11, the released `upper bound`), initial chargers from
                          the PCRL lookup table, then chargers added while they raise the social efficiency (score gain / fee).
best_benefit              node with the most possible benefit: nodes within r_max, weighted by home charging. Same initial chargers.
best_benefit_marginal     variant: node with the largest actual benefit gain given the plan so far (the paper's text allows both readings).
highest_demand            node with the highest weakened demand. Same initial chargers.
charger_greedy(_22)       [8] Alg. 1: one charger at a time, maximising alpha*coverage gain + (1-alpha)*local demand gain. [8] has a single
                          charger type and the paper does not say which was used: 50 kW here, 22 kW in the variant.
"""
import itertools

import numpy as np

from . import params as P
from .core import Station, State, _fee, fresh_config, norm_score
from .metrics import existing_norms, existing_state
from math import ceil

CG_ALPHA, CG_UNIT, CG_DEMAND_SCALE = 0.5, 10, 250     # [8] Sec. 4.1 mid-range; demand back in trips (released cap is 250)


class Builder:
    """Plan under construction, with correct accounting and O(|V|) trial evaluation of one more station."""

    def __init__(self, inst, start):
        self.inst, self.start = inst, start
        self.norms = existing_norms(inst)
        self.state = existing_state(inst) if start == "existing" else State(inst)
        self.budget = float(P.BUDGET)
        self.config = fresh_config()
        self.occ = np.zeros(inst.n, bool)
        for st in self.state.plan:
            self.occ[st.pos] = True
        if self.state.plan:
            self.cov = self.state.coverage()
            self.best = self.state.cache[np.arange(inst.n), self.state.assign]
        else:
            self.cov, self.best = np.zeros(inst.n, int), np.full(inst.n, np.inf)
        self.score = self._score() if self.state.plan else 0.0

    def _score(self):
        return norm_score(self.state.parts(self.cov), self.norms)[0]

    def initial(self, node):
        need = ceil(self.inst.need[node]) * P.BATTERY
        for key in sorted(self.config):
            if key > need:
                break
        return list(self.config[key])

    def _column(self, node, x):
        mu = np.float64(7 * x[0] + 22 * x[1] + 50 * x[2]) / P.BATTERY
        d = self.inst.D[node]
        return self.inst.weak * (P.ALPHA * d / P.VELOCITY + (1 - P.ALPHA) / d * (1 / mu))

    def trial(self, node, x):
        """Score of the plan with a station (node, x) added."""
        s, inst = self.state, self.inst
        col = self._column(node, x)
        take = col < self.best
        assign = np.where(take, node, s.assign)
        adist = np.where(take, inst.D[node], s.adist)
        st = Station(node, x)
        st.cap = 7 * x[0] + 22 * x[1] + 50 * x[2]
        st.radius = P.RADIUS_MAX / (1 + np.exp(-st.cap / 100))
        st.mu = np.float64(st.cap) / P.BATTERY
        w = np.bincount(assign, weights=inst.weak / adist, minlength=inst.n)
        plan = s.plan + [st]
        D = w[[q.pos for q in plan]]
        mu = np.array([q.mu for q in plan])
        rho = D / mu
        W = np.where(rho >= 1, P.INF, rho / mu / (2 * np.where(rho >= 1, 1, 1 - rho)))
        cov = self.cov + (inst.D[node] <= st.radius)
        parts = (float((inst.H[cov] * inst.weight).mean()), float((adist * inst.weak).sum() / P.VELOCITY), float((D / mu).sum()), float((D * W).sum()))
        return norm_score(parts, self.norms)[0]

    def fee(self, node, x):
        return _fee(self.inst, Station(node, x))

    def add(self, node, x):
        s = self.state
        st = Station(node, list(x))
        s.fill(st)
        st.D, st.W = 0.0, 0.0
        s.plan.append(st)
        self.budget -= st.fee
        self.occ[node] = True
        s.seek()
        s.update_queues()
        self.cov = self.cov + (self.inst.D[node] <= st.radius)
        self.best = s.cache[np.arange(self.inst.n), s.assign]
        self.score = self._score()

    def affordable(self, node, x):
        return self.budget - self.fee(node, x) > 0


def _greedy(b, pick, grow=False, initial=None):
    while not b.occ.all():
        node = pick(b)
        x = initial(b, node) if initial else b.initial(node)
        if x is None:
            return None
        if not b.affordable(node, x):
            break
        if grow:
            eff = (b.trial(node, x) - b.score) / b.fee(node, x)
            while sum(x) < P.K:
                best = None
                for k in range(3):
                    y = list(x)
                    y[k] += 1
                    e = (b.trial(node, y) - b.score) / b.fee(node, y)
                    if best is None or e > best[0]:
                        best = (e, y)
                if best[0] - eff > 0 and b.affordable(node, best[1]):
                    eff, x = best
                else:
                    break
        b.add(node, x)
    return b


def _argmax_free(values):
    def pick(b):
        v = np.where(b.occ, -np.inf, values(b))
        return int(np.argmax(v))
    return pick


def _knapsack(b, node):
    need = b.inst.weak[b.inst.D[node] <= P.RADIUS_MAX].sum() * P.BATTERY
    unit = int(np.ceil(need))
    cost = np.full(unit + 1, np.inf); cost[0] = 0
    last = np.zeros(unit + 1, int)
    for c in range(1, unit + 1):
        for k, (p, f) in enumerate(zip(P.CHARGING_POWER, P.INSTALL_FEE)):
            v = cost[max(0, c - p)] + f
            if v < cost[c]:
                cost[c], last[c] = v, k
    x, c = [0, 0, 0], unit
    while c > 0:
        x[last[c]] += 1
        c = max(0, c - P.CHARGING_POWER[last[c]])
    if sum(x) == 0:
        x[0] = 1
    return x if sum(x) <= P.K else None


def _charger_greedy(inst, start, kind):
    b = Builder(inst, start)
    n = inst.n
    cover = inst.D <= P.RADIUS_MAX
    covered = np.zeros(n, bool)
    count = np.zeros(n, int)
    extra = {}
    for st in b.state.plan:
        covered |= cover[st.pos]
        count[st.pos] = int(sum(st.x))
    d = np.round(inst.demand * CG_DEMAND_SCALE)
    budget, fee = b.budget, float(P.INSTALL_FEE[kind])
    estate = P.PRICE_PARKINGPLACE * inst.estate
    while True:
        rc = np.where(count == 0, (cover & ~covered[None, :]).sum(1), 0)
        rd = np.minimum(d, CG_UNIT * (count + 1)) - np.minimum(d, CG_UNIT * count)
        gain = CG_ALPHA * rc + (1 - CG_ALPHA) * rd
        cost = fee + np.where(count == 0, estate, 0)
        gain = np.where((count >= P.K) | (budget - cost <= 0), -1, gain)
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        budget -= cost[j]
        if count[j] == 0:
            covered |= cover[j]
        count[j] += 1
        extra[j] = extra.get(j, 0) + 1
    from .metrics import rebuild
    plan = [Station(st.pos, list(map(int, st.x))) for st in b.state.plan]
    at = {st.pos: st for st in plan}
    for j, m in extra.items():
        if j not in at:
            at[j] = Station(j, [0, 0, 0])
            plan.append(at[j])
        at[j].x[kind] += m
    return rebuild(inst, plan)


def run(name, inst, start):
    """Final State, or None when the baseline finds no valid solution."""
    if name == "existing":
        return existing_state(inst)
    if name == "charger_greedy":
        return _charger_greedy(inst, start, 2)
    if name == "charger_greedy_22":
        return _charger_greedy(inst, start, 1)
    b = Builder(inst, start)
    if name == "bounding_optimising":
        b = _greedy(b, _argmax_free(lambda b: inst.upper), grow=True, initial=_knapsack)
    elif name == "bounding_optimising_plus":
        b = _greedy(b, _argmax_free(lambda b: inst.upper), grow=True)
    elif name == "best_benefit":
        b = _greedy(b, _argmax_free(lambda b: inst.i1_max * inst.weight))
    elif name == "best_benefit_marginal":
        near = inst.D <= P.RADIUS_MAX / (1 + np.exp(-88 / 100))
        b = _greedy(b, _argmax_free(lambda b: near @ (inst.weight / (b.cov + 1))))
    elif name == "highest_demand":
        b = _greedy(b, _argmax_free(lambda b: inst.weak))
    else:
        raise KeyError(name)
    return b.state if b else None


BASELINES = ["existing", "bounding_optimising", "bounding_optimising_plus", "best_benefit", "best_benefit_marginal", "highest_demand",
             "charger_greedy", "charger_greedy_22"]
