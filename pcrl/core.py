"""Fast re-implementation of the released environment's state, step for step.

Everything observable is kept, including what look like defects, because Implementation 1 measures the released method:
  * new stations share the charger list of the lookup table (an upgrade of one changes the others and the table);
  * capacity, radius and service rate are fixed when a station is created;
  * the node-station assignment cost is computed once per (node, station position) and never again, across episodes too;
  * stations a node was assigned to before a reset still count in the first demand estimate of the next episode.
tests/test_equivalence.py checks this against reference/pcrl_upstream.
"""
import itertools
import random
from math import ceil

import numpy as np

from . import params as P
from .instance import seqsum


def prepare_config():
    """Cheapest charger configuration for each reachable capacity (released prepare_config; lists may be shared)."""
    n = len(P.CHARGING_POWER)
    table = {}
    for combo in itertools.combinations(list(range(0, P.K + 1)) * n, n):
        cfg = list(combo)
        if np.sum(cfg) > P.K:
            continue
        cap = np.sum(P.CHARGING_POWER * cfg)
        if cap in table:
            if np.sum(P.INSTALL_FEE * cfg) < np.sum(P.INSTALL_FEE * table[cap]):
                table[cap] = cfg
        else:
            table[cap] = cfg
    keys = sorted(table)
    for i, key in enumerate(keys):
        costs = [np.sum(P.INSTALL_FEE * table[k]) for k in keys[i:]]
        table[key] = table[keys[costs.index(min(costs)) + i]]
    return table


_TABLE = {k: v for k, v in prepare_config().items()}


def fresh_config():
    """prepare_config() result, rebuilt with the same sharing pattern but cheaply."""
    copies = {}
    return {k: copies.setdefault(id(v), list(v)) for k, v in _TABLE.items()}


class Station:
    __slots__ = ("pos", "x", "fee", "cap", "radius", "D", "mu", "W")

    def __init__(self, pos, x):
        self.pos, self.x = pos, x
        self.fee = self.cap = self.radius = self.D = self.mu = self.W = None


def _fee(inst, st):
    x = st.x
    return P.PRICE_PARKINGPLACE * inst.estate[st.pos] + (300 * x[0] + 750 * x[1] + 28000 * x[2])


def _wait(D, mu):
    # mu is a numpy scalar: a station built from an emptied shared list has mu = 0 and ends up with NaN, as released
    tau = 1 / mu
    rho = D * tau * 1
    return P.INF if rho >= 1 else rho * tau / (2 * (1 - rho))


class State:
    """Charging plan plus node assignment; `cache` persists between episodes like the released class-level dicts."""

    def __init__(self, inst):
        self.inst = inst
        self.cache = np.full((inst.n, inst.n), np.nan, order="F")       # cost[node, station position]
        self.cached = np.zeros(inst.n, bool)
        self.assign = np.full(inst.n, -1)
        self.adist = np.full(inst.n, np.nan)
        self.plan = []

    # ---- released s_dictionnary and parts
    def demand_at(self, pos):
        who = self.assign == pos
        if not who.any():
            return 0.0
        return seqsum(1 / self.adist[who] * self.inst.weak[who])

    def fill(self, st):
        st.fee = _fee(self.inst, st)
        st.cap = 7 * st.x[0] + 22 * st.x[1] + 50 * st.x[2]
        st.radius = P.RADIUS_MAX * 1 / (1 + np.exp(-st.cap / 100))
        st.D = self.demand_at(st.pos)
        st.mu = np.float64(st.cap) / P.BATTERY
        st.W = _wait(st.D, st.mu)

    def seek(self):
        """released station_seeking"""
        inst = self.inst
        for st in self.plan:
            if not self.cached[st.pos]:
                d = inst.D[st.pos]
                self.cache[:, st.pos] = inst.weak * (P.ALPHA * d / P.VELOCITY + (1 - P.ALPHA) / d * (st.W + 1 / st.mu))
                self.cached[st.pos] = True
        pos = np.fromiter((st.pos for st in self.plan), int, len(self.plan))
        cost = self.cache[:, pos]
        bad = np.isnan(cost)
        if bad.any():                           # Python's min() keeps a leading NaN and ignores later ones
            cost = np.where(bad, np.inf, cost)
            cost[bad[:, 0], 0] = -np.inf
        best = pos[np.argmin(cost, axis=1)]
        self.assign, self.adist = best, inst.D[best, np.arange(inst.n)]

    def update_queues(self):
        w = np.bincount(self.assign, weights=1 / self.adist * self.inst.weak, minlength=self.inst.n)
        for st in self.plan:
            st.D = float(w[st.pos])
            st.W = _wait(st.D, st.mu)

    def coverage(self):
        c = np.zeros(self.inst.n, int)
        for st in self.plan:
            c += self.inst.D[st.pos] <= st.radius
        return c

    def parts(self, cov=None):
        """(benefit, travel, charging, waiting), unnormalised"""
        inst = self.inst
        cov = self.coverage() if cov is None else cov
        ben = seqsum(inst.H[cov] * inst.weight) / inst.n
        travel = seqsum(self.adist * inst.weak / P.VELOCITY)
        charging = waiting = 0.0
        for st in self.plan:
            charging += st.D / st.mu
            waiting += st.D * st.W
        return ben, travel, charging, waiting


def norm_score(parts, norms):
    b, t, c, w = (p / n for p, n in zip(parts, norms))
    cost = (P.ALPHA * t + (1 - P.ALPHA) * (c + w)) / 3
    return P.LAMBDA * b - (1 - P.LAMBDA) * cost, b, t, c, w


class Simulator:
    """Episode logic. start="existing" is Experiment 1; start="empty" is Experiment 2 (normalised by the existing plan)."""

    N_ACTIONS = 5

    def __init__(self, inst, start="existing", rng=random):
        self.inst, self.start, self.rng = inst, start, rng
        self.state = State(inst)
        self.norms = None
        if start == "empty":
            ref = State(inst)
            self._load_existing(ref)
            self.norms = self._checked(ref.parts())

    def _load_existing(self, s):
        s.plan = [Station(i, x.copy()) for i, x in self.inst.existing]
        for st in s.plan:
            s.fill(st)
        s.seek()
        for st in s.plan:
            s.fill(st)

    def _checked(self, parts):
        if min(parts) <= 0:
            raise ValueError(f"{self.inst.name}: existing plan has a zero metric {parts}; scores cannot be normalised by it")
        return parts

    def reset(self):
        with np.errstate(all="ignore"):
            self._reset()

    def _reset(self):
        s = self.state
        self.budget, self.over, self.steps = P.BUDGET, False, 0
        self.best_plan, self.best_assign = [], None
        self.config = fresh_config()
        if self.start == "existing":
            self._load_existing(s)
            self.cov = s.coverage()
            self.norms = self._checked(s.parts(self.cov))
            self.best_score = norm_score(s.parts(self.cov), self.norms)[0]
            self.fixed = {st.pos for st in s.plan}
        else:
            s.plan = []
            self.cov = np.zeros(self.inst.n, int)
            self.best_score = 0.0               # paper Sec. 4.1: initial score is zero for an empty plan
            self.fixed = set()
        self._occupancy()

    def _occupancy(self):
        self.occ = np.zeros(self.inst.n, bool)
        for st in self.state.plan:
            self.occ[st.pos] = True

    # ---- action helpers: index order is node order, first optimum wins, as list.index(min(...)) does
    def _first(self, mask, values, largest=False):
        idx = np.flatnonzero(mask)
        v = values[idx]
        return int(idx[np.argmax(v) if largest else np.argmin(v)])

    def _choice(self):
        return int(self.rng.choice(np.flatnonzero(~self.occ).tolist()))

    def _steal(self, st):
        self.budget += st.fee
        x = st.x
        if x[2] > 0:
            k = 2
        elif x[1] > 0:
            k = 1
        else:
            k = 0
        x[k] -= 1
        if sum(x) == 0:
            self.state.plan.remove(st)
            self.cov -= self.inst.D[st.pos] <= st.radius
            self.occ[st.pos] = False
        else:
            st.fee = _fee(self.inst, st)
            self.budget -= st.fee
        return k

    def _pick(self, action):
        """released _control_action -> (node, charger type or None)"""
        s, inst = self.state, self.inst
        free = ~self.occ
        covered = inst.H[self.cov] * inst.weight
        if action == 0:
            return self._first(free, covered), None
        if action == 1:
            return self._first(free, inst.weak, True), None
        if action in (2, 3):
            open_ = np.zeros(inst.n, bool)
            for st in s.plan:
                open_[st.pos] = not sum(st.x) >= P.K
            if not open_.any():
                return self._choice(), 1
            return (self._first(open_, covered) if action == 2 else self._first(open_, inst.weak, True)), 1
        movable = {st.pos: st for st in s.plan if st.pos not in self.fixed}
        if not movable:
            return self._choice(), None
        mask = np.zeros(inst.n, bool)
        mask[list(movable)] = True
        k = self._steal(movable[self._first(mask, inst.upper)])
        if not s.plan:
            return self._first(free, inst.weak, True), k
        need = [st.D * st.W + st.D / st.mu for st in s.plan]
        sos = s.plan[need.index(max(need))]
        if sum(sos.x) < P.K:
            return sos.pos, k
        return self._first(free, inst.D[sos.pos]), k

    def default_config(self, node):
        need = ceil(self.inst.need[node]) * P.BATTERY
        key = None
        for key in sorted(self.config):
            if key > need:
                break
        return self.config[key]

    def step(self, action):
        with np.errstate(all="ignore"):
            return self._step(action)

    def _step(self, action):
        s = self.state
        free_before = ~self.occ
        node, k = self._pick(int(action))
        if free_before[node]:
            st = Station(node, self.default_config(node))
            s.fill(st)
            if self.budget - st.fee > 0:
                self.budget -= st.fee
                s.plan.append(st)
                self.cov += self.inst.D[node] <= st.radius
                self.occ[node] = True
            else:
                self.over = True
        else:
            st = next(q for q in s.plan if q.pos == node)
            if self.budget - P.INSTALL_FEE[k] > 0:
                self.budget -= P.INSTALL_FEE[k]
                st.x[k] += 1
            else:
                self.over = True
        reward = self._reward()
        if len(s.plan) == self.inst.n:
            self.over = True
        self.steps += 1
        if self.steps >= self.inst.n / 2:
            self.over = True
        return reward, self.over

    def _reward(self):
        s = self.state
        if not s.plan:                          # Experiment 2 only: nothing placed yet
            return 0
        s.seek()
        s.update_queues()
        score = max(norm_score(s.parts(self.cov), self.norms)[0], P.SCORE_FLOOR)
        gain = score - self.best_score
        if gain > 0:
            self.best_score = score
            self.best_plan = s.plan.copy()
            return gain
        return 0
