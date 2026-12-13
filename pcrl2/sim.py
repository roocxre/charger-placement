"""PCRL's episode logic with the bookkeeping fixed (A1-A3, A5). Same five actions and the same rules for where each acts as
the released code (create/increase by benefit or demand, relocate), so only the defects change:

  * each station owns its chargers; a new station copies its configuration from the lookup table (A1);
  * the budget is charged exactly what is installed, and a relocation refunds exactly what it removes (A3);
  * capacity, radius, service rate and coverage are updated whenever chargers change; assignment, arrivals and waiting
    times are recomputed every step from the stations as they are (warm-started from the previous step's waiting times);
    nothing is cached across steps or episodes (A2);
  * reward: "new best only" as released, or the score change of every step (dense, A5).
The episode still scores its best plan, as released, and ends on the released conditions.
"""
import random

import numpy as np

from pcrl import params as P
from pcrl2.model import FEE, POWER, existing_plan, norm_score, waiting


class Sim2:
    N_ACTIONS = 5

    def __init__(self, prob, start="existing", rng=None, dense=False, passes=1):
        self.p, self.start, self.rng, self.dense, self.passes = prob, start, rng or random.Random(0), dense, passes
        inst = prob.inst
        self.n = inst.n
        self.ex_pos, self.ex_x = existing_plan(inst)
        self.select_cov_w = np.asarray(inst.weight, float)       # action rules use the released benefit weights
        self.select_dem = np.asarray(inst.weak, float)           # and the instance's own demand
        self.upper = np.asarray(inst.upper, float)
        self.hav = inst.D                                        # "nearest free node" in relocation, as released
        self._alloc(max(64, 2 * len(self.ex_pos)))

    # ---- storage
    def _alloc(self, size):
        n = self.n
        self.size = size
        self.A = np.empty((size, n)); self.B = np.empty((size, n))
        self.POS = np.zeros(size, int); self.X = np.zeros((size, 3), int)
        self.cap = np.zeros(size); self.rad = np.zeros(size); self.mu = np.ones(size)
        self.W = np.zeros(size); self.D = np.zeros(size)

    def _grow(self):
        old = (self.A, self.B, self.POS, self.X, self.cap, self.rad, self.mu, self.W, self.D)
        m = self.m
        self._alloc(self.size * 2)
        for new, o in zip((self.A, self.B, self.POS, self.X, self.cap, self.rad, self.mu, self.W, self.D), old):
            new[:m] = o[:m]

    def _derive(self, s):
        cap = float(self.X[s] @ POWER)
        self.cap[s], self.rad[s], self.mu[s] = cap, P.RADIUS_MAX / (1 + np.exp(-cap / 100)), cap / P.BATTERY

    def _add(self, node, x):
        if self.m == self.size:
            self._grow()
        s, p = self.m, self.p
        self.POS[s], self.X[s] = node, x
        self._derive(s)
        self.A[s] = P.ALPHA * p.time_h[node]
        self.B[s] = (1 - P.ALPHA) / p.dist[node]
        self.W[s] = self.D[s] = 0.0
        self.cov += p.dist[node] <= self.rad[s]
        self.occ[node] = True
        self.slot[node] = s
        self.m += 1

    def _set(self, s, x):
        node = self.POS[s]
        self.cov -= self.p.dist[node] <= self.rad[s]
        self.X[s] = x
        self._derive(s)
        self.cov += self.p.dist[node] <= self.rad[s]

    def _remove(self, s):
        node, m = self.POS[s], self.m
        self.cov -= self.p.dist[node] <= self.rad[s]
        self.occ[node] = False
        self.slot[node] = -1
        for arr in (self.A, self.B, self.POS, self.X, self.cap, self.rad, self.mu, self.W, self.D):
            arr[s:m - 1] = arr[s + 1:m]
        self.m = m - 1
        self.slot[self.POS[s:self.m]] = np.arange(s, self.m)

    # ---- episode
    def reset(self):
        n = self.n
        self.m = 0
        self.cov = np.zeros(n, int)
        self.occ = np.zeros(n, bool)
        self.slot = np.full(n, -1)
        self.budget, self.over, self.steps = float(P.BUDGET), False, 0
        if self.start == "existing":
            for node, x in zip(self.ex_pos, self.ex_x):
                self._add(int(node), x.copy())
            self.fixed = set(int(v) for v in self.ex_pos)
            self._refresh(2)
            score = self._score()
        else:
            self.fixed = set()
            score = 0.0                                        # paper Sec. 4.1: an empty plan scores zero
        self.prev = self.best = score
        self.best_plan = self.snapshot()
        self.actions = [0] * self.N_ACTIONS
        self.fallback_sites = set()         # stations whose site came from the released random fallback, not from a rule
        self._fell_back = False

    def snapshot(self):
        return self.POS[:self.m].copy(), self.X[:self.m].copy()

    def _refresh(self, passes):
        m, p = self.m, self.p
        if m == 0:
            return
        A, B, mu = self.A[:m], self.B[:m], self.mu[:m]
        for _ in range(passes):
            a = np.argmin(A + (self.W[:m] + 1 / mu)[:, None] * B, axis=0)
            dd = p.dist[self.POS[a], np.arange(self.n)]
            D = np.bincount(a, weights=p.weak / dd, minlength=m)
            self.D[:m], self.W[:m] = D, waiting(D, mu)
        self.assign = a

    def parts(self):
        m, p = self.m, self.p
        a = self.assign
        ben = float((p.H[self.cov] * p.bw).sum() / p.bw_sum)
        travel = float((p.weak * p.time_h[self.POS[a], np.arange(self.n)]).sum())
        D, mu, W = self.D[:m], self.mu[:m], self.W[:m]
        return ben, travel, float((D / mu).sum()), float((D * W).sum())

    def _score(self):
        if self.m == 0:
            return 0.0
        with np.errstate(all="ignore"):
            return max(norm_score(self.parts(), self.p.norms)[0], P.SCORE_FLOOR)

    def fee(self, node, x):
        return float(self.p.estate_fee[node] + np.dot(FEE, x))

    # ---- actions (released rules)
    def _first(self, mask, values, largest=False):
        idx = np.flatnonzero(mask)
        v = values[idx]
        return int(idx[np.argmax(v) if largest else np.argmin(v)])

    def _choice(self):
        self._fell_back = True              # released rule: an "increase"/"relocate" with nowhere to act opens a random site
        return int(self.rng.choice(np.flatnonzero(~self.occ).tolist()))

    def _steal(self, s):
        x = self.X[s].copy()
        before = self.fee(self.POS[s], x)
        k = 2 if x[2] > 0 else (1 if x[1] > 0 else 0)
        x[k] -= 1
        if x.sum() == 0:
            self.budget += before
            self._remove(s)
        else:
            self.budget += before - self.fee(self.POS[s], x)
            self._set(s, x)
        return k

    def _pick(self, action):
        m = self.m
        covered = self.p.H[self.cov] * self.select_cov_w
        if action == 0:
            return self._first(~self.occ, covered), None
        if action == 1:
            return self._first(~self.occ, self.select_dem, True), None
        if action in (2, 3):
            open_ = np.zeros(self.n, bool)
            ok = self.X[:m].sum(1) < P.K
            open_[self.POS[:m][ok]] = True
            if not open_.any():
                return self._choice(), 1
            return (self._first(open_, covered) if action == 2 else self._first(open_, self.select_dem, True)), 1
        movable = np.array([int(v) not in self.fixed for v in self.POS[:m]], bool)
        if not movable.any():
            return self._choice(), None
        mask = np.zeros(self.n, bool)
        mask[self.POS[:m][movable]] = True
        k = self._steal(self.slot[self._first(mask, self.upper)])
        m = self.m
        if m == 0:
            return self._first(~self.occ, self.select_dem, True), k
        need = self.D[:m] * self.W[:m] + self.D[:m] / self.mu[:m]
        sos = int(np.argmax(need))
        if self.X[sos].sum() < P.K:
            return int(self.POS[sos]), k
        return self._first(~self.occ, self.hav[self.POS[sos]]), k

    def step(self, action):
        with np.errstate(all="ignore"):
            return self._step(int(action))

    def _step(self, action):
        self.actions[action] += 1
        self._fell_back = False
        node, k = self._pick(action)
        fell_back = self._fell_back
        if not self.occ[node]:
            x = np.array(self.p.default_config(node), int)
            fee = self.fee(node, x)
            if self.budget - fee > 0:
                self.budget -= fee
                self._add(node, x)
                if fell_back:
                    self.fallback_sites.add(int(node))
            else:
                self.over = True
        else:
            s = self.slot[node]
            if self.budget - FEE[k] > 0:
                self.budget -= FEE[k]
                x = self.X[s].copy()
                x[k] += 1
                self._set(s, x)
            else:
                self.over = True
        self._refresh(self.passes)
        score = self._score()
        if self.dense:
            reward = score - self.prev
        else:
            reward = max(0.0, score - self.best)
        if score > self.best:
            self.best = score
            self.best_plan = self.snapshot()
        self.prev = score
        self.steps += 1
        if self.m == self.n or self.steps >= self.n / 2:
            self.over = True
        return reward, self.over

    def spent(self):
        return float(P.BUDGET - self.budget)
