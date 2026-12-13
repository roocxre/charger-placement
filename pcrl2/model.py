"""The utility model of the paper (as the released code normalises it), computed from the chargers actually installed.

Problem(inst, network, demand_benefit, demand_from) fixes what a score means:
  network=False   straight-line (haversine) distances, travel time = distance / 23 km/h   (the paper)
  network=True    distances along the drive network, travel time from road speeds          (B1-B2)
  demand_benefit  benefit = sum over nodes of demand-weighted harmonic coverage             (B3)
                  instead of every node weighted only by (1 - 0.1 home)
  demand_from     instance whose demand is used (the LODES variant for the independent check)

Assignment: each node goes to the station with the lowest cost alpha*travel + (1-alpha)*(W + 1/mu)/distance (the released
rule), iterated: assign with the current waiting times, recompute arrivals and waiting times, assign again.
Scores are normalised by the existing plan under the same Problem, so the existing plan is 100 %.
"""
import numpy as np

from pcrl import params as P
from pcrl.core import prepare_config

POWER = np.array([7, 22, 50], float)
FEE = np.array([300, 750, 28000], float)
PASSES = 2


def config_table():
    """lookup table capacity -> cheapest configuration, as independent copies (A1: no shared lists)"""
    return {k: tuple(int(c) for c in v) for k, v in prepare_config().items()}


TABLE = config_table()
KEYS = np.array(sorted(TABLE))


class Problem:
    def __init__(self, inst, network=False, demand_benefit=False, demand_from=None):
        self.inst, self.network, self.demand_benefit = inst, network, demand_benefit
        self.n = inst.n
        src = demand_from or inst
        self.weak = np.asarray(src.weak, float)
        self.weight = np.asarray(inst.weight, float)
        if network:
            from pcrl2.network import load
            self.dist, self.time_h, self.net_info = load(inst.name)          # float32, shared within a process
        else:
            self.dist = inst.D                                                # the instance's own matrix, not copied
            self.time_h = (inst.D / P.VELOCITY).astype(np.float32)
            self.net_info = None
        self.bw = self.weak if demand_benefit else self.weight          # benefit weight per node
        self.bw_sum = float(self.bw.sum())
        self.H = inst.H
        self.estate_fee = P.PRICE_PARKINGPLACE * np.asarray(inst.estate, float)
        self.norms = None
        self.norms = self.parts(*existing_plan(inst))[0]
        if min(self.norms) <= 0:
            raise ValueError(f"{inst.name}: existing plan has a zero metric {self.norms}")

    # ---- one plan, from scratch
    def stations(self, x):
        cap = np.asarray(x, float) @ POWER
        radius = P.RADIUS_MAX / (1 + np.exp(-cap / 100))
        mu = cap / P.BATTERY
        return cap, radius, mu

    def parts(self, pos, x):
        """(benefit, travel, charging, waiting) unnormalised, plus details"""
        pos = np.asarray(pos, int)
        if len(pos) == 0:
            return None, None
        cap, radius, mu = self.stations(x)
        cov = (self.dist[pos] <= radius[:, None]).sum(0)
        W = np.zeros(len(pos))
        A = P.ALPHA * self.time_h[pos]
        B = (1 - P.ALPHA) / self.dist[pos]
        for _ in range(PASSES):
            a = np.argmin(A + (W + 1 / mu)[:, None] * B, axis=0)
            dd = self.dist[pos[a], np.arange(self.n)]
            D = np.bincount(a, weights=self.weak / dd, minlength=len(pos))
            W = waiting(D, mu)
        tt = self.time_h[pos[a], np.arange(self.n)]
        ben = float((self.H[cov] * self.bw).sum() / self.bw_sum)
        travel = float((self.weak * tt).sum())
        charging = float((D / mu).sum())
        wait = float((D * W).sum())
        return (ben, travel, charging, wait), dict(cov=cov, assign=a, tt=tt, D=D, W=W, mu=mu, cap=cap)

    def score(self, parts):
        return norm_score(parts, self.norms)

    def fee(self, pos, x):
        return float(self.estate_fee[pos] + np.dot(FEE, x))

    def plan_cost(self, pos, x):
        """money spent beyond the existing chargers that are still in the plan"""
        ex = {int(i): c for i, c in self.inst.existing}
        total = sum(self.fee(p, xi) for p, xi in zip(pos, x))
        kept = sum(self.fee(p, ex[int(p)]) for p in pos if int(p) in ex)
        return total - kept

    def default_config(self, node):
        need = np.ceil(self.inst.need[node]) * P.BATTERY
        k = KEYS[np.searchsorted(KEYS, need, side="right")] if need < KEYS[-1] else KEYS[-1]
        return list(TABLE[int(k)])


def waiting(D, mu):
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = D / mu
        return np.where(rho >= 1, P.INF, rho / mu / (2 * np.where(rho >= 1, 1, 1 - rho)))


def norm_score(parts, norms):
    b, t, c, w = (p / n for p, n in zip(parts, norms))
    cost = (P.ALPHA * t + (1 - P.ALPHA) * (c + w)) / 3
    return P.LAMBDA * b - (1 - P.LAMBDA) * cost, b, t, c, w


def existing_plan(inst):
    pos = np.array([i for i, _ in inst.existing], int)
    x = np.array([list(c) for _, c in inst.existing], int).reshape(-1, 3)
    return pos, x


def pct(score):
    return 100.0 * score / P.EXISTING_SCORE
