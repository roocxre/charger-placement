"""The paper's four baselines (Sec. 5.2), rerun inside a scoring model (Implementation 2).

Same selection rules as Implementation 1 (pcrl/baselines.py, which stays untouched); every quantity that depends on the
scoring model comes from a Problem instead (pcrl2/model.py):

  distance          prob.dist             coverage, "nodes within r_max"   (road network in Implementation 2)
  benefit weights   prob.bw               what a covered node is worth      (demand in Implementation 2)
  score             prob.parts / score    B&O+'s "raise social efficiency" test

  bounding_optimising_plus  node with the highest upper bound lambda * possible benefit / rent ([14] Eq. 11), initial chargers from
                            the PCRL lookup table, then chargers added one at a time while score gain per euro rises
  best_benefit              node with the most possible benefit, same initial chargers
  highest_demand            node with the highest weakened demand, same initial chargers (no model quantity: same plans as Impl. 1)
  charger_greedy            [8] Alg. 1, 50 kW chargers one at a time, alpha * nodes newly covered + (1 - alpha) * local demand gain

"Possible benefit" of a node is what a station there would add on its own under the model: the benefit weights of the nodes
within r_max. reading="impl1" instead uses Implementation 1's verified static reading (number of nodes within r_max times the
node's own weight); with the paper's model it reproduces Implementation 1's plans (tests/test_impl2.py).
"""
import numpy as np

from pcrl import params as P
from pcrl2.baselines import _score, _start

CG_ALPHA, CG_UNIT, CG_DEMAND_SCALE = 0.5, 10, 250     # as pcrl/baselines.py
NAMES = ["bounding_optimising_plus", "best_benefit", "highest_demand", "charger_greedy"]


def _cover(prob):
    return np.asarray(prob.dist) <= P.RADIUS_MAX          # [s, v]: a station at s reaches v


def possible_benefit(prob, reading="model"):
    cover = _cover(prob)
    if reading == "impl1":
        return cover.sum(1) * prob.weight
    return cover.astype(np.float32) @ prob.bw.astype(np.float32)


class _Plan:
    def __init__(self, prob, start):
        self.p = prob
        self.pos, self.x, occ = _start(prob, start)
        self.occ = np.zeros(prob.n, bool)
        self.occ[list(occ)] = True
        self.budget = float(P.BUDGET)
        self.score = _score(prob, self.pos, self.x)

    def trial(self, node, x):
        return _score(self.p, self.pos + [node], self.x + [np.asarray(x, int)])

    def fee(self, node, x):
        return self.p.fee(node, np.asarray(x, int))

    def affordable(self, node, x):
        return self.budget - self.fee(node, x) > 0

    def add(self, node, x):
        self.budget -= self.fee(node, x)
        self.pos.append(int(node)); self.x.append(np.asarray(x, int)); self.occ[node] = True
        self.score = _score(self.p, self.pos, self.x)


def _greedy(prob, start, values, grow=False):
    """pcrl/baselines.py _greedy: take free nodes in order of a static value until one is unaffordable"""
    b = _Plan(prob, start)
    order = np.argsort(-values, kind="stable")             # == repeated argmax over free nodes (first index on ties)
    for node in order:
        node = int(node)
        if b.occ[node]:
            continue
        x = list(prob.default_config(node))
        if not b.affordable(node, x):
            break
        if grow:
            eff = (b.trial(node, x) - b.score) / b.fee(node, x)
            while sum(x) < P.K:
                best = None
                for k in range(3):
                    y = list(x); y[k] += 1
                    e = (b.trial(node, y) - b.score) / b.fee(node, y)
                    if best is None or e > best[0]:
                        best = (e, y)
                if best[0] - eff > 0 and b.affordable(node, best[1]):
                    eff, x = best
                else:
                    break
        b.add(node, x)
    return np.array(b.pos, int), np.array(b.x, int).reshape(-1, 3)


def charger_greedy(prob, start, kind=2):
    pos, x, _ = _start(prob, start)
    n = prob.n
    cover = _cover(prob)
    covered = np.zeros(n, bool)
    count = np.zeros(n, int)
    for p, xi in zip(pos, x):
        covered |= cover[p]
        count[p] = int(sum(xi))
    d = np.round(np.asarray(prob.inst.demand, float) * CG_DEMAND_SCALE)
    budget, fee = float(P.BUDGET), float(P.INSTALL_FEE[kind])
    estate = prob.estate_fee
    extra = {}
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
    at = {int(p): k for k, p in enumerate(pos)}
    x = [np.array(v, int) for v in x]
    for j, m in extra.items():
        if j not in at:
            at[j] = len(pos); pos.append(j); x.append(np.zeros(3, int))
        x[at[j]][kind] += m
    return np.array(pos, int), np.array(x, int).reshape(-1, 3)


def run(name, prob, start, reading="model"):
    if name == "charger_greedy":
        return charger_greedy(prob, start)
    if name == "highest_demand":
        return _greedy(prob, start, np.asarray(prob.inst.weak, float))
    pb = possible_benefit(prob, reading)
    if name == "best_benefit":
        return _greedy(prob, start, pb)
    if name == "bounding_optimising_plus":
        if reading == "impl1":
            upper = np.asarray(prob.inst.upper, float)
        else:
            upper = P.LAMBDA * (pb / 100) / np.asarray(prob.inst.estate, float)
        return _greedy(prob, start, upper, grow=True)
    raise KeyError(name)
