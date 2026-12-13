"""Stronger baselines for Implementation 2 (C1). Each works on a Problem, so it optimises the same model the agent of a rung
trains on (the paper's model, or Implementation 2's), and starts from the existing chargers (Exp. 1) or from nothing (Exp. 2).

score_greedy     lazy greedy on score gained per euro over all moves PCRL can make: a new station at a free node (lookup-table
                 configuration, as PCRL's create actions) or one more 22 kW charger at a station with fewer than K
coverage_greedy  greedy on benefit gained per euro, new stations only (the marginal reading of BestBenefit, generalised)
coverage_ilp     exact optimum of the benefit term under the budget (integer programme, HiGHS), every new station 8 x 22 kW;
                 the benefit is concave in coverage, so it is modelled exactly by its chords. Cost terms are ignored; the plan
                 is then scored in full like every other.
"""
import heapq

import numpy as np
from scipy import sparse
from scipy.optimize import LinearConstraint, milp

from pcrl import params as P
from pcrl2.model import FEE, existing_plan

INC = np.array([0, 1, 0])


def _start(prob, start):
    if start == "existing":
        pos, x = existing_plan(prob.inst)
        return [int(p) for p in pos], [np.array(v, int) for v in x], {int(p) for p in pos}
    return [], [], set()


def _score(prob, pos, x):
    if not pos:
        return 0.0
    with np.errstate(all="ignore"):
        return max(prob.score(prob.parts(pos, np.array(x))[0])[0], P.SCORE_FLOOR)


def score_greedy(prob, start):
    pos, x, _ = _start(prob, start)
    budget = float(P.BUDGET)
    cur = _score(prob, pos, x)
    occ = set(pos)
    heap = []                                   # (-ratio bound, tiebreak, kind, node)
    for j in range(prob.n):
        if j not in occ:
            heapq.heappush(heap, (-np.inf, j, "new", j))
    for s, p in enumerate(pos):
        if x[s].sum() < P.K:
            heapq.heappush(heap, (-np.inf, prob.n + p, "inc", p))

    def trial(kind, j):
        if kind == "new":
            xi = np.array(prob.default_config(j), int)
            fee = prob.fee(j, xi)
            return (_score(prob, pos + [j], x + [xi]) - cur) / fee, fee
        s = pos.index(j)
        if x[s].sum() >= P.K:
            return None, None
        y = list(x); y[s] = x[s] + INC
        return (_score(prob, pos, y) - cur) / FEE[1], FEE[1]

    best = (cur, list(pos), [v.copy() for v in x])
    while heap:
        _, tb, kind, j = heapq.heappop(heap)
        if kind == "new" and j in occ:
            continue
        r, fee = trial(kind, j)
        if r is None or budget - fee <= 0:
            continue                            # budget only shrinks: never affordable again
        if heap and -heap[0][0] > r + 1e-15:
            heapq.heappush(heap, (-r, tb, kind, j))
            continue
        if r <= 0:
            # No move gains. From an empty plan the first stations score below zero (all demand queues at them), and
            # gains need not shrink there, so stale bounds can mislead: re-evaluate every move, then take the one that
            # loses least and carry on until the budget is spent; the best plan seen is returned (as PCRL's episodes).
            cand = [(tb, kind, j)] + [(e[1], e[2], e[3]) for e in heap if not (e[2] == "new" and e[3] in occ)]
            heap = []
            for tb2, k2, j2 in cand:
                r2, f2 = trial(k2, j2)
                if r2 is not None and budget - f2 > 0:
                    heap.append((-r2, tb2, k2, j2, r2 * f2))
            if not heap:
                break
            tb, kind, j, _ = max(((e[1], e[2], e[3], e[4]) for e in heap), key=lambda e: e[3])
            heap = [(e[0], e[1], e[2], e[3]) for e in heap if (e[1], e[2], e[3]) != (tb, kind, j)]
            heapq.heapify(heap)
            r, fee = trial(kind, j)
        budget -= fee
        if kind == "new":
            pos.append(j); x.append(np.array(prob.default_config(j), int)); occ.add(j)
            heapq.heappush(heap, (-np.inf, prob.n + j, "inc", j))
        else:
            s = pos.index(j); x[s] = x[s] + INC
            heapq.heappush(heap, (-r, tb, kind, j))
        cur = _score(prob, pos, x)
        if cur > best[0]:
            best = (cur, list(pos), [v.copy() for v in x])
    _, pos, x = best
    return np.array(pos, int), np.array(x, int).reshape(-1, 3)


def _radius(cfg):
    cap = float(np.dot([7, 22, 50], cfg))
    return P.RADIUS_MAX / (1 + np.exp(-cap / 100))


def coverage_greedy(prob, start):
    pos, x, occ = _start(prob, start)
    cov = np.zeros(prob.n, int)
    for p, xi in zip(pos, x):
        cov += prob.dist[p] <= _radius(xi)
    budget = float(P.BUDGET)
    cfg = [np.array(prob.default_config(j), int) for j in range(prob.n)]
    rad = np.array([_radius(c) for c in cfg])
    fee = np.array([prob.fee(j, cfg[j]) for j in range(prob.n)])
    hits = prob.dist <= rad[:, None]                       # row j: nodes a station at j would cover
    hitsf = hits.astype(float)
    free = np.ones(prob.n, bool); free[list(occ)] = False
    while True:
        marg = (prob.H[cov + 1] - prob.H[cov]) * prob.bw
        gain = hitsf @ marg / fee
        gain[~free | (budget - fee <= 0)] = -1
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        budget -= fee[j]; free[j] = False; cov += hits[j]
        pos.append(j); x.append(cfg[j])
    return np.array(pos, int), np.array(x, int).reshape(-1, 3)


def coverage_ilp(prob, start, levels=40, time_limit=300, gap=0.005):
    pos0, x0, occ = _start(prob, start)
    n = prob.n
    cfg = np.array([0, 8, 0])
    r = _radius(cfg)
    J = np.array([j for j in range(n) if j not in occ])
    c0 = np.zeros(n)
    for p, xi in zip(pos0, x0):
        c0 += prob.dist[p] <= _radius(xi)
    a = sparse.csr_matrix((prob.dist[J] <= r).T.astype(float))          # n x |J|
    fee = np.array([prob.fee(j, cfg) for j in J])
    nJ = len(J)
    # variables: y (|J|, binary) | c (n) | t (n)
    I = sparse.identity(n, format="csr")
    eq = sparse.hstack([-a, I, sparse.csr_matrix((n, n))])                 # c - A y = c0
    rows, rhs = [], []
    for k in range(levels):                                               # t <= H(k) + (c - k)/(k+1)
        rows.append(sparse.hstack([sparse.csr_matrix((n, nJ)), -I / (k + 1), I]))
        rhs.append(np.full(n, prob.H[k] - k / (k + 1)))
    chords = sparse.vstack(rows)
    bud = sparse.csr_matrix(np.concatenate([fee, np.zeros(2 * n)])[None, :])
    cons = [LinearConstraint(eq, c0, c0), LinearConstraint(chords, -np.inf, np.concatenate(rhs)), LinearConstraint(bud, -np.inf, P.BUDGET - 1)]
    obj = np.concatenate([np.zeros(nJ), np.zeros(n), -prob.bw])
    integ = np.concatenate([np.ones(nJ), np.zeros(2 * n)])
    from scipy.optimize import Bounds
    lb = np.zeros(nJ + 2 * n); ub = np.concatenate([np.ones(nJ), np.full(2 * n, np.inf)])
    res = milp(obj, constraints=cons, integrality=integ, bounds=Bounds(lb, ub),
               options=dict(time_limit=time_limit, mip_rel_gap=gap, disp=False))
    if res.x is None:
        return None, dict(status=res.status, message=res.message)
    y = res.x[:nJ] > 0.5
    pos = list(pos0) + [int(j) for j in J[y]]
    x = list(x0) + [cfg.copy() for _ in range(int(y.sum()))]
    info = dict(status=int(res.status), message=str(res.message), objective=float(-res.fun), bound=float(-getattr(res, "mip_dual_bound", res.fun)),
                gap=float(getattr(res, "mip_gap", np.nan)), new_stations=int(y.sum()))
    return (np.array(pos, int), np.array(x, int).reshape(-1, 3)), info
