"""One yardstick for every plan, whatever produced it.

  paper  Implementation 1's corrected accounting (pcrl.metrics): the paper's formula, straight lines at 23 km/h, every junction
         weighted alike. Continuity with Implementation 1 and the paper.
  imp2   Implementation 2's model: road-network distances and speeds, demand-weighted benefit, POI-based demand.
  lodes  the same model with demand from the LODES variant (jobs instead of POIs): demand the methods never trained on.
Absolute measures (imp2, lodes): demand-weighted drive time to the nearest charger, share of demand with a charger within
2 minutes' drive and within 1 km along roads, longest wait, uncovered junctions. Cost counts the chargers actually installed.
"""
import os

import numpy as np

from pcrl import params as P
from pcrl.core import Station
from pcrl.instance import Instance
from pcrl.metrics import describe, existing_norms, rebuild
from pcrl2.model import Problem, pct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Suite:
    def __init__(self, area):
        self.area = area
        self.inst = Instance.load(area)
        self.norms1 = existing_norms(self.inst)
        self.paper_model = Problem(self.inst)                    # the paper's model in the fixed environment (r1-r4 train on it)
        # Implementation 2's model needs the road graph with speeds and the LODES variant (US areas only); elsewhere
        # (the German areas of Implementation 1-M) plans get the paper score only.
        self.us = (os.path.exists(os.path.join(ROOT, "data", "raw", "networks", area + "_edges.pkl"))
                   and os.path.isdir(os.path.join(ROOT, "data", "processed", area + "_lodes")))
        self.imp2 = self.lodes = None
        if self.us:
            self.lodes_inst = Instance.load(area + "_lodes")
            self.lodes_inst.D = None                             # only its demand is used
            self.imp2 = Problem(self.inst, network=True, demand_benefit=True)
            self.lodes = Problem(self.inst, network=True, demand_benefit=True, demand_from=self.lodes_inst)

    def _abs(self, prob, pos, x):
        parts, det = prob.parts(pos, x)
        score, b, t, c, w = prob.score(parts)
        near = prob.time_h[np.asarray(pos, int)].min(0) * 60
        near_m = prob.dist[np.asarray(pos, int)].min(0)
        wts = prob.weak / prob.weak.sum()
        busy = det["D"] > 0
        return dict(score=pct(score), benefit=100 * b, travel=100 * t, charging=100 * c, wait=100 * w,
                    drive_nearest_min=float((near * wts).sum()), within2min=float(100 * wts[near <= 2].sum()),
                    within1km=float(100 * wts[near_m <= 1000].sum()),
                    drive_max_min=float(near.max()), wait_max_min=float((det["W"][busy] * 60).max()) if busy.any() else 0.0,
                    uncovered=float(100 * (det["cov"] == 0).mean()), saturated=int((det["W"] >= P.INF).sum()))

    def evaluate(self, pos, x):
        pos = np.asarray(pos, int)
        x = np.asarray(x, int).reshape(-1, 3)
        keep = x.sum(1) > 0
        pos, x = pos[keep], x[keep]
        out = dict(stations=int(len(pos)), chargers=int(x.sum()), cost=float(self.paper_model.plan_cost(pos, x)))
        out["within_budget"] = bool(out["cost"] <= P.BUDGET + 1e-6)
        if len(pos) == 0:
            return out
        st = rebuild(self.inst, [Station(int(p), [int(v) for v in xi]) for p, xi in zip(pos, x)])
        d = describe(st, self.norms1)
        out["paper"] = {k: d[k] for k in ("score", "benefit", "wait", "travel", "charging", "travel_max", "wait_max", "uncovered")}
        with np.errstate(all="ignore"):
            out["paper_fixed"] = dict(score=pct(self.paper_model.score(self.paper_model.parts(pos, x)[0])[0]))
            if self.us:
                out["imp2"] = self._abs(self.imp2, pos, x)
                out["lodes"] = self._abs(self.lodes, pos, x)
        return out
