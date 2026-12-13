"""A problem instance: nodes of one road network with their attributes, and the existing charging plan.

On disk: data/processed/<name>/nodes.csv (id,x,y,demand,estate_price,home), existing.csv (id,n7,n22,n50) and meta.json.
"""
import json
import os
from math import atan2, cos, radians, sin, sqrt

import numpy as np
import pandas as pd

from . import params as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")


def haversine(lon1, lat1, lon2, lat2):
    """Same formula and floor as the released code (scalar, math library)."""
    dlon, dlat = radians(lon2 - lon1), radians(lat2 - lat1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    d = 6372800 * (2 * atan2(sqrt(a), sqrt(1 - a)))
    return 0.1 if d < 0.1 else d


def distance_matrix(x, y):
    n = len(x)
    xs, ys = list(map(float, x)), list(map(float, y))
    D = np.empty((n, n))
    for i in range(n):
        D[i, i] = 0.1
        for j in range(i):
            D[i, j] = D[j, i] = haversine(xs[i], ys[i], xs[j], ys[j])
    return D


def seqsum(a):
    """Plain left-to-right float sum, as the released Python loops do (np.sum is pairwise)."""
    return float(np.cumsum(a)[-1]) if len(a) else 0.0


def data_hash(name):
    """fingerprint of an instance's input files, stored with results so outdated ones are recognised"""
    import hashlib
    h = hashlib.sha256()
    for f in ("nodes.csv", "existing.csv"):
        with open(os.path.join(PROCESSED, name, f), "rb") as g:
            h.update(g.read())
    return h.hexdigest()[:16]


class Instance:
    def __init__(self, ids, x, y, demand, estate, home, existing, name="instance", meta=None, dist=None):
        """existing: list of (node index, [n7, n22, n50])"""
        self.name, self.meta = name, meta or {}
        self.ids = list(ids)
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.demand, self.estate, self.home = (np.asarray(v, float) for v in (demand, estate, home))
        self.n = len(self.ids)
        self.existing = [(int(i), np.array(c, dtype=int)) for i, c in existing]
        self.D = distance_matrix(self.x, self.y) if dist is None else dist
        self.weight = 1 - P.OMEGA * self.home
        self.weak = self.demand * self.weight
        cover_max = (self.D <= P.RADIUS_MAX).sum(1)
        self.i1_max = cover_max
        # "upper bound" of nodes_preparation.py (social efficiency bound of [14], Eq. 11)
        self.upper = np.array([P.LAMBDA * (int(c) * w / 100) / e for c, w, e in zip(cover_max, self.weight, self.estate)])
        self.need = np.array([seqsum(self.weak[self.D[i] <= P.INITIAL_RADIUS]) for i in range(self.n)])
        self.H = np.concatenate([[0.0], np.cumsum([1 / (k + 1) for k in range(self.n + 1)])])

    @classmethod
    def load(cls, name, existing=True):
        base = os.path.join(PROCESSED, name)
        nodes = pd.read_csv(os.path.join(base, "nodes.csv"))
        plan = pd.read_csv(os.path.join(base, "existing.csv"))
        with open(os.path.join(base, "meta.json")) as f:
            meta = json.load(f)
        at = {v: i for i, v in enumerate(nodes["id"])}
        ex = [(at[r.id], [r.n7, r.n22, r.n50]) for r in plan.itertuples()]
        cache = os.path.join(base, "dist.npy")
        stamp = os.path.join(base, "nodes.csv")
        dist = np.load(cache) if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(stamp) else None
        inst = cls(nodes["id"], nodes["x"], nodes["y"], nodes["demand"], nodes["estate_price"], nodes["home"], ex,
                   name, meta, dist)
        if dist is None:
            np.save(cache, inst.D)
        return inst
