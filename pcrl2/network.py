"""Road-network distance and travel-time matrices (Implementation 2, B1-B2).

Built from the drive graph that pipeline/geometry.py rebuilds from the same dated OpenStreetMap extract (same node set as the
processed data, checked there). Edge speeds are OSMnx's: the mean posted speed of each road class where `maxspeed` is tagged,
40 km/h where a class has no tagged speed. Free-flow speeds: no congestion, parking or access time.

dist[s, v]  metres along the network from node v to node s (directed: one-way streets count)
time[s, v]  seconds of driving from node v to node s (fastest path)
Pairs with no directed path fall back to the undirected network, then to 1.3 x straight-line distance at 25 km/h.
"""
import os
import pickle

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NET = os.path.join(ROOT, "data", "raw", "networks")
PROC = os.path.join(ROOT, "data", "processed")
FLOOR = 0.1           # metres, as the released haversine floor


def _graph(n, u, v, w):
    df = pd.DataFrame(dict(u=u, v=v, w=w)).groupby(["u", "v"], as_index=False).w.min()   # parallel edges: keep the shortest
    return csr_matrix((df.w.values, (df.u.values, df.v.values)), shape=(n, n))


def _all_pairs(G):
    d = dijkstra(G, directed=True)
    miss = ~np.isfinite(d)
    if miss.any():
        u = dijkstra(G, directed=False)
        d[miss] = u[miss]
    return d, miss


def build(area):
    base = area.replace("_lodes", "")
    nodes = pd.read_csv(os.path.join(PROC, base, "nodes.csv"))
    g = pickle.load(open(os.path.join(NET, base + "_edges.pkl"), "rb"))
    if "edges" not in g:
        raise SystemExit(f"{base}: rebuild the graph with `python -m pipeline.geometry` (edges with speeds are missing)")
    at = {i: k for k, i in enumerate(nodes.id)}
    e = g["edges"]
    u, v = e.u.map(at).values, e.v.map(at).values
    n = len(nodes)
    dist, m1 = _all_pairs(_graph(n, u, v, e.length.values))
    time, m2 = _all_pairs(_graph(n, u, v, e.travel_time.values))
    from pcrl.instance import distance_matrix
    hav = distance_matrix(nodes.x.values, nodes.y.values)
    bad = ~np.isfinite(dist)
    dist[bad] = 1.3 * hav[bad]
    bad_t = ~np.isfinite(time)
    time[bad_t] = 1.3 * hav[bad_t] / (25_000 / 3600)
    dist = np.maximum(dist, FLOOR)
    info = dict(directed_missing=float(m1.mean()), undirected_missing=float(bad.mean()), detour_median=float(np.median(dist[hav > 200] / hav[hav > 200])),
                speed_median_kmh=float(np.median((dist / np.maximum(time, 1))[hav > 500]) * 3.6))
    # rows = station position s, columns = node v (travel from v to s)
    return dist.T.astype(np.float32).copy(), time.T.astype(np.float32).copy(), info


_CACHE = {}


def load(area):
    base = area.replace("_lodes", "")
    if base in _CACHE:
        return _CACHE[base]
    f = os.path.join(PROC, base, "network.npz")
    src = os.path.join(NET, base + "_edges.pkl")
    if not os.path.exists(f) or os.path.getmtime(f) < os.path.getmtime(src):
        dist, time, info = build(base)
        np.savez(f, dist=dist, time=time, info=np.array([repr(info)]))
    z = np.load(f)
    _CACHE[base] = (z["dist"], z["time"] / np.float32(3600), eval(str(z["info"][0])))       # metres, hours
    return _CACHE[base]


if __name__ == "__main__":
    import sys
    from pcrl2.config import US
    for a in sys.argv[1:] or US:
        d, t, info = load(a)
        print(a, d.shape, info, flush=True)
