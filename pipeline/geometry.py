"""Edge geometry for the figures: rebuilds each area's drive network exactly as pipeline/networks.py does and keeps the edges, plus
all drive roads around each city as a background layer.   python -m pipeline.geometry [city ...]

  data/raw/networks/<area>_edges.pkl   dict(nodes=DataFrame id,x,y, lines=[array (k,2) lon/lat])   (node ids must equal data/processed/<area>/nodes.csv)
  data/raw/networks/_context_<city>.pkl   dict(lines=[...], major=[...])   drive roads in the padded box around all of the city's areas
"""
import os, pickle, re, sys
import numpy as np, osmnx as ox, pandas as pd
from .areas import AREAS
from .networks import NET, RAW, PBF, extract, polygons

MAJOR = {"motorway", "trunk", "primary", "secondary", "motorway_link", "trunk_link", "primary_link"}
CITY = {"hannover": ["hannover_1", "hannover_2"], "dresden": ["dresden_1", "dresden_2"],
        "chicago": ["chicago_dense", "chicago_middle", "chicago_low"], "newyork": ["newyork_dense", "newyork_middle", "newyork_low"]}


def _kmh(v):
    """posted speed in km/h from an OSM maxspeed value (string, number or list of them); None when unreadable"""
    vals = v if isinstance(v, list) else [v]
    out = []
    for t in vals:
        if t is None or (isinstance(t, float) and np.isnan(t)):
            continue
        m = re.search(r"(\d+(?:\.\d+)?)", str(t))
        if m:
            out.append(float(m.group(1)) * (1.609344 if "mph" in str(t) else 1.0))
    return float(np.mean(out)) if out else None


def edge_table(G, fallback=40.0):
    """edges with length, speed and travel time: OSMnx's rule (mean posted speed of the road class where tagged, else a
    fallback of 40 km/h), parsed here because OSMnx's own helper fails on some tags of these extracts (Implementation 2)"""
    hw = lambda h: str(h[0] if isinstance(h, list) else h)
    rows = [(u, v, float(d["length"]), hw(d.get("highway")), _kmh(d.get("maxspeed"))) for u, v, d in G.edges(data=True)]
    e = pd.DataFrame(rows, columns=["u", "v", "length", "highway", "posted"])
    cls = e.groupby("highway").posted.mean()
    e["speed_kph"] = e.posted.fillna(e.highway.map(cls)).fillna(fallback)
    e["travel_time"] = e.length / (e.speed_kph * 1000 / 3600)
    return e.drop(columns="posted")


def lines_of(G):
    out = []
    for u, v, d in G.edges(data=True):
        if "geometry" in d:
            out.append(np.asarray(d["geometry"].coords))
        else:
            out.append(np.array([[G.nodes[u]["x"], G.nodes[u]["y"]], [G.nodes[v]["x"], G.nodes[v]["y"]]]))
    return out


def build_city(city):
    names = CITY[city]
    polys = {n: polygons(n).geometry.union_all() for n in names}
    pad = 0.02
    boxes = {n: (p.bounds[0] - pad, p.bounds[1] - pad, p.bounds[2] + pad, p.bounds[3] + pad) for n, p in polys.items()}
    b = np.array(list(boxes.values()))
    ctx = (b[:, 0].min() - .03, b[:, 1].min() - .02, b[:, 2].max() + .03, b[:, 3].max() + .02)
    res = extract(os.path.join(RAW, "pbf", PBF[city] + ".osm.pbf"), dict(boxes, _context=ctx))
    for n in names:
        ways, _ = res[n]
        nodes = {r: (x, y) for _, pts, _ in ways for r, x, y in pts}
        js = {"elements": [{"type": "node", "id": r, "lon": x, "lat": y} for r, (x, y) in nodes.items()] +
                          [{"type": "way", "id": i, "nodes": [r for r, _, _ in pts], "tags": t} for i, pts, t in ways]}
        ox._overpass._download_overpass_network = lambda *a, js=js: iter([js])
        G = ox.graph_from_polygon(polys[n], network_type="drive")
        nd = pd.DataFrame([(k, d["x"], d["y"]) for k, d in G.nodes(data=True)], columns=["id", "x", "y"])
        ref = pd.read_csv(os.path.join(os.path.dirname(RAW), "processed", n, "nodes.csv"))
        same = set(nd.id) == set(ref.id)
        print(n, "nodes", len(nd), "edges", G.number_of_edges(), "same node set as processed data:", same, flush=True)
        if not same:
            raise SystemExit(f"{n}: rebuilt network differs from the processed one")
        edges = edge_table(G)
        pickle.dump(dict(nodes=nd, lines=lines_of(G), edges=edges), open(os.path.join(NET, n + "_edges.pkl"), "wb"))
    ways, _ = res["_context"]
    lines = [np.array([(x, y) for _, x, y in pts]) for _, pts, _ in ways if len(pts) > 1]
    major = [np.array([(x, y) for _, x, y in pts]) for _, pts, t in ways if len(pts) > 1 and t.get("highway") in MAJOR]
    pickle.dump(dict(lines=lines, major=major, box=ctx), open(os.path.join(NET, f"_context_{city}.pkl"), "wb"))
    print(city, "context ways", len(lines), "major", len(major), flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:] or list(CITY):
        build_city(c)
