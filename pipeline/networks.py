"""Area polygons and drive networks from dated Geofabrik extracts (data/raw/fetch_pbf.sh), built by OSMnx's own filter and simplification.
   python -m pipeline.networks [area ...]"""
import os, pickle, sys
import geopandas as gpd, osmnx as ox, pandas as pd
from .areas import AREAS, PAPER
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, NET = os.path.join(ROOT, "data", "raw"), os.path.join(ROOT, "data", "raw", "networks")
os.makedirs(NET, exist_ok=True)
ox.settings.cache_folder = os.path.join(RAW, "osm_cache")


FORCE = "--force" in sys.argv
_DONE = set()


def polygons(name):
    """GeoDataFrame of the area's districts: district, geometry (EPSG:4326)."""
    f = os.path.join(NET, name + "_districts.geojson")
    if os.path.exists(f) and not (FORCE and name not in _DONE):
        return gpd.read_file(f)
    _DONE.add(name)
    a = AREAS[name]
    if a["country"] == "DE":
        q = [p if isinstance(p, tuple) else (p, None) for p in a["places"]]
        g = ox.geocode_to_gdf([p for p, _ in q], which_result=[w for _, w in q])
        g = gpd.GeoDataFrame({"district": g["display_name"]}, geometry=g.geometry.values, crs=4326)
    elif a["city"] == "chicago":
        g = gpd.read_file(os.path.join(RAW, "us", "chi_ca.geojson"))
        g = g[g["area_numbe"].astype(int).isin(a["districts"])]
        g = gpd.GeoDataFrame({"district": g["community"].values}, geometry=g.geometry.values, crs=4326)
    else:
        g = gpd.read_file(os.path.join(RAW, "us", "ny_nta.geojson"))
        g = g[g["NTA2020"].isin(a["districts"])]
        g = gpd.GeoDataFrame({"district": (g["NTA2020"] + " " + g["NTAName"]).values}, geometry=g.geometry.values, crs=4326)
    g.to_file(f, driver="GeoJSON")
    return g


import re, types
import osmium
from shapely.geometry import Point
from shapely.prepared import prep
PBF = {"hannover": "niedersachsen-220101", "dresden": "sachsen-220101", "chicago": "illinois-260101", "newyork": "new-york-260101"}
TAGS = ("amenity", "shop", "office", "leisure", "tourism")
DRIVE = re.findall(r'\["(\w+)"(?:([!~]+)"([^"]*)")?\]', ox._overpass._get_osm_filter("drive"))


def is_drive(tags):
    """OSMnx's drive filter, as Overpass evaluates it (regex search; a missing key passes a negative test)"""
    for key, op, pattern in DRIVE:
        v = tags.get(key)
        if op == "":
            if v is None:
                return False
        elif op == "!~" and v is not None and re.search(pattern, v):
            return False
    return True


def extract(pbf, boxes):
    """One pass over the file for several areas: {name: (ways, pois)} within each area's buffered bounding box"""
    out = {k: ([], []) for k in boxes}
    fp = osmium.FileProcessor(pbf).with_locations().with_filter(osmium.filter.KeyFilter("highway", *TAGS))
    for o in fp:
        t = o.tags
        if o.is_node():
            if not any(k in t for k in TAGS):
                continue
            x, y = o.location.lon, o.location.lat
            for k, (x0, y0, x1, y1) in boxes.items():
                if x0 <= x <= x1 and y0 <= y <= y1:
                    out[k][1].append((x, y))
        elif o.is_way():
            hw, poi = "highway" in t, any(k in t for k in TAGS)
            if not (poi or (hw and is_drive(t))):
                continue
            pts = [(n.ref, n.lon, n.lat) for n in o.nodes if n.location.valid()]
            if not pts:
                continue
            for k, (x0, y0, x1, y1) in boxes.items():
                if any(x0 <= p[1] <= x1 and y0 <= p[2] <= y1 for p in pts):
                    if hw and is_drive(t):
                        out[k][0].append((o.id, pts, {g.k: g.v for g in t}))
                    if poi:
                        cx = sum(p[1] for p in pts) / len(pts); cy = sum(p[2] for p in pts) / len(pts)
                        out[k][1].append((cx, cy))
    return out


def build_all(names):
    todo = [n for n in names if FORCE or not os.path.exists(os.path.join(NET, n + ".pkl"))]
    for city, f in PBF.items():
        mine = [n for n in todo if n.startswith(city)]
        path = os.path.join(RAW, "pbf", f + ".osm.pbf")
        if not mine:
            continue
        if not os.path.exists(path):
            print(city, "extract not downloaded yet"); continue
        polys = {n: polygons(n).geometry.union_all() for n in mine}
        pad = 0.02
        boxes = {n: (p.bounds[0] - pad, p.bounds[1] - pad, p.bounds[2] + pad, p.bounds[3] + pad) for n, p in polys.items()}
        for n, (ways, pois) in extract(path, boxes).items():
            nodes = {r: (x, y) for _, pts, _ in ways for r, x, y in pts}
            js = {"elements": [{"type": "node", "id": r, "lon": x, "lat": y} for r, (x, y) in nodes.items()] +
                              [{"type": "way", "id": i, "nodes": [r for r, _, _ in pts], "tags": t} for i, pts, t in ways]}
            ox._overpass._download_overpass_network = lambda *a, js=js: iter([js])
            G = ox.graph_from_polygon(polys[n], network_type="drive")
            inside = prep(polys[n])
            poi = pd.DataFrame([p for p in pois if inside.contains(Point(p))], columns=["x", "y"])
            nd = pd.DataFrame([(k, d["x"], d["y"]) for k, d in G.nodes(data=True)], columns=["id", "x", "y"])
            pickle.dump(dict(nodes=nd, edges=G.number_of_edges(), poi=poi, date=f[-6:]), open(os.path.join(NET, n + ".pkl"), "wb"))
            print(n, "nodes", len(nd), "edges", G.number_of_edges(), "poi", len(poi), "| paper", PAPER.get(n), flush=True)


def build(name):
    f = os.path.join(NET, name + ".pkl")
    if not os.path.exists(f):
        build_all([name])
    return pickle.load(open(f, "rb"))


if __name__ == "__main__":
    build_all([a for a in sys.argv[1:] if a != "--force"] or list(AREAS))
