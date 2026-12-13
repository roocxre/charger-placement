"""Profile of every Chicago community area / New York community district, for judging and choosing study areas.
   python -m pipeline.city_profile -> data/raw/us/profile_<city>.csv"""
import json, os, pickle, sys
import geopandas as gpd, numpy as np, osmnx as ox, pandas as pd
from .networks import RAW, PBF, extract

CD = False


def districts(city):
    if city == "chicago":
        g = gpd.read_file(os.path.join(RAW, "us", "chi_ca.geojson")); return gpd.GeoDataFrame({"id": g["area_numbe"].astype(int), "name": g["community"]}, geometry=g.geometry, crs=4326)
    if CD:                                              # community districts: only for profiling the earlier hand-picked areas
        g = gpd.read_file(os.path.join(RAW, "us", "ny_cd.geojson")); c = next(k for k in g.columns if k.lower() in ("boro_cd", "borocd"))
        g = g[g[c].astype(int) % 100 <= 20]; return gpd.GeoDataFrame({"id": g[c].astype(int).values, "name": g[c].astype(str).values}, geometry=g.geometry.values, crs=4326)
    g = gpd.read_file(os.path.join(RAW, "us", "ny_nta.geojson")); g = g[g["NTAType"].astype(str) == "0"]      # residential NTAs
    return gpd.GeoDataFrame({"id": g["NTA2020"].values, "name": (g["BoroName"] + ": " + g["NTAName"]).values}, geometry=g.geometry.values, crs=4326)

def city_nodes(city, g):
    """junctions of the whole city's drive network, built exactly like the study areas"""
    f = os.path.join(RAW, "networks", f"_city_{city}{'_cd' if CD else ''}.pkl")
    if not os.path.exists(f):
        p = g.geometry.union_all().buffer(0); b = p.bounds; pad = .02
        ways, _ = extract(os.path.join(RAW, "pbf", PBF[city] + ".osm.pbf"), {"x": (b[0]-pad, b[1]-pad, b[2]+pad, b[3]+pad)})["x"]
        nd = {r: (x, y) for _, pts, _ in ways for r, x, y in pts}
        js = {"elements": [{"type": "node", "id": r, "lon": x, "lat": y} for r, (x, y) in nd.items()] + [{"type": "way", "id": i, "nodes": [r for r, _, _ in q], "tags": t} for i, q, t in ways]}
        ox._overpass._download_overpass_network = lambda *a: iter([js])
        G = ox.graph_from_polygon(p, network_type="drive", retain_all=True)
        pickle.dump(pd.DataFrame([(d["x"], d["y"]) for _, d in G.nodes(data=True)], columns=["x", "y"]), open(f, "wb"))
    return pickle.load(open(f, "rb"))

def profile(city):
    g = districts(city).reset_index(drop=True); st, fips = ("IL", "17") if city == "chicago" else ("NY", "36")
    g["km2"] = g.to_crs(g.estimate_utm_crs()).area / 1e6
    def join(x, y, w=None):
        p = gpd.GeoDataFrame({"w": 1.0 if w is None else np.asarray(w, float)}, geometry=gpd.points_from_xy(x, y), crs=4326, index=range(len(x)))
        j = gpd.sjoin(p, g[["geometry"]], predicate="within"); return j.groupby("index_right")["w"].sum().reindex(g.index).fillna(0).values
    n = city_nodes(city, g); g["nodes"] = join(n.x, n.y)
    fs = json.load(open(os.path.join(RAW, "us", f"afdc_{st}.json")))["fuel_stations"]; fs = [q for q in fs if (q["ev_level2_evse_num"] or 0) + (q["ev_dc_fast_num"] or 0) > 0]
    g["stations"] = join([q["longitude"] for q in fs], [q["latitude"] for q in fs])
    t = gpd.read_file("zip://" + os.path.join(RAW, "us", f"tract_{fips}.zip")).to_crs(4326); gid = "1400000US" + t["GEOID"]
    acs = lambda k: pd.read_csv(os.path.join(RAW, "us", f"acs_{k}.dat"), sep="|").set_index("GEO_ID").reindex(gid)
    u, r, p = acs("b25024"), acs("b25058")["B25058_E001"].values, acs("b01003")["B01003_E001"].values; c = t.representative_point()
    g["pop"] = join(c.x, c.y, p); g["units"] = join(c.x, c.y, u["B25024_E001"].values)
    g["one_unit"] = join(c.x, c.y, (u["B25024_E002"] + u["B25024_E003"]).values) / g["units"]; g["detached"] = join(c.x, c.y, u["B25024_E002"].values) / g["units"]
    ok = (r > 0) & (p > 0); g["rent"] = join(c.x[ok], c.y[ok], (r * p)[ok]) / join(c.x[ok], c.y[ok], p[ok])
    w = pd.read_csv(os.path.join(RAW, "us", f"lodes_{st.lower()}_wac.csv.gz"), usecols=["w_geocode", "C000"], dtype={"w_geocode": str}).merge(
        pd.read_csv(os.path.join(RAW, "us", f"lodes_{st.lower()}_xwalk.csv.gz"), usecols=["tabblk2020", "blklatdd", "blklondd"], dtype={"tabblk2020": str}), left_on="w_geocode", right_on="tabblk2020")
    g["jobs"] = join(w.blklondd, w.blklatdd, w.C000)
    g["density"] = g["pop"] / g.km2; g["job_density"] = g.jobs / g.km2; g["st_per_100k"] = g.stations / g["pop"] * 1e5; g["node_density"] = g.nodes / g.km2
    g.drop(columns="geometry").to_csv(os.path.join(RAW, "us", f"profile_{city}.csv"), index=False); return g

def summary(g, ids=None):
    s = g if ids is None else g[g.id.isin(ids)]; P = s["pop"].sum()
    return dict(districts=len(s), nodes=int(s.nodes.sum()), km2=round(s.km2.sum()), pop=int(P), pct_pop=round(100 * P / g["pop"].sum(), 1), pct_stations=round(100 * s.stations.sum() / g.stations.sum(), 1),
                density=int(P / s.km2.sum()), jobs_km2=int(s.jobs.sum() / s.km2.sum()), detached=round(100 * (s.detached * s.units).sum() / s.units.sum(), 1), one_unit=round(100 * (s.one_unit * s.units).sum() / s.units.sum(), 1),
                rent=int((s.rent.fillna(0) * s["pop"]).sum() / P), stations=int(s.stations.sum()), st_per_100k=round(s.stations.sum() / P * 1e5, 1))

if __name__ == "__main__":
    from .areas import HAND_PICKED as AREAS
    CD = True
    for city in ("chicago", "newyork"):
        g = profile(city); rows = {"WHOLE CITY": summary(g)}
        for n, a in AREAS.items():
            if a.get("city") == city: rows[n] = summary(g, a["districts"])
        rows["both areas"] = summary(g, sum([a["districts"] for a in AREAS.values() if a.get("city") == city], []))
        rows["median district"] = {k: round(float(g[c].median() * f), 1) for k, c, f in (("density", "density", 1), ("jobs_km2", "job_density", 1), ("detached", "detached", 100), ("one_unit", "one_unit", 100), ("rent", "rent", 1), ("stations", "stations", 1), ("st_per_100k", "st_per_100k", 1), ("nodes", "nodes", 1))}
        print(city); print(pd.DataFrame(rows).T.to_string())
