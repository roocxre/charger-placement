"""Processed datasets in the released format.   python -m pipeline.build [area ...] [--quantile 0.98]

Follows Preprocessing/*.py where it is defined. Reconstruction choices (the paper's inputs are proprietary or unspecified):
  demand   trips ending per cell ~ 0.6 * POI share + 0.4 * resident share (OSM; Zensus 2022 / ACS 2023). Cells have the size of the
           released Hannover grid (about 667 x 518 m). Then as released: divide by the nodes in the cell, +0.05, cap at 250, divide by max.
           Trip counts have no absolute scale here, so they are scaled until the cap binds at the given quantile of cells.
           The US areas also get a *_lodes variant with jobs (LODES 2022) instead of POIs.
  rent     per district: Zensus 2022 net rent (DE); ACS median contract rent / 80 m2 / 1.08 USD per EUR (US).
  home     per district: detached one-family houses / residential buildings. Zensus 2022 counts buildings (DE); ACS B25024 counts
           units, converted to buildings with typical units per structure (US).
  existing register devices merged into sites (about 10 m), at their nearest node, first site per node, all connectors as 22 kW (as released).
           DE: Bundesnetzagentur, in service by 2021-12-31 (of the cutoffs tried, closest to the paper's station counts: 53/29/30/27 nodes against 55/50/29/27) and still registered. US: AFDC public stations, L2 + DC fast.
"""
import io, json, os, sys, zipfile
import geopandas as gpd, numpy as np, pandas as pd
from pyproj import Transformer
from .areas import AREAS, PAPER
from .networks import RAW, ROOT, build as network, polygons

CELL_X, CELL_Y = 667.0, 518.0
POI_SHARE, RENT_M2, USD_PER_EUR, DE_CUTOFF = 0.6, 80.0, 1.08, "2021-12-31"
UNITS = {"002": 1, "003": 1, "004": 2, "005": 3.5, "006": 7, "007": 14.5, "008": 30, "009": 100, "010": 1, "011": 1}
CACHE = {}


def area_geom(name):
    return polygons(name).geometry.union_all()


def local_crs(name):
    return polygons(name).estimate_utm_crs()


def points_in(geom, x, y):
    return gpd.GeoSeries(gpd.points_from_xy(x, y), crs=4326).within(geom).values


def zensus(zipname, member, cols, bbox3035, size=100):
    """rows of a Zensus 2022 100 m grid within a EPSG:3035 bounding box, read in chunks"""
    key = (zipname, bbox3035)
    if key in CACHE:
        return CACHE[key]
    x0, y0, x1, y1 = bbox3035
    parts = []
    with zipfile.ZipFile(os.path.join(RAW, "zensus", zipname)) as z:
        with z.open(next(n for n in z.namelist() if member in n)) as f:
            for c in pd.read_csv(f, sep=";", decimal=",", na_values=["–", "-"], chunksize=500_000, dtype=str, encoding="utf-8"):
                x, y = c["x_mp_100m"].astype(float), c["y_mp_100m"].astype(float)
                parts.append(c[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)])
    df = pd.concat(parts)
    for k in df.columns[1:]:
        if k != "werterlaeuternde_Zeichen":
            df[k] = pd.to_numeric(df[k].str.replace(",", ".").replace({"–": None, "-": None}), errors="coerce")
    lon, lat = Transformer.from_crs(3035, 4326, always_xy=True).transform(df["x_mp_100m"].values, df["y_mp_100m"].values)
    df["lon"], df["lat"] = lon, lat
    CACHE[key] = df
    return df


def bbox3035(name):
    return tuple(polygons(name).to_crs(3035).total_bounds)


def acs(table):
    if table not in CACHE:
        CACHE[table] = pd.read_csv(os.path.join(RAW, "us", f"acs_{table}.dat"), sep="|").set_index("GEO_ID")
    return CACHE[table]


def tracts(name):
    st = "17" if AREAS[name]["city"] == "chicago" else "36"
    if st not in CACHE:
        CACHE[st] = gpd.read_file("zip://" + os.path.join(RAW, "us", f"tract_{st}.zip")).to_crs(4326)
    t = CACHE[st]
    t = t[t.intersects(area_geom(name))].copy()
    gid = "1400000US" + t["GEOID"]
    t["pop"] = acs("b01003")["B01003_E001"].reindex(gid).values
    t["rent"] = acs("b25058")["B25058_E001"].reindex(gid).values
    u = acs("b25024").reindex(gid)
    for k in UNITS:
        t["u" + k] = u[f"B25024_E{k}"].values
    t["rent"] = t["rent"].where(t["rent"] > 0)
    return t


class Grid:
    def __init__(self, name):
        self.tr = Transformer.from_crs(4326, local_crs(name), always_xy=True)
        x0, y0, x1, y1 = polygons(name).to_crs(local_crs(name)).total_bounds
        self.x0, self.y0 = x0, y0
        self.nx, self.ny = int((x1 - x0) / CELL_X) + 1, int((y1 - y0) / CELL_Y) + 1

    def cell(self, lon, lat):
        x, y = self.tr.transform(np.asarray(lon, float), np.asarray(lat, float))
        cx = np.clip(((np.asarray(x) - self.x0) / CELL_X).astype(int), 0, self.nx - 1)
        cy = np.clip(((np.asarray(y) - self.y0) / CELL_Y).astype(int), 0, self.ny - 1)
        return cy * self.nx + cx

    def count(self, lon, lat, w=None):
        return np.bincount(self.cell(lon, lat), weights=w, minlength=self.nx * self.ny).astype(float)


def population(name, grid):
    geom = area_geom(name)
    if AREAS[name]["country"] == "DE":
        z = zensus("Zensus2022_Bevoelkerungszahl.zip", "100m-Gitter", None, bbox3035(name))
        z = z[points_in(geom, z["lon"], z["lat"])]
        return grid.count(z["lon"], z["lat"], z["Einwohner"].fillna(0).values)
    t = tracts(name).to_crs(local_crs(name))
    a = t.geometry.area
    t["geometry"] = t.geometry.intersection(gpd.GeoSeries([geom], crs=4326).to_crs(t.crs).iloc[0])
    rng = np.random.default_rng(0); xs, ys, ws = [], [], []
    for g, p, full in zip(t.geometry, t["pop"], a):
        if g.is_empty or not p > 0:
            continue
        x0, y0, x1, y1 = g.bounds
        q = gpd.GeoSeries(gpd.points_from_xy(rng.uniform(x0, x1, 400), rng.uniform(y0, y1, 400)), crs=t.crs)
        q = q[q.within(g)]
        xs += list(q.x); ys += list(q.y); ws += [p * g.area / full / max(len(q), 1)] * len(q)
    lon, lat = Transformer.from_crs(t.crs, 4326, always_xy=True).transform(xs, ys)
    return grid.count(lon, lat, ws)


def jobs(name, grid):
    st = "il" if AREAS[name]["city"] == "chicago" else "ny"
    w = pd.read_csv(os.path.join(RAW, "us", f"lodes_{st}_wac.csv.gz"), usecols=["w_geocode", "C000"], dtype={"w_geocode": str})
    x = pd.read_csv(os.path.join(RAW, "us", f"lodes_{st}_xwalk.csv.gz"), usecols=["tabblk2020", "blklatdd", "blklondd"], dtype={"tabblk2020": str})
    w = w.merge(x, left_on="w_geocode", right_on="tabblk2020")
    w = w[points_in(area_geom(name), w["blklondd"], w["blklatdd"])]
    return grid.count(w["blklondd"], w["blklatdd"], w["C000"].values)


def demand(node_cell, mass, quantile):
    dens = np.bincount(node_cell, minlength=len(mass))
    v = np.where(dens > 0, mass / np.maximum(dens, 1), 0)
    scale = 250 / np.quantile(v[dens > 0], quantile)
    v = np.minimum(v * scale + 0.05, 250)
    return (v / v.max())[node_cell]


def per_district(name):
    """district -> (rent EUR/m2, home share of buildings, share of units)"""
    g = polygons(name); out = {}
    if AREAS[name]["country"] == "DE":
        r = zensus("Zensus2022_Durchschn_Nettokaltmiete.zip", "100m-Gitter", None, bbox3035(name))
        b = zensus("Gebaeude_mit_Wohnraum_nach_Gebaeudetyp_Groesse.zip", "100m-Gitter", None, bbox3035(name))
        for d, geom in zip(g["district"], g.geometry):
            rr = r[points_in(geom, r["lon"], r["lat"])]["durchschnMieteQM"].mean()
            bb = b[points_in(geom, b["lon"], b["lat"])]
            share = bb["FreiEFH"].fillna(0).sum() / bb["Insgesamt_Gebaeude"].fillna(0).sum()
            out[d] = (float(rr), float(share), None)
    else:
        t = tracts(name); rep = t.geometry.representative_point()
        for d, geom in zip(g["district"], g.geometry):
            s = t[rep.within(geom).values]
            ok = s["rent"].notna() & (s["pop"] > 0)
            rent = np.average(s["rent"][ok], weights=s["pop"][ok]) / RENT_M2 / USD_PER_EUR
            buildings = sum(s["u" + k].sum() / f for k, f in UNITS.items())
            units = sum(s["u" + k].sum() for k in UNITS)
            out[d] = (float(rent), float(s["u002"].sum() / buildings), float(s["u002"].sum() / units))
    return out


def existing(name, nodes):
    geom = area_geom(name)
    if AREAS[name]["country"] == "DE":
        f = os.path.join(RAW, "bnetza", "Ladesaeulenregister_2026-11-12.csv")
        raw = open(f, "rb").read()
        try: text = raw.decode("utf-8-sig")
        except UnicodeDecodeError: text = raw.decode("cp1252")
        lines = text.splitlines(); h = next(i for i, l in enumerate(lines) if "Breitengrad" in l)
        d = pd.read_csv(io.StringIO("\n".join(lines[h:])), sep=";", dtype=str, engine="python", on_bad_lines="skip", quotechar='"')
        c = {k: next(x for x in d.columns if k in x) for k in ("Breitengrad", "Längengrad", "Anzahl Ladepunkte", "Inbetriebnahmedatum")}
        s = pd.DataFrame({"y": pd.to_numeric(d[c["Breitengrad"]].str.replace(",", "."), errors="coerce"),
                          "x": pd.to_numeric(d[c["Längengrad"]].str.replace(",", "."), errors="coerce"),
                          "n": pd.to_numeric(d[c["Anzahl Ladepunkte"]], errors="coerce"),
                          "date": pd.to_datetime(d[c["Inbetriebnahmedatum"]], format="%d.%m.%Y", errors="coerce")}).dropna()
        s = s[s["date"] <= DE_CUTOFF]
    else:
        st = "IL" if AREAS[name]["city"] == "chicago" else "NY"
        fs = json.load(open(os.path.join(RAW, "us", f"afdc_{st}.json")))["fuel_stations"]
        s = pd.DataFrame([(q["longitude"], q["latitude"], (q["ev_level2_evse_num"] or 0) + (q["ev_dc_fast_num"] or 0)) for q in fs], columns=["x", "y", "n"])
    s = s[(s["n"] > 0)]
    s = s[points_in(geom, s["x"], s["y"])]
    raw = len(s)
    # both registers list devices; Open Charge Map (the paper's source) lists sites: merge records within about 10 m
    s = s.assign(gx=s["x"].round(4), gy=s["y"].round(4)).groupby(["gx", "gy"], sort=False).agg(x=("x", "first"), y=("y", "first"), n=("n", "sum")).reset_index(drop=True)
    k = np.cos(np.radians(nodes["y"].mean()))
    X, Y = nodes["x"].values * k, nodes["y"].values
    at = [int(np.argmin((X - x * k) ** 2 + (Y - y) ** 2)) for x, y in zip(s["x"], s["y"])]
    plan = {}
    for i, n in zip(at, s["n"].astype(int)):
        plan.setdefault(i, n)                                   # released: first station per node
    return pd.DataFrame([(nodes["id"].iloc[i], 0, n, 0) for i, n in plan.items()], columns=["id", "n7", "n22", "n50"]), raw


def main(names, quantile):
    for name in names:
        net = network(name); nodes = net["nodes"].copy(); g = polygons(name)
        grid = Grid(name); cell = grid.cell(nodes["x"], nodes["y"])
        pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(nodes["x"], nodes["y"]), crs=4326).to_crs(local_crs(name))
        dist = gpd.sjoin_nearest(pts, g.to_crs(pts.crs)[["district", "geometry"]]).groupby(level=0)["district"].first()
        stats = per_district(name)
        nodes["estate_price"] = [stats[d][0] for d in dist]; nodes["home"] = [stats[d][1] for d in dist]
        pop = population(name, grid); poi = grid.count(net["poi"]["x"], net["poi"]["y"])
        variants = {"": poi}
        if AREAS[name]["country"] == "US":
            variants["_lodes"] = jobs(name, grid)
        plan, n_raw = existing(name, nodes)
        for suffix, dest in variants.items():
            mass = POI_SHARE * dest / dest.sum() + (1 - POI_SHARE) * pop / pop.sum()
            nodes["demand"] = demand(cell, mass, quantile)
            base = os.path.join(ROOT, "data", "processed", name + suffix); os.makedirs(base, exist_ok=True)
            nodes[["id", "x", "y", "demand", "estate_price", "home"]].to_csv(os.path.join(base, "nodes.csv"), index=False)
            plan.to_csv(os.path.join(base, "existing.csv"), index=False)
            json.dump(dict(name=name + suffix, osm_date=net["date"], edges=net["edges"], quantile=quantile, stations_raw=n_raw, districts=stats,
                           paper=PAPER.get(name), poi=len(net["poi"]), population=float(pop.sum())), open(os.path.join(base, "meta.json"), "w"), indent=1)
        print(f"{name:11} nodes {len(nodes)} edges {net['edges']} stations {n_raw} -> {len(plan)} nodes | paper {PAPER.get(name)} | pop {pop.sum():.0f} poi {len(net['poi'])}", {k[:22]: tuple(round(x, 2) for x in v if x is not None) for k, v in stats.items()}, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; q = 0.98
    if "--quantile" in a:
        i = a.index("--quantile"); q = float(a[i + 1]); a = a[:i] + a[i + 2:]
    main(a or list(AREAS), q)
