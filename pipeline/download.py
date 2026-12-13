"""Download every raw input into data/raw/, where the pipeline expects it.   python -m pipeline.download [--only pbf de us] [--force] [--list]

About 1.8 GB in total. Files that are already present (and pass their check) are skipped, so the command can be re-run after an interruption.

  pbf   Geofabrik OpenStreetMap extracts at fixed dates (roads, points of interest): Niedersachsen and Sachsen as of 2022-01-01,
        Illinois and New York as of 2026-01-01
  de    Bundesnetzagentur charging-station register (snapshot of 2026-11-12) and three Zensus 2022 100 m grids (population, net rent,
        residential buildings by type)
  us    Chicago community areas, New York community districts and 2020 neighbourhood tabulation areas, 2023 census tract boundaries,
        ACS 2019-2023 5-year tables B01003 / B25024 / B25058, LODES 8 workplace jobs (2022) and block crosswalks, and AFDC public
        charging stations

Two sources are live and may have moved on since the study:
  * AFDC is a current snapshot, so the US existing stations can differ slightly from the study's (downloaded Nov 2026). It uses the
    NREL developer API; set NREL_API_KEY to your own key, or the rate-limited DEMO_KEY is used.
  * The Bundesnetzagentur keeps only recent register snapshots. If the dated file is gone, download the current register (CSV) from
    https://www.bundesnetzagentur.de/ladesaeulenregister and save it as data/raw/bnetza/Ladesaeulenregister_2026-11-12.csv; the
    pipeline keeps only stations in service by 2021-12-31, so a newer register gives nearly the same set.

Data licences: OpenStreetMap (ODbL), Bundesnetzagentur (CC BY 4.0), Zensus 2022 (Datenlizenz Deutschland), US federal and city data
(public domain / open data terms of each portal).
"""
import argparse
import gzip
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
AGENT = "charger-placement-data-download/1.0"
NREL_KEY = os.environ.get("NREL_API_KEY", "DEMO_KEY")


def _pbf(path):
    with open(path, "rb") as f:
        return b"OSMHeader" in f.read(64)


def _zip(path):
    return zipfile.is_zipfile(path)


def _gzip(path):
    with gzip.open(path, "rb") as f:
        return len(f.read(1024)) > 0


def _json(key=None):
    def check(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return bool(d.get(key)) if key else True
    return check


def _text(path):
    with open(path, "rb") as f:
        head = f.read(4096)
    return len(head) > 100 and b"<html" not in head.lower()


GEOFABRIK = "https://download.geofabrik.de"
ZENSUS = "https://www.destatis.de/static/DE/zensus/gitterdaten"
ACS = "https://www2.census.gov/programs-surveys/acs/summary_file/2023/table-based-SF/data/5YRData"
LODES = "https://lehd.ces.census.gov/data/lodes/LODES8"
AFDC = "api/alt-fuel-stations/v1.json?api_key={key}&fuel_type=ELEC&access=public&status=E&state={st}&limit=all"

# (group, path under data/raw, candidate URLs in order, check)
SOURCES = [
    ("pbf", "pbf/niedersachsen-220101.osm.pbf", [f"{GEOFABRIK}/europe/germany/niedersachsen-220101.osm.pbf"], _pbf),
    ("pbf", "pbf/sachsen-220101.osm.pbf", [f"{GEOFABRIK}/europe/germany/sachsen-220101.osm.pbf"], _pbf),
    ("pbf", "pbf/illinois-260101.osm.pbf", [f"{GEOFABRIK}/north-america/us/illinois-260101.osm.pbf"], _pbf),
    ("pbf", "pbf/new-york-260101.osm.pbf", [f"{GEOFABRIK}/north-america/us/new-york-260101.osm.pbf"], _pbf),

    ("de", "bnetza/Ladesaeulenregister_2026-11-12.csv",
     ["https://data.bundesnetzagentur.de/Bundesnetzagentur/DE/Fachthemen/ElektrizitaetundGas/E-Mobilitaet/Ladesaeulenregister_BNetzA_2026-11-12.csv"], _text),
    ("de", "zensus/Zensus2022_Bevoelkerungszahl.zip", [f"{ZENSUS}/Zensus2022_Bevoelkerungszahl.zip"], _zip),
    ("de", "zensus/Zensus2022_Durchschn_Nettokaltmiete.zip", [f"{ZENSUS}/Zensus2022_Durchschn_Nettokaltmiete.zip"], _zip),
    ("de", "zensus/Gebaeude_mit_Wohnraum_nach_Gebaeudetyp_Groesse.zip", [f"{ZENSUS}/Gebaeude_mit_Wohnraum_nach_Gebaeudetyp_Groesse.zip"], _zip),

    ("us", "us/chi_ca.geojson", ["https://data.cityofchicago.org/resource/igwz-8jzy.geojson?$limit=100"], _json("features")),
    ("us", "us/ny_cd.geojson", ["https://data.cityofnewyork.us/resource/5crt-au7u.geojson?$limit=100"], _json("features")),
    ("us", "us/ny_nta.geojson", ["https://services5.arcgis.com/GfwWNkhOj9bNBqoJ/arcgis/rest/services/NYC_Neighborhood_Tabulation_Areas_2020/"
                                 "FeatureServer/0/query?where=1=1&outFields=*&outSR=4326&f=geojson"], _json("features")),
    ("us", "us/tract_17.zip", ["https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_17_tract_500k.zip"], _zip),
    ("us", "us/tract_36.zip", ["https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_36_tract_500k.zip"], _zip),
    ("us", "us/acs_b01003.dat", [f"{ACS}/acsdt5y2023-b01003.dat"], _text),
    ("us", "us/acs_b25024.dat", [f"{ACS}/acsdt5y2023-b25024.dat"], _text),
    ("us", "us/acs_b25058.dat", [f"{ACS}/acsdt5y2023-b25058.dat"], _text),
    ("us", "us/lodes_il_wac.csv.gz", [f"{LODES}/il/wac/il_wac_S000_JT00_2022.csv.gz"], _gzip),
    ("us", "us/lodes_il_xwalk.csv.gz", [f"{LODES}/il/il_xwalk.csv.gz"], _gzip),
    ("us", "us/lodes_ny_wac.csv.gz", [f"{LODES}/ny/wac/ny_wac_S000_JT00_2022.csv.gz"], _gzip),
    ("us", "us/lodes_ny_xwalk.csv.gz", [f"{LODES}/ny/ny_xwalk.csv.gz"], _gzip),
    ("us", "us/afdc_IL.json", [f"https://{h}/" + AFDC.format(key=NREL_KEY, st="IL") for h in ("developer.nlr.gov", "developer.nrel.gov")],
     _json("fuel_stations")),
    ("us", "us/afdc_NY.json", [f"https://{h}/" + AFDC.format(key=NREL_KEY, st="NY") for h in ("developer.nlr.gov", "developer.nrel.gov")],
     _json("fuel_stations")),
]


def _ok(path, check):
    try:
        return os.path.getsize(path) > 0 and check(path)
    except Exception:
        return False


def fetch(url, dest, tries=4):
    """stream url to dest via a .part file; retries with backoff"""
    part = dest + ".part"
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, last = 0, time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total > (50 << 20) and time.time() - last > 10:
                        print(f"    {done / total:5.1%} of {total / 1e6:.0f} MB", flush=True)
                        last = time.time()
            os.replace(part, dest)
            return
        except (urllib.error.URLError, OSError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404, 410):
                raise
            wait = 10 * 2 ** k
            print(f"    {type(e).__name__}: {str(e)[:120]}; retrying in {wait} s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"gave up on {url}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=["pbf", "de", "us"], help="download only these groups")
    ap.add_argument("--force", action="store_true", help="download again even if the file is present")
    ap.add_argument("--list", action="store_true", help="show what is present and what is missing")
    a = ap.parse_args(argv)
    todo = [s for s in SOURCES if not a.only or s[0] in a.only]
    failed = []
    for group, rel, urls, check in todo:
        dest = os.path.join(RAW, rel)
        present = _ok(dest, check)
        if a.list:
            print(f"{'ok     ' if present else 'missing'} {rel}")
            continue
        if present and not a.force:
            print(f"have  {rel}")
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f"get   {rel}", flush=True)
        for url in urls:
            try:
                fetch(url, dest)
                if _ok(dest, check):
                    print(f"      {os.path.getsize(dest) / 1e6:.1f} MB")
                    break
                print("      the download failed its check (wrong format); trying the next source")
                os.remove(dest)
            except Exception as e:
                print(f"      {type(e).__name__}: {str(e)[:160]}")
        else:
            failed.append(rel)
    if a.list:
        return 0
    if failed:
        print("\nNot downloaded:", *failed, sep="\n  ")
        if any("bnetza" in f for f in failed):
            print("The dated Bundesnetzagentur register may have been withdrawn; see the note at the top of pipeline/download.py.")
        if any("afdc" in f for f in failed):
            print("AFDC needs an API key: set NREL_API_KEY (free at https://developer.nrel.gov/signup/) and run again.")
        return 1
    print("\nAll raw inputs are in data/raw.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
