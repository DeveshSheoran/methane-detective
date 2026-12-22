"""Day 5: worldwide plumes with a known source type, for training the classifier.

Usage:  python 06_training_labels.py
Needs next to this script: india_plumes.csv, label_sheet_39_sources.csv, plume_rates.csv, nasa_india.csv
Writes: cm_plumes.csv (all plumes), cm_sites.csv (sites for training), cm_india.csv, label_check.csv

Data: Carbon Mapper (carbonmapper.org), public for non-commercial use, no login.
Source type is their IPCC sector: 6A landfill, 1B2 oil and gas, 1B1a coal, 6B wastewater.
"""
import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

HERE = Path(__file__).resolve().parent
API = "https://api.carbonmapper.org/api/v1/catalog/plumes/annotated"
SHP = "/home/spt/Documents/Devesh/Thesis/Data/Indian_states/Indian_States.shp"
PAGE = 1000
SITE_KM = 0.5    # world plumes this close, of one type, are one site
MATCH_KM = 3     # a Carbon Mapper plume belongs to one of our sources if this close
TIME_S = 60      # same overpass
TYPES = {"6A": "landfill", "1B2": "oil_gas", "1B1a": "coal", "6B": "sewage",
         "4B": "livestock", "1A1": "power", "1A2": "industry"}
PUBLISHED = {"2022-09-01 03:46": 3.84, "2023-10-26 05:31": 3.17, "2023-10-30 03:55": 7.72}  # Zhang et al. 2025


def km(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    h = np.sin((a - c) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((b - d) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "python-urllib"})
    for wait in (5, 20, 60, None):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as err:
            if wait is None or (err.code < 500 and err.code != 429):
                raise SystemExit(f"Carbon Mapper refused the request: {err.code} {err.read()[:300]}")
        except (urllib.error.URLError, TimeoutError) as err:
            if wait is None:
                raise SystemExit(f"Carbon Mapper could not be reached: {err}")
        print(f"  waiting {wait} s and trying again")
        time.sleep(wait)


def download():
    rows, offset = [], 0
    while True:
        page = get({"plume_gas": "CH4", "limit": PAGE, "offset": offset, "sort": "desc"})
        items = page.get("items", [])
        if offset == 0:
            print("Plumes listed:", page.get("total_count", page.get("bbox_count")))
        for x in items:
            xy = (x.get("geometry_json") or {}).get("coordinates") or [None, None]
            hide = bool(x.get("hide_emission"))
            rows.append(dict(plume_id=x.get("plume_id"), time=x.get("scene_timestamp"), lat=xy[1], lon=xy[0],
                             instrument=x.get("instrument"), sector=x.get("sector"), status=x.get("status"),
                             gas=x.get("gas"), q_kg_h=None if hide else x.get("emission_auto"),
                             q_err_kg_h=None if hide else x.get("emission_uncertainty_auto"),
                             wind=x.get("wind_speed_avg_auto")))
        offset += len(items)
        print(f"  read {offset}")
        if len(items) < PAGE:
            return pd.DataFrame(rows)
        time.sleep(1)


def group(d, eps_km):
    return DBSCAN(eps=eps_km / 6371, min_samples=1, metric="haversine", algorithm="ball_tree").fit_predict(
        np.radians(d[["lat", "lon"]].to_numpy()))


def in_india(d, shp):
    import geopandas as gpd

    c = d[d.lon.between(67, 98) & d.lat.between(6, 38)]
    states = gpd.read_file(shp)
    x0, y0, x1, y1 = states.total_bounds
    if not (60 < x0 < x1 < 105 and 0 < y0 < y1 < 45):
        raise SystemExit("Shapefile is not in degrees. Send me this message.")
    pts = gpd.GeoDataFrame(c, geometry=gpd.points_from_xy(c.lon, c.lat), crs=states.crs)
    return d.index.isin(gpd.sjoin(pts, states[["geometry"]], predicate="within").index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shp", default=SHP)
    ap.add_argument("--refresh", action="store_true", help="download again")
    args = ap.parse_args()

    f = HERE / "cm_plumes.csv"
    if args.refresh or not f.exists():
        download().to_csv(f, index=False)
    d = pd.read_csv(f, keep_default_na=True, dtype={"sector": str})
    d = d[d.status.isna() | d.status.eq("published")].dropna(subset=["lat", "lon"]).drop_duplicates("plume_id")
    d = d.reset_index(drop=True)
    d["time"] = pd.to_datetime(d.time.astype(str).str[:19], format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    d["type"] = d.sector.map(TYPES).fillna("unknown")
    d.loc[~(d.q_kg_h > 0), ["q_kg_h", "q_err_kg_h"]] = np.nan
    d["india"] = in_india(d, args.shp)
    print(f"Usable plumes: {len(d)}, dates {d.time.min():%Y-%m-%d} to {d.time.max():%Y-%m-%d}")
    print("\nBy type and instrument:")
    print(pd.crosstab(d.type, d.instrument.fillna("?")).to_string())

    # training sites: outside India, one row per site
    d["region"] = np.where(d.lon.between(-170, -50) & d.lat.between(24, 72), "US and Canada", "rest of world")
    d.loc[d.india, "region"] = "India"
    parts = []
    for t, g in d[d.type != "unknown"].groupby("type"):
        g = g.assign(site=group(g, SITE_KM))
        s = g.groupby("site").agg(lat=("lat", "median"), lon=("lon", "median"), plumes=("plume_id", "size"),
                                  days=("time", lambda x: x.dt.date.nunique()), region=("region", "first"),
                                  emit=("instrument", lambda x: x.eq("emi").sum())).reset_index(drop=True)
        parts.append(s.assign(type=t))
    sites = pd.concat(parts, ignore_index=True)
    sites.to_csv(HERE / "cm_sites.csv", index=False)
    print(f"\nSites ({SITE_KM} km groups) by type and region:")
    print(pd.crosstab(sites.type, sites.region).to_string())
    print("Sites seen by EMIT:")
    print(pd.crosstab(sites[sites.emit > 0].type, sites[sites.emit > 0].region).to_string())

    # India: independent check of our labels
    n = d[d.india].copy()
    n.to_csv(HERE / "cm_india.csv", index=False)
    print(f"\nCarbon Mapper plumes in India: {len(n)}, with a rate: {n.q_kg_h.notna().sum()}")
    p = pd.read_csv(HERE / "india_plumes.csv")
    p["source_id"] = group(p.rename(columns={"plume_head_lat": "lat", "plume_head_lon": "lon"}), 2)  # as script 02
    p["time"] = pd.to_datetime(p.image_id.str.extract(r"_(\d{8}T\d{6})_")[0], format="%Y%m%dT%H%M%S")
    s = pd.read_csv(HERE / "label_sheet_39_sources.csv").set_index("source_id")
    label = s.your_label.astype(str).str.split(",").str[0].str.strip()
    lab = p[p.source_id.isin(s.index)].reset_index(drop=True)
    sid, same = [], []
    for r in n.itertuples():
        dist = km(r.lat, r.lon, lab.plume_head_lat.to_numpy(), lab.plume_head_lon.to_numpy())
        j = int(dist.argmin())
        sid.append(lab.source_id[j] if dist[j] <= MATCH_KM else -1)
        ok = (dist <= MATCH_KM) & ((lab.time - r.time).abs().dt.total_seconds().to_numpy() <= TIME_S)
        same.append(lab.image_id[int(np.where(ok, dist, np.inf).argmin())] if ok.any() else None)
    n["source_id"], n["image_id"] = sid, same
    rows = []
    for i, g in n[n.source_id >= 0].groupby("source_id"):
        known = g.type[g.type != "unknown"]
        rows.append(dict(source_id=i, place=s.guess_place[i], yours=label[i],
                         carbon_mapper=known.mode()[0] if len(known) else "unknown", plumes=len(g),
                         rate_t_h=g.q_kg_h.median() / 1000))
    c = pd.DataFrame(rows, columns=["source_id", "place", "yours", "carbon_mapper", "plumes", "rate_t_h"])
    c["agree"] = np.where(c.carbon_mapper.eq("unknown") | c.yours.eq("unclear"), "-",
                          np.where(c.yours == c.carbon_mapper, "yes", "NO"))
    c.to_csv(HERE / "label_check.csv", index=False)
    print(f"Your 39 sources also seen by Carbon Mapper: {len(c)}, agree {(c.agree == 'yes').sum()}, "
          f"disagree {(c.agree == 'NO').sum()}, cannot tell {(c.agree == '-').sum()}")
    print(c.round(2).to_string(index=False))

    # same image, different methods
    nasa = pd.read_csv(HERE / "nasa_india.csv").dropna(subset=["image_id"]).set_index("image_id").nasa_t_h
    ours = pd.read_csv(HERE / "plume_rates.csv").set_index("image_id")
    m = n[n.image_id.notna() & n.q_kg_h.notna()].copy()
    m["carbon_mapper"], m["cm_err"], m["cm_wind"] = m.q_kg_h / 1000, m.q_err_kg_h / 1000, m.wind
    m["google_map"], m["our_wind"] = m.image_id.map(ours.q_t_h), m.image_id.map(ours.wind_ms)
    m["nasa"] = m.image_id.map(nasa[~nasa.index.duplicated()])
    m["zhang"] = np.where(m.source_id.eq(10), m.time.dt.strftime("%Y-%m-%d %H:%M").map(PUBLISHED), np.nan)
    print(f"\nSame image, rates in t/h ({len(m)} plumes):")
    if len(m):
        x = m.carbon_mapper / m.google_map
        print(f"Carbon Mapper / script 03: median {x.median():.1f}, middle half {x.quantile(.25):.1f} to {x.quantile(.75):.1f}")
        print(m.sort_values(["source_id", "time"])[["source_id", "time", "carbon_mapper", "cm_err", "nasa", "zhang",
              "google_map", "cm_wind", "our_wind"]].round(2).to_string(index=False))
    print("\nSaved: cm_plumes.csv, cm_sites.csv, cm_india.csv, label_check.csv")
