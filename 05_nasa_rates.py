"""Day 4: NASA's own emission rates for the same Indian sources.

Usage:  python 05_nasa_rates.py
Needs next to this script: india_plumes.csv, label_sheet_39_sources.csv, plume_rates.csv
Writes: nasa_plumes.json, nasa_india.csv, nasa_vs_ours.csv

NASA/JPL lists every reviewed EMIT methane plume, with an emission rate for the
plumes that look like one single point source (EMITL2BCH4PLM V002,
10.5067/EMIT/EMITL2BCH4PLM.002). Other plumes have no rate ("NA").
"""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

HERE = Path(__file__).resolve().parent
URL = ("https://earth.jpl.nasa.gov/emit-mmgis-lb/Missions/EMIT/Layers/coverage/"
       "combined_plume_metadata.json")
SHP = "/home/spt/Documents/Devesh/Thesis/Data/Indian_states/Indian_States.shp"
SITE_KM = 3      # a NASA plume belongs to one of our sources if its peak is this close
TIME_S = 60      # same overpass if the times differ by less than this
KEYS = {"Plume ID": "nasa_id", "UTC Time Observed": "time",
        "Latitude of max concentration": "lat", "Longitude of max concentration": "lon",
        "Max Plume Concentration (ppm m)": "peak_ppm_m", "Wind Speed (m/s)": "nasa_wind",
        "Emissions Rate Estimate (kg/hr)": "q_kg_h",
        "Emissions Rate Estimate Uncertainty (kg/hr)": "q_err_kg_h", "Fetch Length (m)": "fetch_m"}
# Ghazipur EMIT rates (t/h), Zhang et al. 2025, from github.com/zxdawn/Hyper-Landfill
PUBLISHED = {"2022-09-01 03:46": 3.84, "2023-10-26 05:31": 3.17, "2023-10-30 03:55": 7.72}


def km(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    h = np.sin((a - c) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((b - d) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def load_nasa(refresh):
    f = HERE / "nasa_plumes.json"
    if refresh or not f.exists():
        print("Downloading NASA plume list ...")
        req = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=600) as r:
            data = r.read()
        json.loads(data)          # keep only a complete file
        f.write_bytes(data)
    feats = json.loads(f.read_text())["features"]
    d = pd.DataFrame([x["properties"] for x in feats])
    print(f"NASA file: {len(d)} entries, {f.stat().st_size / 1e6:.1f} MB")
    print("Fields:", ", ".join(c for c in d.columns if c != "style"))
    d = d.reindex(columns=list(KEYS)).rename(columns=KEYS)
    d = d.drop_duplicates("nasa_id")   # each plume is stored as a point and as an outline
    d["time"] = pd.to_datetime(d.time.astype(str).str[:19].str.replace(" ", "T"),
                               format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    if d.time.isna().any():
        print("Plumes with unreadable time:", d.time.isna().sum())
    for c in ("lat", "lon", "peak_ppm_m", "nasa_wind", "q_kg_h", "q_err_kg_h", "fetch_m"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d.loc[d.q_kg_h <= 0, "q_kg_h"] = np.nan
    print(f"Plumes in the world: {len(d)}, with a rate: {d.q_kg_h.notna().sum()}, "
          f"dates {d.time.min():%Y-%m-%d} to {d.time.max():%Y-%m-%d}")
    return d


def in_india(d, shp):
    import geopandas as gpd

    d = d[d.lon.between(67, 98) & d.lat.between(6, 38)]
    states = gpd.read_file(shp)
    x0, y0, x1, y1 = states.total_bounds
    if not (60 < x0 < x1 < 105 and 0 < y0 < y1 < 45):
        raise SystemExit("Shapefile is not in degrees. Send me this message.")
    pts = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.lon, d.lat), crs=states.crs)
    hit = gpd.sjoin(pts, states[["geometry"]], predicate="within")
    return d.loc[hit.index.unique()].reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shp", default=SHP)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    n = in_india(load_nasa(args.refresh), args.shp)
    print(f"\nNASA plumes in India: {len(n)}, with a rate: {n.q_kg_h.notna().sum()}")
    print("By year:", n.time.dt.year.value_counts().sort_index().to_dict())

    p = pd.read_csv(HERE / "india_plumes.csv")
    p["source_id"] = DBSCAN(eps=2 / 6371, min_samples=1, metric="haversine", algorithm="ball_tree").fit_predict(
        np.radians(p[["plume_head_lat", "plume_head_lon"]].to_numpy()))   # same as script 02
    p["time"] = pd.to_datetime(p.image_id.str.extract(r"_(\d{8}T\d{6})_")[0], format="%Y%m%dT%H%M%S")
    s = pd.read_csv(HERE / "label_sheet_39_sources.csv").set_index("source_id")
    label = s.your_label.astype(str).str.split(",").str[0].str.strip()
    ours = pd.read_csv(HERE / "plume_rates.csv").set_index("image_id").q_t_h

    # nearest of our plume heads, and the same-overpass plume if there is one
    rows = []
    for r in n.itertuples():
        dist = km(r.lat, r.lon, p.plume_head_lat.to_numpy(), p.plume_head_lon.to_numpy())
        j = int(dist.argmin())
        near = dist <= SITE_KM
        same = near & ((p.time - r.time).abs().dt.total_seconds().to_numpy() <= TIME_S)
        k = int(np.where(same, dist, np.inf).argmin()) if same.any() else None
        rows.append((p.source_id[j] if near[j] else -1, p.image_id[k] if same.any() else None))
    n[["source_id", "image_id"]] = pd.DataFrame(rows, index=n.index)
    n["label"] = n.source_id.map(label)
    n["place"] = n.source_id.map(s.guess_place)
    n["nasa_t_h"], n["nasa_err_t_h"] = n.q_kg_h / 1000, n.q_err_kg_h / 1000
    n["ours_t_h"] = n.image_id.map(ours)
    n.drop(columns=["q_kg_h", "q_err_kg_h"]).to_csv(HERE / "nasa_india.csv", index=False)
    print(f"Near one of our 419 sources: {(n.source_id >= 0).sum()}, near a labelled source: {n.label.notna().sum()}, "
          f"same overpass as a Google plume: {n.image_id.notna().sum()}")

    lab = n[n.label.notna()]
    print("\nNASA plumes at labelled sources, by type (all / with a rate):")
    print(lab.groupby("label").agg(plumes=("nasa_id", "size"), with_rate=("nasa_t_h", "count"),
                                   sources=("source_id", "nunique"), median_t_h=("nasa_t_h", "median")).round(2).to_string())
    q = lab[lab.nasa_t_h.notna()]
    if len(q):
        print("\nSources with a NASA rate (t/h):")
        print(q.groupby(["source_id", "label", "place"]).nasa_t_h.agg(["count", "median", "min", "max"])
              .round(2).sort_values("median", ascending=False).to_string())

    both = n[n.nasa_t_h.notna() & n.ours_t_h.notna()].copy()
    both["nasa_over_ours"] = both.nasa_t_h / both.ours_t_h
    both.to_csv(HERE / "nasa_vs_ours.csv", index=False)
    print(f"\nSame overpass, both have a rate: {len(both)}")
    if len(both):
        x = both.nasa_over_ours
        print(f"NASA / script 03: median {x.median():.1f}, middle half {x.quantile(.25):.1f} to {x.quantile(.75):.1f}")

    print("\nGhazipur in NASA's list (t/h):")
    g = n[n.source_id == 10][["time", "nasa_t_h", "nasa_err_t_h", "nasa_wind", "fetch_m", "ours_t_h"]].sort_values("time").copy()
    g["published"] = g.time.dt.strftime("%Y-%m-%d %H:%M").map(PUBLISHED)
    print(g.round(2).to_string(index=False) if len(g) else "none")
    print("\nSaved: nasa_plumes.json, nasa_india.csv, nasa_vs_ours.csv")
