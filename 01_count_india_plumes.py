"""Day 1: list MAPL-EMIT methane plumes over India and count them.

Usage:
  python 01_count_india_plumes.py --project YOUR_EE_PROJECT --shp /path/to/india_states.shp

Without --shp the count is for a lat-lon box, so it also includes
plumes from neighbouring countries.
Output: india_plumes.csv, saved next to this script.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = [
    "projects/climate-and-sustainability/assets/ghg/emit/mapl_emit_plumes_v1_0",  # current
    "projects/nature-trace/assets/ghg/emit/mapl_emit_plumes_v1_0",  # older copy
]
BOX = [67.0, 6.0, 98.0, 38.0]  # west, south, east, north
PROPS = [
    "plume_head_lat", "plume_head_lon", "time_start", "confidence",
    "d_norm", "d_cor", "cluster_size", "temporal_cluster_index",
    "era5_u_10m", "era5_v_10m", "plume_len_max", "ee_asset_id",
]
# Approximate centres, only for a first look. Verify before using in results.
SITES = {
    "Ghazipur": (28.624, 77.327),
    "Okhla": (28.512, 77.283),
    "Bhalswa": (28.741, 77.158),
    "Pirana (Ahmedabad)": (22.983, 72.566),
    "Kanjurmarg (Mumbai)": (19.123, 72.954),
}
NEAR_KM = 5.0
CHUNK = 500


def fetch(project):
    import ee

    try:
        ee.Initialize(project=project)
    except Exception as err:
        raise SystemExit(f"Earth Engine did not start: {err}\n"
                         "Run 'earthengine authenticate' and check the project ID.")

    box = ee.Geometry.Rectangle(BOX, None, False)
    errors = []
    for asset in ASSETS:
        try:
            images = ee.ImageCollection(asset).filterBounds(box)
            n = images.size().getInfo()
            break
        except Exception as err:
            errors.append(f"{asset}: {err}")
    else:
        raise SystemExit("Could not open the plume collection:\n" + "\n".join(errors))
    print(f"Asset: {asset}\nImages touching the box: {n}")

    def to_feature(img):
        img = ee.Image(img)
        feat = ee.Feature(ee.Feature(None).copyProperties(img, PROPS))
        return feat.set("image_id", img.get("system:index"))

    rows = []
    for start in range(0, n, CHUNK):
        part = ee.FeatureCollection(images.toList(CHUNK, start).map(to_feature)).getInfo()
        rows += [f["properties"] for f in part["features"]]
        print(f"  read {len(rows)} / {n}")
    return pd.DataFrame(rows).reindex(columns=["image_id"] + PROPS)


def km(lat, lon, lat0, lon0):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def clean(df, shp=None):
    df = df.dropna(subset=["plume_head_lat", "plume_head_lon"]).copy()
    w, s, e, n = BOX
    df = df[df.plume_head_lon.between(w, e) & df.plume_head_lat.between(s, n)]
    df["date"] = pd.to_datetime(df["time_start"], unit="ms", errors="coerce")
    df["wind_ms"] = np.hypot(df["era5_u_10m"], df["era5_v_10m"])
    df["good_fit"] = (df["d_norm"] <= 0.5) & (df["d_cor"] <= 0.4)  # catalogue guidance

    if shp:
        import geopandas as gpd

        states = gpd.read_file(shp)
        x0, y0, x1, y1 = states.total_bounds
        print(f"Shapefile extent: x {x0:.2f} to {x1:.2f}, y {y0:.2f} to {y1:.2f}")
        in_degrees = 60 < x0 < x1 < 105 and 0 < y0 < y1 < 45
        if not in_degrees:  # projected coordinates: a known CRS is needed
            if states.crs is None:
                raise SystemExit("The shapefile is not in degrees and its CRS is unknown. "
                                 "Send me the extent printed above.")
            states = states.to_crs(4326)
        # Coordinates already in degrees are used as they are, so PROJ is not needed.
        points = gpd.GeoDataFrame(
            df, geometry=gpd.points_from_xy(df.plume_head_lon, df.plume_head_lat), crs=states.crs)
        hit = gpd.sjoin(points, states[["geometry"]], predicate="within", how="inner")
        df = df.loc[hit.index.unique()].copy()

    df["near_site"] = ""
    for name, (lat0, lon0) in SITES.items():
        df.loc[km(df.plume_head_lat, df.plume_head_lon, lat0, lon0) <= NEAR_KM, "near_site"] = name
    return df.reset_index(drop=True)


def report(df, area):
    print(f"\nPlumes in {area}: {len(df)}")
    if df.empty:
        return
    print("\nBy confidence and spectral fit:")
    print(pd.crosstab(df["confidence"].fillna("missing"), df["good_fit"]))
    print("\nBy year:")
    print(df["date"].dt.year.value_counts().sort_index().to_string())
    print(f"\nWithin {NEAR_KM:g} km of known landfills:")
    near = df.loc[df.near_site != "", "near_site"].value_counts()
    print("none" if near.empty else near.to_string())
    print(f"\nWind below 2 m/s (emission rate will be weak): {(df.wind_ms < 2).sum()}")
    usable = (df["confidence"].eq("high") | df["good_fit"]).sum()
    print(f"High confidence OR good fit: {usable}  (day-2 decision line: 50)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="Earth Engine cloud project ID")
    ap.add_argument("--shp", help="Indian states shapefile")
    ap.add_argument("--refresh", action="store_true", help="download again, ignore the saved raw file")
    args = ap.parse_args()
    if args.shp and not Path(args.shp).expanduser().exists():
        raise SystemExit(f"Shapefile not found: {args.shp}")

    shp = str(Path(args.shp).expanduser()) if args.shp else None
    here = Path(__file__).resolve().parent
    raw_file = here / "plumes_raw.csv"
    if raw_file.exists() and not args.refresh:
        raw = pd.read_csv(raw_file)
        print(f"Using saved download: {raw_file} ({len(raw)} rows)")
    else:
        raw = fetch(args.project)
        raw.to_csv(raw_file, index=False)
    plumes = clean(raw, shp)
    report(plumes, "India (your shapefile)" if shp else "the box, neighbours included")
    out = here / "india_plumes.csv"
    plumes.to_csv(out, index=False)
    print(f"\nSaved: {out}")
