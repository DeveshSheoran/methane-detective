"""Day 2: group India plumes into separate source locations.

Usage:  python 02_find_sources.py
Reads india_plumes.csv next to this script, writes india_sources.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

LINK_KM = 2.0  # plumes whose heads are closer than this are joined into one source
HERE = Path(__file__).resolve().parent


def group(df):
    df = df.copy()
    xy = np.radians(df[["plume_head_lat", "plume_head_lon"]].to_numpy())
    df["source_id"] = DBSCAN(eps=LINK_KM / 6371.0, min_samples=1, metric="haversine",
                             algorithm="ball_tree").fit_predict(xy)
    df["high"] = df["confidence"].eq("high")
    df["windy"] = df["wind_ms"] >= 2
    df["day"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    out = df.groupby("source_id").agg(
        plumes=("image_id", "size"), days=("day", "nunique"), high=("high", "sum"),
        good_fit=("good_fit", "sum"), windy=("windy", "sum"),
        lat=("plume_head_lat", "median"), lon=("plume_head_lon", "median"),
        lat_min=("plume_head_lat", "min"), lat_max=("plume_head_lat", "max"),
        lon_min=("plume_head_lon", "min"), lon_max=("plume_head_lon", "max"),
        known=("near_site", lambda s: next((x for x in s if x), "")))
    ew = (out.lon_max - out.lon_min) * np.cos(np.radians(out.lat))
    out["span_km"] = (np.hypot(out.lat_max - out.lat_min, ew) * 111.2).round(1)
    out = out.drop(columns=["lat_min", "lat_max", "lon_min", "lon_max"])
    out["map"] = [f"https://www.google.com/maps/@{a:.5f},{b:.5f},2500m/data=!3m1!1e3"
                  for a, b in zip(out.lat, out.lon)]
    return out.sort_values(["days", "plumes"], ascending=False).reset_index()


if __name__ == "__main__":
    df = pd.read_csv(HERE / "india_plumes.csv")
    df["near_site"] = df["near_site"].fillna("")

    print("Missing values:")
    print(df[["d_norm", "d_cor", "time_start", "era5_u_10m", "confidence"]].isna().sum().to_string())
    print("\nSpectral fit (d_norm should be <= 0.5, d_cor <= 0.4):")
    print(df.groupby("confidence")[["d_norm", "d_cor"]].quantile([0.25, 0.5, 0.75]).round(2).to_string())
    print("\nPasses d_norm only:", int((df.d_norm <= 0.5).sum()),
          "| d_cor only:", int((df.d_cor <= 0.4).sum()), "| both:", int(df.good_fit.sum()))

    src = group(df)
    print(f"\nPlumes: {len(df)}  ->  separate sources: {len(src)}")
    print("Sources seen on 3+ days:", int((src.days >= 3).sum()))
    print("Sources with a high-confidence plume:", int((src.high > 0).sum()))
    print("Sources wider than 5 km (may be several joined together):", int((src.span_km > 5).sum()))
    print("\nTop 25:")
    cols = ["source_id", "plumes", "days", "high", "good_fit", "windy", "lat", "lon", "span_km", "known"]
    print(src[cols].head(25).round(3).to_string(index=False))
    src.to_csv(HERE / "india_sources.csv", index=False)
    print(f"\nSaved: {HERE / 'india_sources.csv'}")
