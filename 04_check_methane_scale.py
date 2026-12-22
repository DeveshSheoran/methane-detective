"""Day 4: why are our rates about 10 times below published ones? Check the methane values.

Usage:  python 04_check_methane_scale.py --project YOUR_EE_PROJECT
Needs next to this script: plume_rates.csv (from script 03)
Writes: scale_raw.csv, scale_check.csv

Test A: Google stores two enhancements per plume, observed_enh (its map) and
        fitted_enh (from the spectrum). Their ratio shows if the map is too low.
Test B: NASA's own methane map (EMIT L2B, data to Nov 2024) summed over the same
        plume pixels, after removing the local background, against Google's map.
Test C: three Ghazipur overpasses with rates published by Zhang et al. 2025
        (10.1021/acs.est.4c14196), recomputed with NASA's map.
Nothing here changes the results of script 03.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PLUMES = "projects/climate-and-sustainability/assets/ghg/emit/mapl_emit_plumes_v1_0"
L2B = "NASA/EMIT/L2B/CH4ENH"
L2B_END = "2024-12-01"
NEAR_KM, BG_KM = 5, 15        # plume pixels up to 5 km, background up to 15 km from the head
KG = 6.86e-7                  # kg CH4 per m2 for 1 ppm m (middle of the range in script 03)
# Ghazipur EMIT rates (t/h) from the authors' notebook, github.com/zxdawn/Hyper-Landfill
PUBLISHED = {"2022-09-01 03:46:52": 3.84, "2023-10-26 05:31:30": 3.17, "2023-10-30 03:55:45": 7.72}


def fetch(p, project):
    import ee

    ee.Initialize(project=project)
    first = ee.Image(ee.ImageCollection(PLUMES).filter(
        ee.Filter.eq("system:index", p.image_id.iloc[0])).first())
    print("Google bands:", [(b["id"], b["data_type"].get("precision")) for b in first.getInfo()["bands"]])

    # the two stored values for all plumes, in one request
    chosen = ee.ImageCollection(PLUMES).filter(ee.Filter.inList("system:index", p.image_id.tolist()))
    info = ee.FeatureCollection(chosen.map(lambda i: ee.Feature(None, {
        "image_id": i.get("system:index"), "obs": i.get("observed_enh"), "fit": i.get("fitted_enh")}))).getInfo()
    props = pd.DataFrame([x["properties"] for x in info["features"]])
    print(f"  stored values read for {len(props)} plumes")

    rows, nasa = [], ee.ImageCollection(L2B)
    for n, r in enumerate(p.itertuples(), 1):
        img = ee.Image(ee.ImageCollection(PLUMES).filter(ee.Filter.eq("system:index", r.image_id)).first())
        head = ee.Geometry.Point([r.plume_head_lon, r.plume_head_lat])
        proj = img.select("plume_probability").projection()
        prob = img.select("plume_probability").unmask(0)
        goog = img.select("methane_enhancement").unmask(0).rename("google")
        area = ee.Image.pixelArea()
        inside, away = prob.gt(0.5), prob.lt(0.05)
        out = {}

        t = pd.Timestamp(r.time)
        scenes = (nasa.filterBounds(head)
                  .filterDate((t - pd.Timedelta(seconds=15)).isoformat(), (t + pd.Timedelta(seconds=15)).isoformat()))
        has_nasa = r.time < L2B_END and scenes.size().getInfo() > 0
        stats = goog.updateMask(inside).reduceRegion(
            ee.Reducer.percentile([50, 95]).combine(ee.Reducer.max(), sharedInputs=True),
            head.buffer(NEAR_KM * 1000), crs=proj, maxPixels=int(1e8))
        out["stats"] = stats
        if has_nasa:
            m = scenes.mosaic().select(0).rename("nasa")
            m = m.updateMask(m.gt(-9000))
            both = inside.And(m.mask())
            out["sums"] = (ee.Image.cat([goog.multiply(area).rename("g"), m.multiply(area).rename("m"),
                                         area.rename("a")]).updateMask(both)
                           .reduceRegion(ee.Reducer.sum(), head.buffer(NEAR_KM * 1000), crs=proj, maxPixels=int(1e8)))
            out["back"] = m.updateMask(away).reduceRegion(
                ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True).combine(
                    ee.Reducer.count(), sharedInputs=True),
                head.buffer(BG_KM * 1000), crs=proj, maxPixels=int(1e8))
        flat = {"image_id": r.image_id}
        for k, v in ee.Dictionary(out).getInfo().items():
            flat.update({f"{k}_{a}": b for a, b in v.items()})
        rows.append(flat)
        if n % 10 == 0 or n == len(p):
            print(f"  read {n} / {len(p)}")
    return pd.DataFrame(rows).merge(props, on="image_id", how="left")


def show(name, x):
    x = x[np.isfinite(x)]
    if len(x):
        print(f"{name}: n {len(x)}, median {x.median():.2f}, middle half {x.quantile(.25):.2f} to {x.quantile(.75):.2f}")
    else:
        print(f"{name}: no values")


def report(p, raw):
    d = p.merge(raw, on="image_id", how="left")
    for c in ("obs", "fit", "stats_google_p50", "stats_google_p95", "stats_google_max",
              "sums_g", "sums_m", "sums_a", "back_nasa_mean", "back_nasa_stdDev", "back_nasa_count"):
        if c not in d:
            d[c] = np.nan
    print("\nGoogle map inside plumes, ppm m, median over plumes: "
          f"p50 {d.stats_google_p50.median():.0f}, p95 {d.stats_google_p95.median():.0f}, max {d.stats_google_max.median():.0f}")

    print("\nTest A. Google's two stored values (1 means the map is fine)")
    print(f"observed_enh median {d.obs.median():.0f}, fitted_enh median {d.fit.median():.0f}")
    d["fit_over_obs"] = d.fit / d.obs.where(d.obs > 0)
    show("fitted / observed, all", d.fit_over_obs)
    show("fitted / observed, good spectral fit", d.fit_over_obs[d.good_fit.astype(bool)])

    print("\nTest B. NASA map over Google map, same pixels (1 means they agree)")
    d["g_kg"] = d.sums_g * KG
    d["m_kg"] = (d.sums_m - d.back_nasa_mean * d.sums_a) * KG
    d["m_sd"] = d.back_nasa_stdDev * np.sqrt(d.sums_a * 3600) * KG   # random pixel noise only
    b = d[d.g_kg > 0]
    d["nasa_over_google"] = b.m_kg / b.g_kg
    show("all plumes", d.nasa_over_google)
    clear = (d.m_kg > 3 * d.m_sd) & d.nasa_over_google.notna()
    show("NASA mass above 3 x noise (biased high)", d.nasa_over_google[clear])
    if len(b):
        print(f"total mass, all plumes together: NASA {b.m_kg.sum():.0f} kg, Google {b.g_kg.sum():.0f} kg, "
              f"ratio {b.m_kg.sum() / b.g_kg.sum():.2f}")

    print("\nTest C. Ghazipur, published rate against ours (t/h)")
    g = d[(d.source_id == 10) & d.time.isin(PUBLISHED)].copy()
    g["published"] = g.time.map(PUBLISHED)
    k = (0.45 * g.wind_ms + 0.67) / np.sqrt(g.sums_a) * 3.6           # EMIT landfill wind formula, Zhang et al. 2025
    g["with_google"], g["with_nasa"] = k * g.g_kg, k * g.m_kg
    print(g[["time", "wind_ms", "g_kg", "m_kg", "m_sd", "published", "with_google", "with_nasa"]]
          .round(2).to_string(index=False))
    d.to_csv(HERE / "scale_check.csv", index=False)
    print("\nSaved: scale_raw.csv, scale_check.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--refresh", action="store_true", help="download again")
    args = ap.parse_args()

    p = pd.read_csv(HERE / "plume_rates.csv")
    # one plume has no date; its time is in the image name
    p["time"] = pd.to_datetime(p.image_id.str.extract(r"_(\d{8}T\d{6})_")[0]).dt.strftime("%Y-%m-%d %H:%M:%S")
    p = p[["image_id", "source_id", "label", "guess_place", "time", "plume_head_lat", "plume_head_lon",
           "wind_ms", "good_fit"]].sort_values("time").reset_index(drop=True)
    print(f"Plumes: {len(p)}, inside NASA map dates: {(p.time < L2B_END).sum()}")
    f = HERE / "scale_raw.csv"
    raw = pd.read_csv(f) if f.exists() and not args.refresh else pd.DataFrame()
    if len(raw) < len(p):
        raw = fetch(p, args.project)
        raw.to_csv(f, index=False)
    report(p, raw)
