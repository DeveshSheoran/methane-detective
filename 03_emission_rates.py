"""Day 3: emission rate (t/h) with uncertainty for the labelled India sources.

Usage:  python 03_emission_rates.py --project YOUR_EE_PROJECT
Needs next to this script: india_plumes.csv, label_sheet_39_sources.csv
Writes: ime_raw.csv, plume_rates.csv, site_rates.csv

Method (IME): Q = U_eff * IME / L, L = sqrt(plume area)      Varon et al. 2018, AMT, Eq. 7-11
              U_eff = a1 * ln(U10) + 0.6, a1 = 0.9 to 1.1     Varon et al. 2018, AMT, Eq. 12
Limits: this U_eff was fitted for point sources and pixels up to 50 m. EMIT pixels are
60 m and landfills are area sources, so treat landfill rates as provisional.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

HERE = Path(__file__).resolve().parent
ASSET = "projects/climate-and-sustainability/assets/ghg/emit/mapl_emit_plumes_v1_0"
THRESHOLDS = [0.4, 0.5, 0.6]  # catalogue example uses 0.5; the others test the mask choice
CROP_KM = 15                  # only pixels this close to the plume head
FILL_KM = 25                  # missing wind is taken from a plume of the same scene this close
MIN_WIND = 2.0                # site results use only plumes with at least this wind (m/s)
N = 5000                      # Monte Carlo draws
# kg CH4 per m2 for 1 ppm m, ideal gas at 1 atm: 25 C to 0 C
CONV = (6.56e-7, 7.16e-7)
IME_ERR = 0.12     # IME method error, upper value in Varon et al. 2018
SHAPE_ERR = 0.15   # extra for area sources, upper value in Maasakkers et al. 2022
rng = np.random.default_rng(42)


def km(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    h = np.sin((a - c) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((b - d) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def load():
    p = pd.read_csv(HERE / "india_plumes.csv")
    s = pd.read_csv(HERE / "label_sheet_39_sources.csv")
    xy = np.radians(p[["plume_head_lat", "plume_head_lon"]].to_numpy())
    p["source_id"] = DBSCAN(eps=2 / 6371, min_samples=1, metric="haversine",
                            algorithm="ball_tree").fit_predict(xy)  # same as script 02
    size = p.groupby("source_id").size()
    if not (size.reindex(s.source_id).to_numpy() == s.plumes.to_numpy()).all():
        raise SystemExit("Source numbers do not match the label sheet. Send me this message.")

    p["scene"] = p["image_id"].str.rsplit("_", n=1).str[0]
    p["wind_from"] = np.where(p.wind_ms.notna(), "own", "")
    known = p[p.wind_ms.notna()]
    for i, r in p[p.wind_ms.isna()].iterrows():
        near = known[known.scene == r.scene]
        if len(near):
            d = km(r.plume_head_lat, r.plume_head_lon, near.plume_head_lat, near.plume_head_lon)
            if d.min() <= FILL_KM:
                p.loc[i, ["wind_ms", "wind_from"]] = [near.loc[d.idxmin(), "wind_ms"], "same scene"]
    s["label"] = s["your_label"].str.split(",").str[0].str.strip()
    return p[p.source_id.isin(s.source_id)].merge(s[["source_id", "label", "guess_place"]], on="source_id")


def fetch_ime(p, project):
    import ee

    ee.Initialize(project=project)
    images = ee.ImageCollection(ASSET)

    def one(img):
        img = ee.Image(img)
        head = ee.Geometry.Point([ee.Number(img.get("plume_head_lon")), ee.Number(img.get("plume_head_lat"))])
        area = ee.Image.pixelArea()
        bands = []
        for t in THRESHOLDS:
            mask = img.select("plume_probability").gt(t)
            k = str(int(t * 100))
            bands += [img.select("methane_enhancement").multiply(area).updateMask(mask).rename("ppmm3_" + k),
                      area.updateMask(mask).rename("area_" + k)]
        total = ee.Image.cat(bands).reduceRegion(
            reducer=ee.Reducer.sum(), geometry=head.buffer(CROP_KM * 1000),
            crs=img.select("plume_probability").projection(), maxPixels=int(1e9))
        return ee.Feature(None, total).set("image_id", img.get("system:index"))

    ids, rows = p.image_id.tolist(), []
    for i in range(0, len(ids), 20):
        chosen = images.filter(ee.Filter.inList("system:index", ids[i:i + 20]))
        part = ee.FeatureCollection(chosen.map(one)).getInfo()
        rows += [f["properties"] for f in part["features"]]
        print(f"  read {len(rows)} / {len(ids)}")
    return pd.DataFrame(rows)


def wind_error(u):
    # Extra error in Q when only model wind is known: 50% at 2 m/s to 15% at 7 m/s (Varon et al. 2018)
    return np.interp(u, [2, 7], [0.50, 0.15])


def monte_carlo(p):
    keys = [str(int(t * 100)) for t in THRESHOLDS]
    pick = rng.integers(0, len(keys), N)          # shared by all plumes in one draw
    conv = rng.uniform(*CONV, N)
    a1 = rng.uniform(0.9, 1.1, N)
    q = np.full((len(p), N), np.nan)
    for j, r in enumerate(p.itertuples()):
        mass = np.array([getattr(r, "ppmm3_" + k) for k in keys], float)[pick] * conv  # kg
        length = np.sqrt(np.array([getattr(r, "area_" + k) for k in keys], float)[pick])  # m
        if not r.wind_ms >= 1:
            continue
        u_eff = a1 * np.log(r.wind_ms) + 0.6
        cv = wind_error(r.wind_ms)
        sd = np.sqrt(np.log(1 + cv ** 2))
        other = np.hypot(IME_ERR, SHAPE_ERR if r.label in ("landfill", "sewage") else 0)
        q[j] = (u_eff * mass / length * 3.6 * np.exp(rng.normal(0, sd, N))
                * np.clip(rng.normal(1, other, N), 0.05, None))  # t/h
    return q


def pct(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, [50, 2.5, 97.5]) if len(x) > N / 2 else [np.nan] * 3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--refresh", action="store_true", help="download again")
    args = ap.parse_args()

    p = load()
    raw_file = HERE / "ime_raw.csv"
    if raw_file.exists() and not args.refresh:
        ime = pd.read_csv(raw_file)
        print(f"Using saved {raw_file.name}")
    else:
        ime = fetch_ime(p, args.project)
        ime.to_csv(raw_file, index=False)
    for t in THRESHOLDS:  # a column is absent when no plume has pixels
        for c in ("ppmm3_", "area_"):
            if c + str(int(t * 100)) not in ime:
                ime[c + str(int(t * 100))] = np.nan
    p = p.merge(ime, on="image_id", how="left").reset_index(drop=True)

    print(f"\nPlumes: {len(p)}, with mask pixels: {p.area_50.gt(0).sum()}")
    print("Plume area km2 (10%, 50%, 90%):", (p.area_50 / 1e6).quantile([.1, .5, .9]).round(2).tolist())
    print("Mean enhancement ppm m (10%, 50%, 90%):",
          (p.ppmm3_50 / p.area_50).quantile([.1, .5, .9]).round(0).tolist())
    dup = p[p.area_50.gt(0)].duplicated(["scene", "ppmm3_50"], keep=False).sum()
    print("Plumes sharing one identical mask (should be 0):", dup)

    q = monte_carlo(p)
    p[["q_t_h", "q_low", "q_high"]] = [pct(x) for x in q]
    p["use"] = p.wind_ms.ge(MIN_WIND) & p.q_t_h.notna()
    print(f"Wind filled from same scene: {(p.wind_from == 'same scene').sum()}, still missing: {p.wind_ms.isna().sum()}")
    print(f"Plumes used (wind >= {MIN_WIND:g} m/s): {p.use.sum()}")

    rows = []
    for sid, g in p[p.use].groupby("source_id"):
        idx = g.index.to_numpy()
        boot = idx[rng.integers(0, len(idx), (len(idx), N))]     # resample plumes in each draw
        mid, lo, hi = pct(np.nanmedian(q[boot, np.arange(N)], axis=0))
        rows.append(dict(source_id=sid, label=g.label.iloc[0], place=g.guess_place.iloc[0], n=len(g),
                         q_t_h=mid, q_low=lo, q_high=hi, wind=g.wind_ms.median()))
    site = pd.DataFrame(rows).sort_values("q_t_h", ascending=False)
    print("\nSites with 3 or more usable plumes (t/h, 95% range):")
    print(site[site.n >= 3].round(2).to_string(index=False))
    print("Sites with 1 or 2 usable plumes (not reliable):", int((site.n < 3).sum()))

    print("\nGhazipur, plume by plume:")
    print(p.loc[p.source_id == 10, ["date", "wind_ms", "wind_from", "q_t_h", "q_low", "q_high", "use"]]
          .round(2).to_string(index=False))
    p.to_csv(HERE / "plume_rates.csv", index=False)
    site.to_csv(HERE / "site_rates.csv", index=False)
    print("\nSaved: ime_raw.csv, plume_rates.csv, site_rates.csv")
