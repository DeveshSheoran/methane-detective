"""Day 8: freeze the model and write the final tables. No download needed.

Usage:  python 09_final_tables.py
Needs next to this script: 07_classifier.py, 08_more_training.py, features.csv, cm_sites.csv, cm_india.csv,
                           cm_plumes.csv, nasa_plumes.json, label_sheet_39_sources.csv, india_sources.csv, plume_rates.csv
Writes: classifier_final.joblib, india_methane_sites.csv, google_only_sources.csv, results.json

Final model: the 2109 training sites of script 07 with the setting of script 08. The extra wet
belt sites of script 08 are left out, because they did not help outside India (the rule was set
before looking).
Source type in the final table is Carbon Mapper's; the model's own answer stands beside it.
Rates are Carbon Mapper's, median of plumes with at least 2 m/s wind. They describe the moments
when a plume was seen, so they are not yearly emissions and must not be added up.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import BallTree

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("step08", HERE / "08_more_training.py")
s8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s8)
s7 = s8.s7
C_FINAL, LOW, HIGH = 0.003, 0.3, 0.7
MIN_WIND = 2.0
SAME_KM = 2


def nearest(a, b):
    tree = BallTree(np.radians(b[["lat", "lon"]].to_numpy()), metric="haversine")
    dist, j = tree.query(np.radians(a[["lat", "lon"]].to_numpy()), k=1)
    return dist[:, 0] * 6371, j[:, 0]


def verdict(p):
    return np.select([np.isnan(p), p >= HIGH, p <= LOW], ["not tested", "landfill", "oil_gas"], "unsure")


def nasa_check():
    """Carbon Mapper rate over NASA rate for the same EMIT plume, whole world."""
    feats = json.loads((HERE / "nasa_plumes.json").read_text())["features"]
    n = pd.DataFrame([x["properties"] for x in feats]).drop_duplicates("Plume ID")
    n = pd.DataFrame({"q": pd.to_numeric(n["Emissions Rate Estimate (kg/hr)"], errors="coerce"),
                      "lat": pd.to_numeric(n["Latitude of max concentration"], errors="coerce"),
                      "lon": pd.to_numeric(n["Longitude of max concentration"], errors="coerce"),
                      "t": pd.to_datetime(n["UTC Time Observed"].str[:19])}).query("q > 0")
    c = pd.read_csv(HERE / "cm_plumes.csv", dtype={"sector": str})
    c = c[(c.instrument == "emi") & (c.q_kg_h > 0)].copy()
    c["t"] = pd.to_datetime(c.time.str[:19])
    rows = []
    for r in n.itertuples():
        k = c[(c.t - r.t).abs() <= pd.Timedelta(seconds=30)]
        if len(k):
            km = np.hypot((k.lat - r.lat) * 111, (k.lon - r.lon) * 111 * np.cos(np.radians(r.lat)))
            if km.min() <= 2:
                rows.append((k.plume_id[km.idxmin()], k.q_kg_h[km.idxmin()] / r.q))
    return pd.DataFrame(rows, columns=["id", "ratio"]).drop_duplicates("id").ratio


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        base = s7.choose_sites()
    feats = pd.read_csv(HERE / "features.csv").drop_duplicates("site_id")
    d = base.merge(feats, on="site_id", how="left")
    d = d[d[s8.EMB + ["built", "bare"]].notna().all(axis=1)].reset_index(drop=True)
    d["y"] = d.type.eq("landfill").astype(int)
    train, test, mine = (d[d.use == u].reset_index(drop=True) for u in ("train", "test", "mine"))

    # frozen model and its scores
    groups = s8.world_region(train)
    p_world = s8.left_out(train, "main", C_FINAL, groups)
    m = s8.model(C_FINAL).fit(s8.x_of(train, "main"), train.y)
    joblib.dump({"model": m, "year": s7.YEAR, "bands": s7.BANDS, "C": C_FINAL}, HERE / "classifier_final.joblib")
    test["p_landfill"] = m.predict_proba(s8.x_of(test, "main"))[:, 1]
    p, y, area = test.p_landfill.to_numpy(), test.y.to_numpy(), s7.cell(test, 0.25).to_numpy()
    (a0, a1), (b0, b1) = s7.interval(y, p, area)
    c_lc, _ = s8.choose(train, "land cover")
    p_lc = s8.model(c_lc).fit(s8.x_of(train, "land cover"), train.y).predict_proba(s8.x_of(test, "land cover"))[:, 1]
    clear = mine[mine.type.isin(["landfill", "oil_gas"])]
    p_mine = m.predict_proba(s8.x_of(clear, "main"))[:, 1]
    sure = (p >= HIGH) | (p <= LOW)
    ratio = nasa_check()
    res = {
        "training_sites": len(train), "india_test_landfill": int(y.sum()), "india_test_oil_gas": int((1 - y).sum()),
        "world_regions_left_out": {"auc": roc_auc_score(train.y, p_world),
                                   "balanced_accuracy": balanced_accuracy_score(train.y, p_world > 0.5)},
        "india": {"auc": roc_auc_score(y, p), "auc_95": [a0, a1],
                  "balanced_accuracy": balanced_accuracy_score(y, p > 0.5), "balanced_accuracy_95": [b0, b1],
                  "sure_sites": int(sure.sum()), "right_when_sure": float(((p > 0.5) == (y == 1))[sure].mean())},
        "india_land_cover_only": {"auc": roc_auc_score(y, p_lc), "balanced_accuracy": balanced_accuracy_score(y, p_lc > 0.5)},
        "own_labels_right": [int(((p_mine > 0.5) == clear.type.eq("landfill")).sum()), len(clear)],
        "carbon_mapper_over_nasa": {"plumes": len(ratio), "median": ratio.median(),
                                    "within_factor_2": float(ratio.between(0.5, 2).mean())},
    }

    # one row per Carbon Mapper site in India
    s = pd.read_csv(HERE / "cm_sites.csv").query("region == 'India'").reset_index(drop=True)
    pl = pd.read_csv(HERE / "cm_india.csv")
    pl["site"] = -1
    for t, g in pl.groupby("type"):
        k = s[s.type == t]
        if len(k):
            pl.loc[g.index, "site"] = k.index.to_numpy()[nearest(g, k)[1]]
    good = pl[(pl.site >= 0) & (pl.q_kg_h > 0) & (pl.wind >= MIN_WIND)].groupby("site").q_kg_h
    s["rate_t_h"], s["rate_plumes"] = good.median() / 1000, good.size()
    s["rate_plumes"] = s.rate_plumes.fillna(0).astype(int)
    seen = pl[pl.site >= 0].groupby("site").time
    s["first_seen"], s["last_seen"] = seen.min().str[:10], seen.max().str[:10]

    gsrc = pd.read_csv(HERE / "india_sources.csv")
    lab = pd.read_csv(HERE / "label_sheet_39_sources.csv").set_index("source_id")
    dist, j = nearest(s, gsrc)
    near = dist <= SAME_KM
    s["google_source"] = np.where(near, gsrc.source_id.to_numpy()[j], -1)
    s["google_confidence"] = np.where(near, np.where(gsrc.high.to_numpy()[j] > 0, "high", "medium"), "not seen")
    s["place"] = s.google_source.map(lab.guess_place)
    s["my_label"] = s.google_source.map(lab.your_label)
    key = {(a, b): q for a, b, q in zip(test.lat.round(5), test.lon.round(5), p)}
    s["p_landfill"] = [key.get((a, b), np.nan) for a, b in zip(s.lat.round(5), s.lon.round(5))]
    s["model_says"] = verdict(s.p_landfill.to_numpy())
    s = s.sort_values(["type", "rate_t_h"], ascending=[True, False])
    s[["type", "lat", "lon", "plumes", "days", "first_seen", "last_seen", "rate_t_h", "rate_plumes", "google_confidence",
       "google_source", "place", "my_label", "p_landfill", "model_says"]].round(4).to_csv(HERE / "india_methane_sites.csv", index=False)

    # Google sources that no Carbon Mapper plume supports
    allcm = pl.dropna(subset=["lat", "lon"])
    gsrc["carbon_mapper_km"] = nearest(gsrc, allcm)[0]
    alone = gsrc[gsrc.carbon_mapper_km > SAME_KM]
    alone[["source_id", "lat", "lon", "plumes", "days", "high", "good_fit", "carbon_mapper_km"]].round(3).to_csv(
        HERE / "google_only_sources.csv", index=False)

    res["india_sites"] = s.type.value_counts().to_dict()
    res["india_sites_seen_2_days"] = int((s.days >= 2).sum())
    res["india_sites_with_rate"] = int(s.rate_t_h.notna().sum())
    res["google_sources"] = {"all": len(gsrc), "supported_by_carbon_mapper": int((gsrc.carbon_mapper_km <= SAME_KM).sum()),
                             "high": int((gsrc.high > 0).sum()),
                             "high_supported": int(((gsrc.high > 0) & (gsrc.carbon_mapper_km <= SAME_KM)).sum())}
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 3)))
    print("\nMedian site rate, t/h (sites with a rate, wind >= 2 m/s):")
    print(s[s.rate_t_h.notna()].groupby("type").rate_t_h.describe()[["count", "25%", "50%", "75%"]].round(2).to_string())
    print("\nHighest rates among sites with 3 or more usable plumes:")
    print(s[s.rate_plumes >= 3].nlargest(10, "rate_t_h")[["type", "place", "lat", "lon", "rate_t_h", "rate_plumes", "days"]].round(3).to_string(index=False))
    print("\nWhat the model says about Carbon Mapper's landfill and oil and gas sites:")
    k = s[s.type.isin(["landfill", "oil_gas"])]
    print(pd.crosstab(k.type, k.model_says).to_string())
    print("\nSaved: classifier_final.joblib, india_methane_sites.csv, google_only_sources.csv, results.json")
