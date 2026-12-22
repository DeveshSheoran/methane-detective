"""Day 6: landfill or oil and gas? Train outside India, test in India.

Usage:  python 07_classifier.py --project YOUR_EE_PROJECT
Needs next to this script: cm_sites.csv, label_sheet_39_sources.csv, india_sources.csv
Writes: features.csv, india_predictions.csv, my_label_predictions.csv, classifier.joblib

Features: Google's yearly satellite embedding (64 numbers per 10 m pixel), averaged
  centre  within 200 m of the plume origin
  ring    0.5 to 3 km around it (the landscape, not the source)
Main model: logistic regression on centre and centre minus ring.
Two checks: ring only, and two land cover numbers only. If these do as well as the
main model, it has learned where sites are and not what they look like.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.neighbors import BallTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
EMB = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
YEAR = 2023
CENTRE_M, RING_IN_M, RING_OUT_M = 200, 500, 3000
MIXED_KM = 2       # a training site this close to a site of the other type is dropped
CAP = 25           # most sites of one type from one 5 degree cell
CHUNK = 40
BANDS = [f"A{i:02d}" for i in range(64)]
C_GRID = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]
rng = np.random.default_rng(42)


def nearest_km(a, b):
    tree = BallTree(np.radians(b[["lat", "lon"]].to_numpy()), metric="haversine")
    return tree.query(np.radians(a[["lat", "lon"]].to_numpy()), k=1)[0][:, 0] * 6371


def cell(d, size):
    return np.floor(d.lat / size).astype(int).astype(str) + "_" + np.floor(d.lon / size).astype(int).astype(str)


def choose_sites():
    s = pd.read_csv(HERE / "cm_sites.csv")
    s = s[s.type.isin(["landfill", "oil_gas"])].reset_index(drop=True)
    land, oil = s.type.eq("landfill"), s.type.eq("oil_gas")
    s["other_km"] = np.nan
    s.loc[land, "other_km"] = nearest_km(s[land], s[oil])
    s.loc[oil, "other_km"] = nearest_km(s[oil], s[land])
    mixed = s.other_km < MIXED_KM
    print(f"Sites: {len(s)}, dropped because the other type is within {MIXED_KM} km: {mixed.sum()}")
    s = s[~mixed].copy()
    s["cell"] = cell(s, 5)

    india = s[s.region == "India"].assign(use="test")
    world = s[s.region != "India"].sample(frac=1, random_state=42)
    world = world[world.groupby(["cell", "type"]).cumcount() < CAP]
    parts = []
    for _, g in world.groupby("region"):     # same number of both types in each region
        n = g.type.value_counts().min()
        parts += [g[g.type == t].head(n) for t in ("landfill", "oil_gas")]
    train = pd.concat(parts).assign(use="train")

    lab = pd.read_csv(HERE / "label_sheet_39_sources.csv").merge(
        pd.read_csv(HERE / "india_sources.csv")[["source_id", "lat", "lon"]], on="source_id", suffixes=("_x", ""))
    lab["type"] = lab.your_label.astype(str).str.split(",").str[0].str.strip()
    lab = lab[["source_id", "guess_place", "type", "lat", "lon"]].assign(use="mine", region="India")
    out = pd.concat([train, india, lab], ignore_index=True)
    out["site_id"] = out.use + "_" + out.lat.round(5).astype(str) + "_" + out.lon.round(5).astype(str)
    print("Training sites:")
    print(pd.crosstab(train.type, train.region).to_string())
    print(f"Training cells of 5 degrees: {train.cell.nunique()}")
    print("India test sites:", india.type.value_counts().to_dict())
    return out


def fetch(sites, project):
    import ee

    ee.Initialize(project=project)
    f = HERE / "features.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["site_id"])
    todo = sites[~sites.site_id.isin(done.site_id)].drop_duplicates("site_id").sort_values(["lon", "lat"])
    print(f"Features saved: {len(done)}, to read: {len(todo)}")
    emb = ee.ImageCollection(EMB).filterDate(f"{YEAR}-01-01", f"{YEAR + 1}-01-01")
    cover = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")

    def read(part):
        def shapes(ring):
            fs = []
            for r in part.itertuples():
                p = ee.Geometry.Point([float(r.lon), float(r.lat)])
                g = p.buffer(RING_OUT_M).difference(p.buffer(RING_IN_M), 1) if ring else p.buffer(CENTRE_M)
                fs.append(ee.Feature(g, {"site_id": r.site_id}))
            return ee.FeatureCollection(fs)

        def table(image, fc, scale):
            t = image.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=scale, tileScale=4)
            return pd.DataFrame([x["properties"] for x in t.map(lambda x: ee.Feature(None, x.toDictionary())).getInfo()["features"]])

        try:
            a, b = shapes(False), shapes(True)
            image = emb.filterBounds(b).mosaic().select(BANDS)
            c = table(image, a, 10).rename(columns={k: "c_" + k for k in BANDS})
            extra = ee.Image.cat([cover.eq(50).rename("built"), cover.eq(60).rename("bare")])
            r = table(image.addBands(extra), b, 100).rename(columns={k: "r_" + k for k in BANDS})
            return c.merge(r, on="site_id", how="outer")
        except ee.EEException as err:
            if len(part) == 1:
                print("  skipped one site:", str(err)[:120])
                return pd.DataFrame({"site_id": part.site_id})
            half = len(part) // 2
            return pd.concat([read(part.iloc[:half]), read(part.iloc[half:])])

    for i in range(0, len(todo), CHUNK):
        done = pd.concat([done, read(todo.iloc[i:i + CHUNK])], ignore_index=True)
        done.to_csv(f, index=False)
        print(f"  read {min(i + CHUNK, len(todo))} / {len(todo)}")
    return done


def inputs(d, kind):
    c = d[["c_" + b for b in BANDS]].to_numpy(float)
    r = d[["r_" + b for b in BANDS]].to_numpy(float)
    return {"main": np.hstack([c, c - r]), "ring only": r, "land cover": d[["built", "bare"]].to_numpy(float)}[kind]


def model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))


def fit(train, kind):
    """C is chosen on the training sites alone, with whole 5 degree cells held out."""
    x, y = inputs(train, kind), train.type.eq("landfill").to_numpy().astype(int)
    folds = GroupKFold(5)
    p = {c: cross_val_predict(model(c), x, y, groups=train.cell, cv=folds, method="predict_proba")[:, 1] for c in C_GRID}
    best = max(C_GRID, key=lambda c: roc_auc_score(y, p[c]))
    return model(best).fit(x, y), best, roc_auc_score(y, p[best]), balanced_accuracy_score(y, p[best] > 0.5)


def interval(y, p, groups, n=2000):
    ids = np.unique(groups)
    where = [np.flatnonzero(groups == g) for g in ids]
    auc, bal = [], []
    for _ in range(n):
        i = np.concatenate([where[k] for k in rng.integers(0, len(ids), len(ids))])
        if 0 < y[i].sum() < len(i):
            auc.append(roc_auc_score(y[i], p[i]))
            bal.append(balanced_accuracy_score(y[i], p[i] > 0.5))
    return np.percentile(auc, [2.5, 97.5]), np.percentile(bal, [2.5, 97.5])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    args = ap.parse_args()

    sites = choose_sites()
    d = sites.merge(fetch(sites, args.project).drop_duplicates("site_id"), on="site_id", how="left")
    ok = d[["c_" + b for b in BANDS] + ["r_" + b for b in BANDS] + ["built", "bare"]].notna().all(axis=1)
    print(f"Sites without complete features (left out): {(~ok).sum()}")
    d = d[ok]
    train, test, mine = (d[d.use == u].copy() for u in ("train", "test", "mine"))
    y = test.type.eq("landfill").to_numpy().astype(int)
    groups = cell(test, 0.25).to_numpy()
    print(f"\nTraining: {len(train)}  India test: {len(test)} ({y.sum()} landfill, {(1 - y).sum()} oil and gas, "
          f"{len(np.unique(groups))} separate areas)")

    print("\nAUC and balanced accuracy (0.5 is guessing):")
    for kind in ("main", "ring only", "land cover"):
        m, c, auc_cv, bal_cv = fit(train, kind)
        p = m.predict_proba(inputs(test, kind))[:, 1]
        (a0, a1), (b0, b1) = interval(y, p, groups)
        print(f"  {kind:11s} world, new areas: {auc_cv:.2f} / {bal_cv:.2f}   India: {roc_auc_score(y, p):.2f} "
              f"[{a0:.2f}, {a1:.2f}] / {balanced_accuracy_score(y, p > 0.5):.2f} [{b0:.2f}, {b1:.2f}]   C {c}")
        if kind == "main":
            main_model, test["p_landfill"] = m, p

    test["predicted"] = np.where(test.p_landfill > 0.5, "landfill", "oil_gas")
    print("\nIndia, true type (rows) and predicted type (columns), main model:")
    print(pd.crosstab(test.type, test.predicted).to_string())
    unsure = test.p_landfill.between(0.3, 0.7)
    print(f"Unsure (0.3 to 0.7): {unsure.sum()}, correct among the others: "
          f"{(test.type == test.predicted)[~unsure].mean():.2f}")
    wrong = test[test.type != test.predicted].sort_values("p_landfill")
    print("\nWrong in India:")
    print(wrong[["type", "p_landfill", "plumes", "lat", "lon"]].round(3).to_string(index=False) if len(wrong) else "none")

    mine["p_landfill"] = main_model.predict_proba(inputs(mine, "main"))[:, 1]
    mine["source_id"] = mine.source_id.astype(int)
    mine["predicted"] = np.where(mine.p_landfill > 0.5, "landfill", "oil_gas")
    clear = mine[mine.type.isin(["landfill", "oil_gas"])]
    print(f"\nYour own labels, landfill or oil_gas: {(clear.type == clear.predicted).sum()} of {len(clear)} correct")
    print(mine.sort_values(["type", "p_landfill"])[["source_id", "guess_place", "type", "p_landfill"]].round(2).to_string(index=False))

    keep = ["type", "predicted", "p_landfill", "plumes", "days", "lat", "lon"]
    test[keep].to_csv(HERE / "india_predictions.csv", index=False)
    mine[["source_id", "guess_place", "type", "predicted", "p_landfill", "lat", "lon"]].to_csv(
        HERE / "my_label_predictions.csv", index=False)
    joblib.dump({"model": main_model, "year": YEAR, "bands": BANDS}, HERE / "classifier.joblib")
    print("\nSaved: features.csv, india_predictions.csv, my_label_predictions.csv, classifier.joblib")
