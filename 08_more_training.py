"""Day 7: the classifier fails on oil fields in green, wet land (Assam). Add such sites and test again.

Usage:  python 08_more_training.py --project YOUR_EE_PROJECT
Needs next to this script: 07_classifier.py, features.csv, cm_sites.csv,
                           label_sheet_39_sources.csv, india_sources.csv
Writes: features.csv (new sites added), india_predictions_v2.csv, my_label_predictions_v2.csv, classifier_v2.joblib

What changes from script 07
  1. more oil and gas sites from the wet tropics and subtropics outside India
  2. the two land cover numbers join the embedding
  3. the model setting is chosen by leaving out whole world regions, not 5 degree cells
All of this was decided on sites outside India. India has now been looked at more than once, so its
result here is not a first, blind test; say so wherever it is quoted.
"""
import argparse
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("step07", HERE / "07_classifier.py")
s7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s7)
CAP_WET = 40                 # most oil and gas sites from one 5 degree cell, wet belt
GREEN = 0.01                 # bare ground share below this counts as green land
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1]
EMB = ["c_" + b for b in s7.BANDS] + ["r_" + b for b in s7.BANDS]


def world_region(d):
    la, lo = d.lat, d.lon
    return np.select(
        [(lo < -30) & (la >= 24), lo < -30, (lo < 40) & (la >= 36), (lo < 34), (lo < 64) & (la < 43),
         (lo >= 95) | ((lo >= 90) & (la < 25))],
        ["N America", "Latin America", "Europe", "Africa", "Middle East", "East Asia/Oceania"], "Central/South Asia")


def wet_belt(d):
    la, lo = d.lat, d.lon
    return (la.between(-25, 30) & (lo.between(-100, -34) | lo.between(88, 160))) | (
        la.between(-12, 14) & lo.between(-20, 16))


def extra_sites(base):
    s = pd.read_csv(HERE / "cm_sites.csv")
    land, oil = s[s.type == "landfill"], s[s.type == "oil_gas"]
    oil = oil[s7.nearest_km(oil, land) >= s7.MIXED_KM]
    oil = oil[(oil.region != "India") & wet_belt(oil)].copy()
    oil["site_id"] = "train_" + oil.lat.round(5).astype(str) + "_" + oil.lon.round(5).astype(str)
    oil["cell"] = s7.cell(oil, 5)
    used = base[(base.use == "train") & (base.type == "oil_gas")].cell.value_counts()
    oil = oil[~oil.site_id.isin(base.site_id)].sample(frac=1, random_state=42)
    oil = oil[oil.groupby("cell").cumcount() < (CAP_WET - oil.cell.map(used).fillna(0)).clip(lower=0)]
    return oil.assign(use="train")


def x_of(d, kind):
    land = d[["built", "bare"]].to_numpy(float)
    if kind == "land cover":
        return land
    c, r = d[EMB[:64]].to_numpy(float), d[EMB[64:]].to_numpy(float)
    return np.hstack([c, c - r, land])


def model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000, class_weight="balanced"))


def left_out(d, kind, c, groups):
    """Probability for every site from a model that never saw its group."""
    x, y, p = x_of(d, kind), d.y.to_numpy(), np.full(len(d), np.nan)
    for g in np.unique(groups):
        te = groups == g
        p[te] = model(c).fit(x[~te], y[~te]).predict_proba(x[te])[:, 1]
    return p


def choose(d, kind):
    """Setting with the best mean AUC over world regions, each left out in turn."""
    g, y = world_region(d), d.y.to_numpy()
    def mean_auc(p):
        return np.mean([roc_auc_score(y[g == k], p[g == k]) for k in np.unique(g)])
    p = {c: left_out(d, kind, c, g) for c in C_GRID}
    best = max(C_GRID, key=lambda c: mean_auc(p[c]))
    return best, p[best]


def right(y, p):
    return f"landfill {np.mean(p[y == 1] > 0.5):.2f}, oil and gas {np.mean(p[y == 0] <= 0.5):.2f}"


def line(name, y, p, groups):
    (a0, a1), (b0, b1) = s7.interval(y, p, groups)
    print(f"  {name:32s} AUC {roc_auc_score(y, p):.2f} [{a0:.2f}, {a1:.2f}]  balanced accuracy "
          f"{balanced_accuracy_score(y, p > 0.5):.2f} [{b0:.2f}, {b1:.2f}]  right: {right(y, p)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    args = ap.parse_args()

    base = s7.choose_sites()
    more = extra_sites(base)
    print("\nNew oil and gas training sites from the wet belt:", len(more),
          pd.Series(world_region(more)).value_counts().to_dict())
    sites = pd.concat([base.assign(new=False), more.assign(new=True)], ignore_index=True)
    feats = s7.fetch(sites, args.project).drop_duplicates("site_id")
    d = sites.merge(feats, on="site_id", how="left")
    d = d[d[EMB + ["built", "bare"]].notna().all(axis=1)].reset_index(drop=True)
    d["y"] = d.type.eq("landfill").astype(int)
    d["green"] = d.bare < GREEN
    old, new = d[(d.use == "train") & ~d.new].reset_index(drop=True), d[d.use == "train"].reset_index(drop=True)
    test, mine = d[d.use == "test"].reset_index(drop=True), d[d.use == "mine"].copy()
    print(f"\nTraining sites: {len(old)} before, {len(new)} now. Oil and gas in green land: "
          f"{(old.green & (old.y == 0)).sum()} before, {(new.green & (new.y == 0)).sum()} now")

    print("\nOutside India, each world region left out (same sites scored in both rows):")
    c_old, p_old = choose(old, "main")
    c_new, p_new = choose(new, "main")
    print(f"  setting C chosen: {c_old} without new sites, {c_new} with new sites (script 07 used 0.1)")
    p_new_same = p_new[~new.new.to_numpy()]
    y, green = old.y.to_numpy(), old.green.to_numpy()
    for name, p in (("without new sites", p_old), ("with new sites", p_new_same)):
        print(f"  {name:18s} all: AUC {roc_auc_score(y, p):.2f}, right: {right(y, p)}   "
              f"green land: AUC {roc_auc_score(y[green], p[green]):.2f}, right: {right(y[green], p[green])}")

    yt, area = test.y.to_numpy(), s7.cell(test, 0.25).to_numpy()
    m = model(c_new).fit(x_of(new, "main"), new.y)
    test["p_landfill"] = m.predict_proba(x_of(test, "main"))[:, 1]
    c_lc, _ = choose(new, "land cover")
    p_lc = model(c_lc).fit(x_of(new, "land cover"), new.y).predict_proba(x_of(test, "land cover"))[:, 1]
    p_base = model(c_old).fit(x_of(old, "main"), old.y).predict_proba(x_of(test, "main"))[:, 1]

    # other Indian areas added to training; a site is never scored by a model that saw its 1 degree block
    both = pd.concat([new, test.drop(columns="p_landfill")], ignore_index=True)
    is_india = both.use.eq("test").to_numpy()
    blocks = s7.cell(both, 1).to_numpy()
    fold = np.full(len(both), -1)
    for k, (_, te) in enumerate(GroupKFold(10).split(both[is_india], groups=blocks[is_india])):
        fold[np.flatnonzero(is_india)[te]] = k
    p_in = np.full(len(both), np.nan)
    xb, yb = x_of(both, "main"), both.y.to_numpy()
    for k in range(10):
        te = fold == k
        p_in[te] = model(c_new).fit(xb[~te], yb[~te]).predict_proba(xb[te])[:, 1]
    test["p_landfill_local"] = p_in[is_india]

    print("\nIndia (looked at before, not a blind test):")
    line("two land cover numbers only", yt, p_lc, area)
    line("without new sites", yt, p_base, area)
    line("with new sites", yt, test.p_landfill.to_numpy(), area)
    line("plus other Indian areas", yt, test.p_landfill_local.to_numpy(), area)

    where = np.where(test.lon > 89, "Northeast", np.where((test.lon < 74) & test.lat.between(20.5, 28), "Gujarat/Rajasthan", "other"))
    t = test.assign(area=where, with_new=(test.p_landfill > 0.5) == (test.y == 1),
                    plus_indian=(test.p_landfill_local > 0.5) == (test.y == 1), before=(p_base > 0.5) == (yt == 1))
    print("\nShare right in India by area:")
    print(t.groupby(["area", "type"]).agg(sites=("y", "size"), before=("before", "mean"), with_new=("with_new", "mean"),
                                          plus_indian=("plus_indian", "mean")).round(2).to_string())

    mine["source_id"] = mine.source_id.astype(int)
    mine["p_landfill"] = m.predict_proba(x_of(mine, "main"))[:, 1]
    clear = mine[mine.type.isin(["landfill", "oil_gas"])]
    print(f"\nYour own labels: {((clear.p_landfill > 0.5) == (clear.type == 'landfill')).sum()} of {len(clear)} right (script 07: 21 of 28)")
    print(clear.sort_values(["type", "p_landfill"])[["source_id", "guess_place", "type", "p_landfill"]].round(2).to_string(index=False))

    test[["type", "p_landfill", "p_landfill_local", "plumes", "days", "lat", "lon"]].to_csv(HERE / "india_predictions_v2.csv", index=False)
    mine[["source_id", "guess_place", "type", "p_landfill", "lat", "lon"]].to_csv(HERE / "my_label_predictions_v2.csv", index=False)
    joblib.dump({"model": m, "year": s7.YEAR, "bands": s7.BANDS, "C": c_new}, HERE / "classifier_v2.joblib")
    print("\nSaved: features.csv, india_predictions_v2.csv, my_label_predictions_v2.csv, classifier_v2.joblib")
