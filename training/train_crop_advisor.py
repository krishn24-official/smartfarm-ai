"""Train the Crop Advisor on real Indian district statistics.

Two models, both using only agro-climatic site features (soil + climate + elevation),
never the district's identity, so they generalise to any new location:

1. Suitability classifier: P(crop is a significant crop at this site in this season)
   long format: one row per (district, season, crop); crop and season are categorical.
2. Yield regressor: log(yield) for (site, season, crop) where the crop is grown.

Validation uses GroupKFold by district: every score is measured on districts the model
never saw, against simple baselines.

Usage:  python -m training.train_crop_advisor   (after training.build_crop_dataset)
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier, XGBRegressor

from smartfarm.config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, SEASONS, SITE_FEATURES
from smartfarm.geo import season_features

MIN_DISTRICTS = 25            # keep crops grown in at least this many districts
EXCLUDE = r"(?i)other|total|misc|^coconut$"  # aggregates; coconut is reported in nuts, not tonnes
GROWN_MIN_AREA = 200          # ha
GROWN_MIN_SHARE = 0.005       # of the district-season cropped area
GROWN_MIN_YEARS = 3
SEED = 0


def build_tables():
    stats = pd.read_csv(PROCESSED_DIR / "crop_stats.csv")
    dist = pd.read_csv(PROCESSED_DIR / "districts.csv").dropna(subset=["soil_ph", "normals"])
    key = ["State_Name", "District_Name"]
    stats = stats.merge(dist[key], on=key)  # only districts with complete site data

    stats = stats[~stats["Crop"].str.contains(EXCLUDE, regex=True)]
    n_dist = stats.groupby("Crop")["District_Name"].nunique()
    crops = sorted(n_dist[n_dist >= MIN_DISTRICTS].index)
    stats = stats[stats["Crop"].isin(crops)]

    total = stats.groupby(key + ["Season"])["area"].transform("sum")
    stats["grown"] = ((stats["area"] >= GROWN_MIN_AREA) & (stats["area"] / total >= GROWN_MIN_SHARE)
                      & (stats["years"] >= GROWN_MIN_YEARS)).astype(int)

    # Site features per (district, season)
    sites = []
    for _, d in dist.iterrows():
        normals = json.loads(d["normals"])
        for season in SEASONS:
            f = {"State_Name": d.State_Name, "District_Name": d.District_Name, "Season": season,
                 "elevation": d.elevation, "soil_ph": d.soil_ph, "soil_clay": d.soil_clay,
                 "soil_sand": d.soil_sand, "soil_soc": d.soil_soc, "soil_nitrogen": d.soil_nitrogen}
            f.update(season_features(normals, season))
            sites.append(f)
    sites = pd.DataFrame(sites)
    # only sites (district-season) that actually report crops
    sites = sites.merge(stats[key + ["Season"]].drop_duplicates(), on=key + ["Season"])

    # Long table: every site x every crop, label 0 if not grown/not reported
    long = sites.merge(pd.DataFrame({"Crop": crops}), how="cross")
    long = long.merge(stats[key + ["Season", "Crop", "grown", "yield_median"]],
                      on=key + ["Season", "Crop"], how="left")
    long["grown"] = long["grown"].fillna(0).astype(int)
    return long, crops


def to_X(df, crops):
    X = df[SITE_FEATURES].copy()
    X["Season"] = pd.Categorical(df["Season"], categories=list(SEASONS))
    X["Crop"] = pd.Categorical(df["Crop"], categories=crops)
    return X


def precision_at_k(df, score_col, k=5):
    """Of the top-k crops recommended per site, the fraction actually grown there."""
    def per_site(g):
        n_true = g["grown"].sum()
        if n_true == 0:
            return np.nan
        top = g.nlargest(k, score_col)
        return top["grown"].sum() / min(k, n_true)
    return df.groupby(["District_Name", "State_Name", "Season"]).apply(per_site, include_groups=False).mean()


def main():
    long, crops = build_tables()
    groups = long["State_Name"] + "|" + long["District_Name"]
    print(f"{groups.nunique()} districts, {len(crops)} crops, {len(long)} rows, "
          f"{long['grown'].mean():.1%} positive")

    clf_params = dict(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, enable_categorical=True, tree_method="hist",
                      max_cat_to_onehot=1, eval_metric="logloss", random_state=SEED, n_jobs=-1)
    gkf = GroupKFold(n_splits=5)
    long["oof"] = np.nan
    long["baseline"] = np.nan
    for tr, te in gkf.split(long, groups=groups):
        m = XGBClassifier(**clf_params).fit(to_X(long.iloc[tr], crops), long["grown"].iloc[tr])
        long.loc[long.index[te], "oof"] = m.predict_proba(to_X(long.iloc[te], crops))[:, 1]
        # baseline: how often the crop is grown in that season nationally (popularity)
        pop = long.iloc[tr].groupby(["Season", "Crop"])["grown"].mean()
        long.loc[long.index[te], "baseline"] = pop.reindex(
            pd.MultiIndex.from_frame(long.iloc[te][["Season", "Crop"]])).values

    suit = {
        "roc_auc": roc_auc_score(long["grown"], long["oof"]),
        "roc_auc_popularity_baseline": roc_auc_score(long["grown"], long["baseline"].fillna(0)),
        "precision_at_5": precision_at_k(long, "oof"),
        "precision_at_5_popularity_baseline": precision_at_k(long, "baseline"),
    }
    print("Suitability (unseen districts):", {k: round(v, 4) for k, v in suit.items()})

    # ---- yield regression
    ydf = long[(long["grown"] == 1) & long["yield_median"].between(0.01, 200)].copy()
    ydf["log_yield"] = np.log(ydf["yield_median"])
    yg = ydf["State_Name"] + "|" + ydf["District_Name"]
    reg_params = dict(n_estimators=800, max_depth=6, learning_rate=0.03, subsample=0.8,
                      colsample_bytree=0.8, enable_categorical=True, tree_method="hist",
                      max_cat_to_onehot=1, random_state=SEED, n_jobs=-1)
    ydf["pred"] = np.nan
    ydf["base"] = np.nan
    for tr, te in gkf.split(ydf, groups=yg):
        m = XGBRegressor(**reg_params).fit(to_X(ydf.iloc[tr], crops), ydf["log_yield"].iloc[tr])
        ydf.loc[ydf.index[te], "pred"] = m.predict(to_X(ydf.iloc[te], crops))
        med = ydf.iloc[tr].groupby(["Season", "Crop"])["log_yield"].median()
        crop_med = ydf.iloc[tr].groupby("Crop")["log_yield"].median()
        b = med.reindex(pd.MultiIndex.from_frame(ydf.iloc[te][["Season", "Crop"]])).values
        b = np.where(np.isnan(b), crop_med.reindex(ydf.iloc[te]["Crop"]).values, b)
        ydf.loc[ydf.index[te], "base"] = np.where(np.isnan(b), ydf.iloc[tr]["log_yield"].median(), b)
    yld = {
        "r2_log_yield": r2_score(ydf["log_yield"], ydf["pred"]),
        "r2_log_yield_crop_median_baseline": r2_score(ydf["log_yield"], ydf["base"]),
        "median_abs_pct_error": float(np.median(np.abs(np.exp(ydf["pred"] - ydf["log_yield"]) - 1))),
        "median_abs_pct_error_baseline": float(np.median(np.abs(np.exp(ydf["base"] - ydf["log_yield"]) - 1))),
        "mae_log": mean_absolute_error(ydf["log_yield"], ydf["pred"]),
    }
    print("Yield (unseen districts):", {k: round(v, 4) for k, v in yld.items()})

    # ---- final models on all data
    clf = XGBClassifier(**clf_params).fit(to_X(long, crops), long["grown"])
    reg = XGBRegressor(**reg_params).fit(to_X(ydf, crops), ydf["log_yield"])
    imp = pd.Series(clf.feature_importances_, index=to_X(long.head(1), crops).columns).sort_values(ascending=False)

    joblib.dump({"clf": clf, "reg": reg, "crops": crops,
                 "national_median_yield": np.exp(ydf.groupby("Crop")["log_yield"].median()).to_dict()},
                MODELS_DIR / "crop_advisor.joblib")
    (REPORTS_DIR / "crop_advisor_metrics.json").write_text(json.dumps(
        {"n_districts": int(groups.nunique()), "n_crops": len(crops), "crops": crops,
         "suitability": suit, "yield": yld, "feature_importance": imp.round(4).to_dict()}, indent=2))
    print("Top features:", imp.head(8).round(3).to_dict())
    print("Saved models/crop_advisor.joblib")


if __name__ == "__main__":
    main()
