"""Train the T1_NH4 model and save model/model.joblib.  Run: python train.py"""
import glob
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
TARGET = "T1_NH4"
SENSORS = ["IN_METAL_Q", "T1_O2", "METAL_Q", "TEMPERATURE", "IN_Q", "MAX_CF",
           "PROCESSPHASE_INLET", "PROCESSPHASE_OUTLET", "T1_PO4"]
FEATURES = SENSORS + ["hour_sin", "hour_cos", "month"]
# Dosing flows are mostly near zero, so IQR capping would erase real dosing values.
NO_CAP = {"IN_METAL_Q", "METAL_Q", "hour_sin", "hour_cos", "month"}


def add_time_features(df, dates):
    hour = dates.dt.hour + dates.dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["month"] = dates.dt.month
    return df


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {
        "r2": float(r2_score(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "mae": float(mean_absolute_error(y, p)),
        "smape": float(100 * np.mean(2 * np.abs(p - y) / (np.abs(y) + np.abs(p) + 1e-8))),
    }


def main():
    files = sys.argv[1:] or glob.glob(str(ROOT / "*.csv"))
    if not files:
        sys.exit("CSV not found. Put your dataset in the same folder as train.py.")
    print("Reading", files[0])
    df = pd.read_csv(files[0])
    missing = [c for c in SENSORS + [TARGET, "date"] if c not in df.columns]
    if missing:
        sys.exit(f"CSV is missing columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    df = add_time_features(df, df["date"])
    for c in FEATURES + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    medians = df[FEATURES + [TARGET]].median()
    df[FEATURES + [TARGET]] = df[FEATURES + [TARGET]].fillna(medians)

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.20, random_state=42)

    caps = {}
    for c in FEATURES:
        if c in NO_CAP or X_train[c].nunique() <= 5:
            continue
        q1, q3 = X_train[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            caps[c] = (float(max(X_train[c].min(), q1 - 3 * iqr)), float(q3 + 3 * iqr))
    ranges = {c: {"min": float(X_train[c].min()), "max": float(X_train[c].max()),
                  "median": float(X_train[c].median())} for c in SENSORS}
    X_train, X_test = X_train.copy(), X_test.copy()
    raw_test = X_test.copy()
    for c, (low, high) in caps.items():
        X_train[c] = X_train[c].clip(low, high)
        X_test[c] = X_test[c].clip(low, high)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    baseline = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X_train, y_train)

    print("Tuning HistGradientBoosting...")
    hgb = RandomizedSearchCV(
        HistGradientBoostingRegressor(random_state=42),
        {"max_iter": [150, 250, 350, 500],
         "learning_rate": [0.02, 0.04, 0.06, 0.08, 0.12],
         "max_leaf_nodes": [15, 31, 45, 63],
         "min_samples_leaf": [10, 20, 30, 50],
         "l2_regularization": [0.0, 0.1, 1.0, 5.0],
         "max_bins": [128, 255]},
        n_iter=25, cv=cv, scoring="r2", random_state=42, n_jobs=-1).fit(X_train, y_train)

    print("Tuning Random Forest (may take a few minutes)...")
    rf = RandomizedSearchCV(
        RandomForestRegressor(random_state=42),
        {"n_estimators": [200, 300, 450],
         "max_depth": [None, 10, 15, 22],
         "min_samples_split": [2, 5, 10],
         "min_samples_leaf": [1, 2, 4],
         "max_features": ["sqrt", 0.6, 0.8, 1.0]},
        n_iter=20, cv=cv, scoring="r2", random_state=42, n_jobs=-1).fit(X_train, y_train)

    name, best = (("HistGradientBoosting (tuned)", hgb) if hgb.best_score_ >= rf.best_score_
                  else ("Random Forest (tuned)", rf))
    model = best.best_estimator_
    pred = model.predict(X_test)
    base_pred = baseline.predict(X_test)
    perm = permutation_importance(model, X_test, y_test, n_repeats=15, random_state=42, n_jobs=-1)

    samples = raw_test[SENSORS].head(50).copy()
    samples["datetime"] = df.loc[samples.index, "date"].dt.strftime("%Y-%m-%dT%H:%M")

    bundle = {
        "model": model, "baseline": baseline, "model_name": name,
        "cv_r2": float(best.best_score_), "features": FEATURES, "sensors": SENSORS,
        "medians": {c: float(medians[c]) for c in FEATURES}, "caps": caps, "ranges": ranges,
        "metrics": metrics(y_test, pred), "baseline_metrics": metrics(y_test, base_pred),
        "importance": sorted(zip(FEATURES, map(float, perm.importances_mean)),
                             key=lambda t: -t[1]),
        "test_points": [[float(a), float(b)] for a, b in zip(y_test, pred)],
        "samples": samples.to_dict("records"),
        "n_train": len(X_train), "n_test": len(X_test),
    }
    (ROOT / "model").mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT / "model" / "model.joblib", compress=3)
    print("\nFinal model:", name)
    print("Final   :", {k: round(v, 4) for k, v in bundle["metrics"].items()})
    print("Baseline:", {k: round(v, 4) for k, v in bundle["baseline_metrics"].items()})
    print("Saved model/model.joblib. Now run: python app.py")


if __name__ == "__main__":
    main()
