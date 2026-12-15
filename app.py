"""Flask backend.  Run: python app.py  then open http://127.0.0.1:5000"""
import io
import math
from pathlib import Path
import os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train import add_time_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "model.joblib"

if not MODEL_PATH.exists():
    raise SystemExit("model/model.joblib not found. Run: python train.py")
B = joblib.load(MODEL_PATH)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


def prepare(df):
    """Apply the training preprocessing to a frame with sensor and datetime columns."""
    dates = pd.to_datetime(df["datetime"], errors="coerce", utc=True, format="mixed")
    if dates.isna().any():
        raise ValueError("Invalid or missing date-time value.")
    X = add_time_features(df[B["sensors"]].copy(), dates)[B["features"]]
    X = X.fillna(B["medians"])
    for c, (low, high) in B["caps"].items():
        X[c] = X[c].clip(low, high)
    return X


def range_warnings(df):
    out = []
    for c in B["sensors"]:
        r = B["ranges"][c]
        n = int(((df[c] < r["min"]) | (df[c] > r["max"])).sum())
        if n:
            out.append(f"{c}: {n} value(s) outside training range "
                       f"{r['min']:.3f} to {r['max']:.3f}. Prediction is less reliable.")
    return out


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/metadata")
def metadata():
    keys = ["model_name", "cv_r2", "sensors", "ranges", "metrics", "baseline_metrics",
            "importance", "test_points", "samples", "n_train", "n_test"]
    return jsonify({k: B[k] for k in keys})


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    row = {}
    for c in B["sensors"]:
        try:
            row[c] = float(data[c])
        except (KeyError, TypeError, ValueError):
            return jsonify(error=f"{c} must be a number."), 400
        if not math.isfinite(row[c]):
            return jsonify(error=f"{c} must be a finite number."), 400
    row["datetime"] = data.get("datetime")
    df = pd.DataFrame([row])
    try:
        X = prepare(df)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(prediction=float(B["model"].predict(X)[0]),
                   baseline=float(B["baseline"].predict(X)[0]),
                   warnings=range_warnings(df))


@app.post("/api/predict-batch")
def predict_batch():
    f = request.files.get("file")
    if not f:
        return jsonify(error="Choose a CSV file."), 400
    try:
        df = pd.read_csv(io.BytesIO(f.read()))
    except Exception:
        return jsonify(error="Could not read this file as CSV."), 400
    if "datetime" not in df.columns and "date" in df.columns:
        df["datetime"] = df["date"]
    missing = [c for c in B["sensors"] + ["datetime"] if c not in df.columns]
    if missing:
        return jsonify(error="Missing columns: " + ", ".join(missing)), 400
    if df.empty:
        return jsonify(error="The CSV has no rows."), 400
    for c in B["sensors"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([math.inf, -math.inf], float("nan"))
    try:
        X = prepare(df)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    df["predicted_T1_NH4"] = B["model"].predict(X).round(4)
    warnings = range_warnings(df)
    blanks = int(df[B["sensors"]].isna().sum().sum())
    if blanks:
        warnings.append(f"{blanks} blank or non-numeric value(s) were filled with training medians.")
    preview = df[["datetime", "predicted_T1_NH4"]].head(100).astype(str).to_dict("records")
    return jsonify(count=len(df), preview=preview, warnings=warnings,
                   csv=df.to_csv(index=False))



if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )
