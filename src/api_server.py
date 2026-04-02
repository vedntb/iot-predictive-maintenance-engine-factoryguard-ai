from __future__ import annotations

import argparse
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, jsonify, request

from features import FeatureConfig


app = Flask(__name__)

MODEL_ARTIFACT_PATH: str | None = None
ARTIFACT: dict[str, Any] | None = None

FEATURE_COLUMNS: list[str] = []
FEATURE_CFG = FeatureConfig(lags=(1, 2), rolling_windows=(1, 4, 8), ema_spans=(4, 8))

pipeline = None
scaler = None
xgb_model = None
explainer = None


def _build_feature_row_from_history(history: dict[str, list[float]]) -> pd.DataFrame:
    """
    Convert incoming last-N sensor history into the exact engineered features used in training.
    """

    required = ["vibration", "temperature", "pressure"]
    for k in required:
        if k not in history:
            raise ValueError(f"Missing history.{k}")

    vib = history["vibration"]
    temp = history["temperature"]
    pres = history["pressure"]

    n = len(vib)
    if not (len(temp) == n and len(pres) == n):
        raise ValueError("history arrays must have equal lengths")
    if n < max(FEATURE_CFG.rolling_windows) + 1:
        raise ValueError("Need at least 9 history values (oldest->newest) for rolling(8h)+lags")

    # Last element is the "current" timestamp we predict for.
    vib_s = pd.Series(vib, dtype=float)
    temp_s = pd.Series(temp, dtype=float)
    pres_s = pd.Series(pres, dtype=float)

    past_len = n - 1
    vib_past = vib_s.iloc[:past_len]
    temp_past = temp_s.iloc[:past_len]
    pres_past = pres_s.iloc[:past_len]

    out: dict[str, float] = {}

    # Current sensor readings
    out["vibration"] = float(vib_s.iloc[-1])
    out["temperature"] = float(temp_s.iloc[-1])
    out["pressure"] = float(pres_s.iloc[-1])

    # Lag features (t-1, t-2)
    for lag in FEATURE_CFG.lags:
        out[f"vibration_lag{lag}"] = float(vib_s.iloc[-(lag + 1)])
        out[f"temperature_lag{lag}"] = float(temp_s.iloc[-(lag + 1)])
        out[f"pressure_lag{lag}"] = float(pres_s.iloc[-(lag + 1)])

    # Rolling stats and EMA on the past only (exclude current)
    for w in FEATURE_CFG.rolling_windows:
        vib_window = vib_past.iloc[-w:]
        temp_window = temp_past.iloc[-w:]
        pres_window = pres_past.iloc[-w:]
        out[f"vibration_roll_mean_{w}h"] = float(vib_window.mean())
        out[f"temperature_roll_mean_{w}h"] = float(temp_window.mean())
        out[f"pressure_roll_mean_{w}h"] = float(pres_window.mean())
        out[f"vibration_roll_std_{w}h"] = float(vib_window.std(ddof=0))
        out[f"temperature_roll_std_{w}h"] = float(temp_window.std(ddof=0))
        out[f"pressure_roll_std_{w}h"] = float(pres_window.std(ddof=0))

    for span in FEATURE_CFG.ema_spans:
        out[f"vibration_ema_{span}"] = float(vib_past.ewm(span=span, adjust=False).mean().iloc[-1])
        out[f"temperature_ema_{span}"] = float(temp_past.ewm(span=span, adjust=False).mean().iloc[-1])
        out[f"pressure_ema_{span}"] = float(pres_past.ewm(span=span, adjust=False).mean().iloc[-1])

    row = pd.DataFrame([[out[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    return row


def _shap_top_features(X_scaled_row: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
    shap_vals = explainer.shap_values(X_scaled_row)
    if isinstance(shap_vals, list):
        # Some SHAP versions return list for multi-class; we expect binary -> take class 1
        shap_vals = shap_vals[1]

    shap_row = shap_vals[0]

    idxs = np.argsort(np.abs(shap_row))[::-1][:top_k]
    results = []
    for idx in idxs:
        feat = FEATURE_COLUMNS[idx]
        results.append(
            {
                "feature": feat,
                "shap_value": float(shap_row[idx]),
            }
        )
    return results


@app.route("/health", methods=["GET"])
def health() -> Any:
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict() -> Any:
    payload = request.get_json(force=True)
    history = payload.get("history")
    if history is None:
        return jsonify({"error": "Missing 'history' in payload"}), 400

    if FEATURE_COLUMNS is None or not FEATURE_COLUMNS:
        return jsonify({"error": "Model not loaded"}), 500

    X_row = _build_feature_row_from_history(history)

    # Inference: pipeline handles scaling internally.
    proba_failure = float(pipeline.predict_proba(X_row)[:, 1][0])
    predicted = int(proba_failure >= float(ARTIFACT.get("threshold", 0.5)))

    # SHAP: we must feed scaled inputs because the model was trained on scaled features.
    X_scaled = scaler.transform(X_row)
    shap_top = _shap_top_features(X_scaled, top_k=6)

    return jsonify(
        {
            "failure_probability": proba_failure,
            "predicted_class": predicted,
            "shap_top_contributions": shap_top,
        }
    )


def load_artifacts(artifacts_dir: str) -> None:
    global MODEL_ARTIFACT_PATH, ARTIFACT, FEATURE_COLUMNS, pipeline, scaler, xgb_model, explainer

    MODEL_ARTIFACT_PATH = os.path.join(artifacts_dir, "model_xgb.joblib")
    if not os.path.exists(MODEL_ARTIFACT_PATH):
        raise FileNotFoundError(f"Could not find model at: {MODEL_ARTIFACT_PATH}")

    ARTIFACT = joblib.load(MODEL_ARTIFACT_PATH)
    pipeline = ARTIFACT["model_pipeline"]
    FEATURE_COLUMNS = ARTIFACT["feature_columns"]

    scaler = pipeline.named_steps["scaler"]
    xgb_model = pipeline.named_steps["xgb"]

    # TreeExplainer is fast for XGBoost.
    explainer = shap.TreeExplainer(xgb_model)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    load_artifacts(args.artifacts_dir)
    print(f"Loaded model with {len(FEATURE_COLUMNS)} features. Starting API...")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()

