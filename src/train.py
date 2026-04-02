from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data_synthetic import basic_clean_interpolate, generate_synthetic_sensor_logs
from features import FeatureConfig, get_feature_columns, make_time_based_split, create_temporal_features


def _ensure_dirs(*paths: str) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def _evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "f1": float(f1_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
    }


def _plot_correlation_matrix(df: pd.DataFrame, out_path: str) -> None:
    corr_cols = ["vibration", "temperature", "pressure", "failure_within_24h"]
    corr = df[corr_cols].corr(numeric_only=True)

    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Matrix (Sensors vs Failure Label)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def train_and_serialize(output_dir: str, reports_dir: str, seed: int = 42) -> dict[str, Any]:
    _ensure_dirs(output_dir, reports_dir)

    print("[1/6] Generating synthetic sensor logs ...")
    df = generate_synthetic_sensor_logs(seed=seed)
    df = basic_clean_interpolate(df)

    print("[2/6] Correlation matrix ...")
    _plot_correlation_matrix(df, os.path.join(reports_dir, "correlation_matrix.png"))

    print("[3/6] Creating temporal features ...")
    feature_cfg = FeatureConfig(lags=(1, 2), rolling_windows=(1, 4, 8), ema_spans=(4, 8))
    df_feat = create_temporal_features(df, config=feature_cfg)

    label_col = "failure_within_24h"
    df_feat = df_feat.dropna(axis=0).reset_index(drop=True)

    train_df, test_df = make_time_based_split(df_feat, train_ratio=0.7)
    feature_cols_all = get_feature_columns(df_feat, label_col=label_col)

    X_train_all = train_df[feature_cols_all]
    y_train = train_df[label_col].astype(int).values
    X_test_all = test_df[feature_cols_all]
    y_test = test_df[label_col].astype(int).values

    # ---------- Baseline Logistic Regression ----------
    # Use current + lag features only (no rolling/EMA), as a clean baseline.
    baseline_cols = [
        "vibration",
        "temperature",
        "pressure",
        "vibration_lag1",
        "temperature_lag1",
        "pressure_lag1",
        "vibration_lag2",
        "temperature_lag2",
        "pressure_lag2",
    ]
    baseline_cols = [c for c in baseline_cols if c in df_feat.columns]

    print("[4/6] Training Logistic Regression baseline ...")
    lr = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
    lr.fit(train_df[baseline_cols], y_train)
    lr_pred = lr.predict(test_df[baseline_cols])
    lr_metrics = _evaluate_binary(y_test, lr_pred)
    print(f"Logistic Regression metrics: {lr_metrics}")

    # ---------- Random Forest ----------
    print("[4/6] Training Random Forest (initial) ...")
    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=seed,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf.fit(X_train_all, y_train)
    rf_pred = rf.predict(X_test_all)
    rf_metrics = _evaluate_binary(y_test, rf_pred)
    print(f"Random Forest metrics: {rf_metrics}")

    # ---------- XGBoost with imbalance handling + tuning ----------
    print("[4/6] Tuning XGBoost with RandomizedSearchCV ...")
    smote = SMOTE(random_state=seed)

    # XGBoost handles scaling internally for trees; keep scaling optional.
    # We still add a StandardScaler to make the pipeline robust for SHAP/explanations.
    clf = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_estimators=400,
        tree_method="hist",
    )

    pipe = ImbPipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("smote", smote),
            ("xgb", clf),
        ]
    )

    param_dist = {
        "xgb__max_depth": [2, 3, 4, 5, 6],
        "xgb__learning_rate": [0.01, 0.03, 0.05, 0.08],
        "xgb__subsample": [0.7, 0.85, 1.0],
        "xgb__colsample_bytree": [0.7, 0.85, 1.0],
        "xgb__min_child_weight": [1, 3, 5, 7],
        "xgb__gamma": [0.0, 0.1, 0.2, 0.3],
        "xgb__reg_lambda": [0.5, 1.0, 2.0],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=18,
        scoring="f1",
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        verbose=1,
    )

    search.fit(X_train_all, y_train)
    best_pipe = search.best_estimator_

    print("[5/6] Evaluating final XGBoost model ...")
    xgb_pred = (best_pipe.predict_proba(X_test_all)[:, 1] >= 0.5).astype(int)
    xgb_metrics = _evaluate_binary(y_test, xgb_pred)
    print(f"XGBoost metrics: {xgb_metrics}")

    # ---------- SHAP Explainability ----------
    print("[6/6] Computing SHAP explanations ...")
    # Extract trained xgb model from the pipeline.
    fitted_xgb: XGBClassifier = best_pipe.named_steps["xgb"]
    fitted_scaler: StandardScaler = best_pipe.named_steps["scaler"]

    # Scale data for consistent SHAP inputs.
    X_test_scaled = fitted_scaler.transform(X_test_all)

    # TreeExplainer works well for XGBoost.
    explainer = shap.TreeExplainer(fitted_xgb)

    # Use a small sample for speed when generating plots.
    sample_size = min(500, X_test_scaled.shape[0])
    X_sample = X_test_scaled[:sample_size]

    # shap_values shape: (n_samples, n_features)
    shap_values = explainer.shap_values(X_sample)

    # Summary plot
    try:
        plt.figure()
        shap.summary_plot(
            shap_values,
            features=X_sample,
            feature_names=feature_cols_all,
            show=False,
            plot_type="bar",
        )
        plt.tight_layout()
        plt.savefig(os.path.join(reports_dir, "shap_summary.png"), dpi=160, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"[WARN] SHAP summary plot failed: {e}")

    # Force plot (HTML)
    try:
        # Use the first sample row for an example explanation.
        row_idx = 0
        base_value = explainer.expected_value
        shap_row = shap_values[row_idx]
        row_features = X_sample[row_idx]

        force_plot = shap.force_plot(
            base_value,
            shap_row,
            row_features,
            feature_names=feature_cols_all,
            matplotlib=False,
            show=False,
        )
        shap.save_html(os.path.join(reports_dir, "shap_force.html"), force_plot)
    except Exception as e:
        print(f"[WARN] SHAP force plot failed: {e}")

    artifact = {
        "model_pipeline": best_pipe,
        "feature_columns": feature_cols_all,
        "baseline_columns": baseline_cols,
        "feature_config": feature_cfg,
        "seed": seed,
        "threshold": 0.5,
        "metrics": {
            "logistic_regression": lr_metrics,
            "random_forest": rf_metrics,
            "xgboost": xgb_metrics,
        },
    }

    model_path = os.path.join(output_dir, "model_xgb.joblib")
    joblib.dump(artifact, model_path)
    print(f"Saved artifacts to: {model_path}")

    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_serialize(
        output_dir=args.output_dir,
        reports_dir=args.reports_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

