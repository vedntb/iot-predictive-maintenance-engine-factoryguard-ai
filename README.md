# IoT Predictive Maintenance Engine (FactoryGuard AI)

Binary classification system that predicts equipment failure with a 24-hour lead time using time-series sensor data.

This project includes:
- Data cleaning + correlation matrix
- Logistic Regression baseline
- Imbalance handling (SMOTE / class weighting)
- Temporal feature engineering (rolling windows + lag features + EMA)
- Model training + hyperparameter tuning (Random Forest + XGBoost)
- Explainable AI with SHAP (summary plot + per-sample explanations)
- Deployment-ready Flask API returning failure probability + SHAP explanations

## What data is used?
The repository ships with a synthetic sensor-data generator (because no raw CSV was provided in the PDFs).
Running training will generate a dataset on the fly and then train/evaluate models.

## Setup
1. Create a virtual environment (recommended to use Python 3.11+ for best compatibility).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Train models (and generate SHAP plots)
```bash
python src/train.py --output-dir artifacts
```

Outputs:
- `artifacts/model_xgb.joblib` (final model + metadata)
- `reports/correlation_matrix.png`
- `reports/shap_summary.png`
- `reports/shap_force.html` (example force plot)
- printed evaluation metrics (F1, Recall)

## Run the Flask API
```bash
python src/api_server.py --artifacts-dir artifacts
```

Health check:
- `GET http://127.0.0.1:5000/health`

Prediction:
- `POST http://127.0.0.1:5000/predict`
- JSON schema expected:
  ```json
  {
    "history": {
      "vibration": [/* last 9 values, oldest -> newest */],
      "temperature": [/* last 9 values, oldest -> newest */],
      "pressure": [/* last 9 values, oldest -> newest */]
    }
  }
  ```

Response includes:
- `failure_probability`
- top SHAP feature contributions

## LinkedIn-ready summary
I’ll draft a professional LinkedIn post caption once you confirm whether you want the project to emphasize:
- “production readiness & MLOps mindset”, or
- “XAI trust with SHAP explanations”.

## Credits
This project was built as part of the `Infotact Solutions` Production Machine Learning Assignments (Q4 2025).

