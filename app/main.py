import shap
import sys
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ------------------------------------
# 1. Project paths
# ------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import extract_features

MODEL_PATH = PROJECT_ROOT / "models" / "phishing_xgboost.joblib"

# ------------------------------------
# 2. Load saved model
# ------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
feature_names = artifact["feature_names"]
# Initialize SHAP explainer once
explainer = shap.TreeExplainer(model)

# ------------------------------------
# 3. Initialize FastAPI
# ------------------------------------

app = FastAPI(
    title="Phishing URL Detection API",
    description="ML-powered phishing URL classification API",
    version="1.0.0"
)

# ------------------------------------
# 4. Request schema
# ------------------------------------

class URLRequest(BaseModel):
    url: str = Field(
        min_length=1,
        max_length=2048,
        description="URL to analyze"
    )

# ------------------------------------
# 5. Health endpoint
# ------------------------------------

@app.get("/")
def home():
    return {
        "message": "Phishing Detection API is running",
        "model": "XGBoost"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

# ------------------------------------
# 6. Prediction endpoint
# ------------------------------------

@app.post("/predict")
def predict_url(request: URLRequest):

    url = request.url.strip()

    if not url:
        raise HTTPException(
            status_code=400,
            detail="URL cannot be empty"
        )

    # Validate that a hostname exists.
    parsed = urlparse(
        url if "://" in url else "http://" + url
    )

    if not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="Invalid URL: hostname not found"
        )

    try:
        # Extract numerical features
        features = extract_features(url)

        # Preserve training feature order
        X_new = pd.DataFrame(
            [features]
        )[feature_names]

        # Predict class
        prediction = int(model.predict(X_new)[0])

        # Get phishing probability
        probability = float(
            model.predict_proba(X_new)[0][1]
        )

        # Convert prediction into readable label
        result = (
            "Phishing" if prediction == 1
            else "Legitimate"
        )

        return {
            "url": url,
            "prediction": result,
            "is_phishing": prediction,
            "phishing_probability": round(
                probability, 4
            ),
            "model": "XGBoost"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/explain")
def explain_url(request: URLRequest):

    url = request.url.strip()

    parsed = urlparse(
        url if "://" in url else "http://" + url
    )

    if not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail="Invalid URL"
        )

    try:
        # Extract features
        features = extract_features(url)

        X_new = pd.DataFrame(
            [features]
        )[feature_names]

        # Get SHAP explanation
        explanation = explainer(X_new)

        values = explanation.values[0]

        # Rank contributions
        contributions = []

        for name, value, shap_value in zip(
            feature_names,
            X_new.iloc[0].values,
            values
        ):

            contributions.append({
                "feature": name,
                "feature_value": float(value),
                "shap_value": float(shap_value),
                "absolute_shap": abs(float(shap_value))
            })

        contributions.sort(
            key=lambda item: item["absolute_shap"],
            reverse=True
        )

        prediction = int(model.predict(X_new)[0])

        return {
            "url": url,
            "prediction": (
                "Phishing" if prediction == 1
                else "Legitimate"
            ),
            "explanation_space": "raw_model_output",
            "top_features": contributions[:10]
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Explanation failed: {str(e)}"
        )
