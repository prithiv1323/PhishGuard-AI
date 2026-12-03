
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import extract_features

# Load saved model
artifact = joblib.load(
    PROJECT_ROOT / "models" / "phishing_xgboost.joblib"
)

model = artifact["model"]
feature_names = artifact["feature_names"]

# Test URL
url = "https://www.google.com"

# Extract features
features = extract_features(url)

X_new = pd.DataFrame([features])[feature_names]

# Predict
prediction = model.predict(X_new)[0]

probability = model.predict_proba(X_new)[0][1]

# Display result
print("URL:", url)

if prediction == 1:
    print("Prediction: PHISHING")
else:
    print("Prediction: LEGITIMATE")

print(f"Phishing probability: {probability:.4f}")
