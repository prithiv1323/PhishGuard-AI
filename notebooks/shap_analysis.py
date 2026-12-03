
import sys
from pathlib import Path

import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import GroupShuffleSplit

# ----------------------------------
# 1. Project paths
# ----------------------------------

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from features import extract_features

# ----------------------------------
# 2. Load saved XGBoost model
# ----------------------------------

artifact = joblib.load(
    ROOT / "models" / "phishing_xgboost.joblib"
)

model = artifact["model"]
feature_names = artifact["feature_names"]

print("Model loaded successfully")

# ----------------------------------
# 3. Load dataset
# ----------------------------------

print("Loading dataset...")

data = fetch_ucirepo(id=967)

df = pd.concat(
    [data.data.features, data.data.targets],
    axis=1
)

df = df[["URL", "Domain", "label"]].copy()
df["is_phishing"] = 1 - df["label"]

# ----------------------------------
# 4. Extract features
# ----------------------------------

print("Extracting features...")

X = pd.DataFrame(
    [extract_features(url) for url in df["URL"]]
)[feature_names]

y = df["is_phishing"].astype(int)

# ----------------------------------
# 5. Reproduce the domain split
# ----------------------------------

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    gss.split(X, y, groups=df["Domain"])
)

X_test = X.iloc[test_idx]

# Explain a reproducible sample of test URLs
X_sample = X_test.sample(
    n=min(1000, len(X_test)),
    random_state=42
)

print("Sample size:", len(X_sample))

# ----------------------------------
# 6. Create SHAP explainer
# ----------------------------------

print("Calculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer(X_sample)

print("SHAP calculation completed")

# ----------------------------------
# 7. Create output directory
# ----------------------------------

output_dir = ROOT / "reports"
output_dir.mkdir(exist_ok=True)

# ----------------------------------
# 8. Global feature importance
# ----------------------------------

plt.figure()

shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.title("Global SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    output_dir / "shap_global_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ----------------------------------
# 9. SHAP summary plot
# ----------------------------------

plt.figure()

shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Summary Plot")

plt.tight_layout()

plt.savefig(
    output_dir / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ----------------------------------
# 10. Explain one URL
# ----------------------------------

single_url = X_sample.iloc[[0]]

single_explanation = explainer(single_url)

print("\nIndividual URL features:")
print(single_url)

print("\nSHAP contributions:")

contributions = pd.DataFrame({
    "feature": feature_names,
    "feature_value": single_url.iloc[0].values,
    "shap_value": single_explanation.values[0]
})

contributions["absolute_shap"] = (
    contributions["shap_value"].abs()
)

contributions = contributions.sort_values(
    "absolute_shap",
    ascending=False
)

print(contributions.head(10).to_string(index=False))

# Save explanation
contributions.to_csv(
    output_dir / "individual_shap_explanation.csv",
    index=False
)

print("\nSHAP reports saved successfully!")
