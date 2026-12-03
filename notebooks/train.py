import joblib
import sys
from pathlib import Path

import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    classification_report
)

from xgboost import XGBClassifier
from ucimlrepo import fetch_ucirepo

# --------------------------------
# 1. Import feature extraction
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import extract_features

# --------------------------------
# 2. Load dataset
# --------------------------------

print("Loading dataset...")

data = fetch_ucirepo(id=967)

df = pd.concat(
    [data.data.features, data.data.targets],
    axis=1
)

df = df[["URL", "Domain", "label"]].copy()
df["is_phishing"] = 1 - df["label"]

# --------------------------------
# 3. Feature extraction
# --------------------------------

print("Extracting features...")

X = pd.DataFrame(
    [extract_features(url) for url in df["URL"]]
)

y = df["is_phishing"].astype(int)

# --------------------------------
# 4. Group-based train/test split
# --------------------------------

print("Splitting by domain...")

gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    gss.split(X, y, groups=df["Domain"])
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# --------------------------------
# 5. Define models
# --------------------------------

models = {
    "LogisticRegression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),

    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        n_jobs=-1,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42
    )
}

# --------------------------------
# 6. Train and evaluate
# --------------------------------

results = []

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    accuracy = accuracy_score(
        y_test, predictions
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"\n{name} Classification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Legitimate", "Phishing"],
            zero_division=0
        )
    )

# --------------------------------
# 7. Compare models
# --------------------------------

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

# Save comparison
results_df.to_csv(
    PROJECT_ROOT / "models" / "model_comparison.csv",
    index=False
)


from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    average_precision_score
)

# --------------------------------
# 8. Save the trained XGBoost model
# --------------------------------

best_model = models["XGBoost"]

model_artifact = {
    "model": best_model,
    "feature_names": list(X.columns),
    "model_name": "XGBoost",
    "target_mapping": {
        0: "Legitimate",
        1: "Phishing"
    }
}

model_path = PROJECT_ROOT / "models" / "phishing_xgboost.joblib"

joblib.dump(model_artifact, model_path)

print("\nModel saved successfully!")
print("Location:", model_path)


import matplotlib.pyplot as plt

# Select best candidate
best = models["XGBoost"]

# Generate predictions
pred = best.predict(X_test)

# Generate probabilities
proba = best.predict_proba(X_test)[:, 1]

# Classification report
print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        pred,
        target_names=["Legitimate", "Phishing"]
    )
)

# Confusion matrix
cm = confusion_matrix(y_test, pred)

print("\nCONFUSION MATRIX")
print(cm)

# Plot confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Phishing"]
)

display.plot()
plt.title("XGBoost - Confusion Matrix")
plt.tight_layout()
plt.show()

# Additional metrics
print("ROC-AUC:", roc_auc_score(y_test, proba))

print(
    "PR-AUC:",
    average_precision_score(y_test, proba)
)

print("Exact confusion matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("Phishing precision:", tp / (tp + fp))
print("Phishing recall:", tp / (tp + fn))