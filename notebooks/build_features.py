
import sys
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

# Make src folder importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import extract_features

# Load dataset
data = fetch_ucirepo(id=967)

df = pd.concat(
    [data.data.features, data.data.targets],
    axis=1
)

df = df[["URL", "Domain", "label"]].copy()
df["is_phishing"] = 1 - df["label"]

# Extract URL features
X = pd.DataFrame(
    [extract_features(url) for url in df["URL"]]
)

# Target variable
y = df["is_phishing"].astype(int)

# Verify
print("Feature matrix shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeature names:")
print(X.columns.tolist())

print("\nFirst five feature rows:")
print(X.head())

print("\nMissing feature values:")
print(X.isnull().sum().sum())

print("\nTarget distribution:")
print(y.value_counts())



from sklearn.model_selection import GroupShuffleSplit

# Split dataset by domain
gss = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    gss.split(X, y, groups=df["Domain"])
)

# Create training and testing datasets
X_train = X.iloc[train_idx].copy()
X_test = X.iloc[test_idx].copy()

y_train = y.iloc[train_idx].copy()
y_test = y.iloc[test_idx].copy()

# Verify split
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Check domain overlap
train_domains = set(df["Domain"].iloc[train_idx])
test_domains = set(df["Domain"].iloc[test_idx])

print("Overlapping domains:", len(train_domains & test_domains))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())
