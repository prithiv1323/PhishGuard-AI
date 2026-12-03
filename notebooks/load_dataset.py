
import pandas as pd
from ucimlrepo import fetch_ucirepo

# Step 1: Download dataset
data = fetch_ucirepo(id=967)

# Step 2: Combine features and target
df = pd.concat(
    [data.data.features, data.data.targets],
    axis=1
)

# Step 3: Select required columns
df = df[["URL", "Domain", "label"]].copy()

# Step 4: Reverse labels
df["is_phishing"] = 1 - df["label"]

# Step 5: Check dataset
print("Dataset shape:", df.shape)

print("\nClass distribution:")
print(df["is_phishing"].value_counts())

print("\nFirst five records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())
