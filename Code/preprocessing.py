import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

base = Path(__file__).resolve().parent.parent

# Load datasets
df = pd.read_csv(
    base / "Processed_Dataset" / "processed_dataset.csv"
)

original = pd.read_csv(
    base / "Dataset" / "dataset.csv"
)

# Separate features and target
X = df.drop(columns=["Target"])
y = df["Target"]

# Verify dataset alignment
assert len(df) == len(original)

assert np.array_equal(
    y.to_numpy(),
    (original["Pump_leakage"] != 0).astype(int).to_numpy()
)

# Group records by experimental conditions
condition_columns = [
    "Cooler_condition_pct",
    "Valve_condition_pct",
    "Pump_leakage",
    "Accumulator_bar"
]

groups = original.groupby(condition_columns).ngroup()

# Train-test split
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(cv.split(X, y, groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

# Verify both classes are present
assert y_train.nunique() == 2
assert y_test.nunique() == 2

# Verify no group overlap
assert not set(groups.iloc[train_idx]).intersection(
    groups.iloc[test_idx]
)

# Feature standardization
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Display results
print("\n========== DATA PREPROCESSING ==========")

print("\nTotal Records:", len(df))
print("Total Features:", X.shape[1])

print("\nTraining Data Shape:", X_train_scaled.shape)
print("Testing Data Shape:", X_test_scaled.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting Target Distribution:")
print(y_test.value_counts().sort_index())

print("\nFirst 5 Standardized Features:")
print(X_train_scaled[0][:5])

print("\nTraining Feature Mean:")
print(np.round(X_train_scaled.mean(axis=0)[:5], 4))

print("\nTraining Feature Standard Deviation:")
print(np.round(X_train_scaled.std(axis=0)[:5], 4))

# Save preprocessed data
output = base / "Processed_Dataset"
output.mkdir(exist_ok=True)

np.savez(
    output / "train_test_data.npz",
    X_train=X_train_scaled,
    X_test=X_test_scaled,
    y_train=y_train.to_numpy(),
    y_test=y_test.to_numpy(),
    train_idx=train_idx,
    test_idx=test_idx
)

# Save scaler
model_path = base / "Saved_Models"
model_path.mkdir(exist_ok=True)

joblib.dump(
    scaler,
    model_path / "standard_scaler.pkl"
)

print("\nPreprocessing completed successfully.")
print("Train-test data and scaler saved.")