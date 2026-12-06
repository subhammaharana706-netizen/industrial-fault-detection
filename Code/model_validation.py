import pandas as pd
import numpy as np
from pathlib import Path

base = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    base / "Processed_Dataset" / "processed_dataset.csv"
)

original = pd.read_csv(base / "Dataset" / "dataset.csv")

data = np.load(
    base / "Processed_Dataset" / "train_test_data.npz"
)

train_idx = data["train_idx"]
test_idx = data["test_idx"]

print("\n========== DATA LEAKAGE VERIFICATION ==========")

# Check feature columns
X = df.drop(columns=["Target"])

print("Total features:", X.shape[1])

excluded_columns = [
    "Cycle_ID",
    "Cooler_condition_pct",
    "Valve_condition_pct",
    "Pump_leakage",
    "Accumulator_bar",
    "Stable_flag",
    "Fault_Label",
    "Target"
]

leaked_columns = [
    col for col in excluded_columns if col in X.columns
]

print("Leaked columns:", leaked_columns)

# Check training and testing overlap
overlap = np.intersect1d(train_idx, test_idx)

print("Training samples:", len(train_idx))
print("Testing samples:", len(test_idx))
print("Overlapping samples:", len(overlap))

# Check experimental group overlap
groups = original.groupby([
    "Cooler_condition_pct",
    "Valve_condition_pct",
    "Pump_leakage",
    "Accumulator_bar"
]).ngroup().to_numpy()

group_overlap = np.intersect1d(
    groups[train_idx], groups[test_idx]
)

print("Overlapping experimental groups:", len(group_overlap))

# Check duplicate sensor records across splits
train_hash = pd.util.hash_pandas_object(
    X.iloc[train_idx], index=False
)

test_hash = pd.util.hash_pandas_object(
    X.iloc[test_idx], index=False
)

duplicate_overlap = np.intersect1d(train_hash, test_hash)

print("Shared sensor record hashes:", len(duplicate_overlap))

# Final result
if (
    len(leaked_columns) == 0
    and len(overlap) == 0
    and len(group_overlap) == 0
    and len(duplicate_overlap) == 0
):
    print("\nPASS: No leakage detected by these checks.")
else:
    print("\nWARNING: Possible data leakage detected.")

print("\nData leakage verification completed.")