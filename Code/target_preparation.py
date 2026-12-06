import pandas as pd
import numpy as np
from pathlib import Path

# Load dataset
base = Path(__file__).resolve().parent.parent
df = pd.read_csv(base / "Dataset" / "dataset.csv")

# Create binary target
df["Target"] = (df["Pump_leakage"] != 0).astype(int)

# Remove identifiers and condition labels
drop_columns = [
    "Cycle_ID",
    "Cooler_condition_pct",
    "Valve_condition_pct",
    "Pump_leakage",
    "Accumulator_bar",
    "Stable_flag",
    "Fault_Label"
]

final_df = df.drop(columns=drop_columns)

# Validate dataset
print("\n========== FINAL TARGET PREPARATION ==========")

print("\nDataset Shape:")
print(final_df.shape)

print("\nInput Features:")
print(final_df.shape[1] - 1)

print("\nTarget Distribution:")
print(final_df["Target"].value_counts().sort_index())

print("\nTarget Percentage:")
print(final_df["Target"].value_counts(
    normalize=True
).sort_index() * 100)

print("\nMissing Values:")
print(final_df.isnull().sum().sum())

print("\nInfinite Values:")
print(np.isinf(final_df.to_numpy()).sum())

print("\nDuplicate Sensor Records:")
print(final_df.drop(columns="Target").duplicated().sum())

# Save processed dataset
output = base / "Processed_Dataset"
output.mkdir(exist_ok=True)

final_df.to_csv(
    output / "processed_dataset.csv",
    index=False
)

print("\nProcessed dataset saved successfully.")