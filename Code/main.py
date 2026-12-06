import pandas as pd
from pathlib import Path

path = Path(__file__).resolve().parent.parent / "Dataset" / "dataset.csv"
df = pd.read_csv(path)

print("\n--- DATASET INSPECTION ---")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

# STEP 4: Fault Label Analysis

print("\n========== FAULT LABEL ANALYSIS ==========")

print("\nFault Label Distribution:")
print(df["Fault_Label"].value_counts().sort_index())

print("\nFault Label Percentage:")
print(df["Fault_Label"].value_counts(
    normalize=True
).sort_index() * 100)

# Individual component conditions
condition_columns = [
    "Cooler_condition_pct",
    "Valve_condition_pct",
    "Pump_leakage",
    "Accumulator_bar",
    "Stable_flag"
]

for col in condition_columns:
    print(f"\n{col} Distribution:")
    print(df[col].value_counts().sort_index())

# STEP 4: Fault Label Analysis

print("\n========== FAULT LABEL ANALYSIS ==========")

print("\nFault Label Distribution:")
print(df["Fault_Label"].value_counts().sort_index())

print("\nFault Label Percentage:")
print(df["Fault_Label"].value_counts(
    normalize=True
).sort_index() * 100)

condition_columns = [
    "Cooler_condition_pct",
    "Valve_condition_pct",
    "Pump_leakage",
    "Accumulator_bar",
    "Stable_flag"
]

for col in condition_columns:
    print(f"\n{col} Distribution:")
    print(df[col].value_counts().sort_index())

