import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score
)

# Load dataset
base = Path(__file__).resolve().parent.parent
df = pd.read_csv(base / "Dataset" / "dataset.csv")

# Exclude labels and identifiers
exclude = [
    "Cycle_ID",
    "Cooler_condition_pct",
    "Valve_condition_pct",
    "Pump_leakage",
    "Accumulator_bar",
    "Stable_flag",
    "Fault_Label"
]

X = df.drop(columns=exclude)

# Define binary fault targets
targets = {
    "Original": df["Fault_Label"],
    "Cooler": (df["Cooler_condition_pct"] != 100).astype(int),
    "Valve": (df["Valve_condition_pct"] != 100).astype(int),
    "Pump": (df["Pump_leakage"] != 0).astype(int),
    "Accumulator": (df["Accumulator_bar"] != 130).astype(int)
}

# Group nearby cycles to reduce leakage
groups = (df["Cycle_ID"] - 1) // 20

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        )
    ),

    "SVM": make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            class_weight="balanced"
        )
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []

print("\n========== FEASIBILITY TEST ==========")
print("Total records:", len(df))
print("Input features:", X.shape[1])

for target_name, y in targets.items():

    print(f"\nTesting target: {target_name}")
    print(y.value_counts().sort_index())

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    for model_name, model in models.items():

        fold_results = []

        for train_idx, test_idx in cv.split(X, y, groups):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            if y_train.nunique() < 2 or y_test.nunique() < 2:
                continue

            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            if hasattr(model, "decision_function"):
                scores = model.decision_function(X_test)
            else:
                scores = model.predict_proba(X_test)[:, 1]

            fold_results.append({
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(
                    y_test, pred, average="macro",
                    zero_division=0
                ),
                "Recall": recall_score(
                    y_test, pred, average="macro",
                    zero_division=0
                ),
                "F1": f1_score(
                    y_test, pred, average="macro",
                    zero_division=0
                ),
                "Balanced Accuracy": balanced_accuracy_score(
                    y_test, pred
                ),
                "ROC-AUC": roc_auc_score(y_test, scores)
            })

        if fold_results:

            result = pd.DataFrame(fold_results).mean().to_dict()

            result["Target"] = target_name
            result["Model"] = model_name
            result["Valid Folds"] = len(fold_results)

            results.append(result)

            print(model_name, "- Completed")

        else:
            print(model_name, "- Insufficient class coverage")

# Display results
results_df = pd.DataFrame(results)

columns = [
    "Target", "Model", "Accuracy", "Precision",
    "Recall", "F1", "Balanced Accuracy",
    "ROC-AUC", "Valid Folds"
]

results_df = results_df[columns]

print("\n========== FINAL RESULTS ==========")
print(results_df.round(4).to_string(index=False))

# Save results
output = base / "Results"
output.mkdir(exist_ok=True)

results_df.to_csv(
    output / "feasibility_results.csv",
    index=False
)

print("\nResults saved successfully.")