import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

base = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    base / "Processed_Dataset" / "processed_dataset.csv"
)

original = pd.read_csv(base / "Dataset" / "dataset.csv")

X = df.drop(columns=["Target"])
y = df["Target"]

# Verify dataset alignment
assert len(df) == len(original)
assert np.array_equal(
    y.to_numpy(),
    (original["Pump_leakage"] != 0).astype(int).to_numpy()
)

# Experimental groups
groups = original.groupby([
    "Cooler_condition_pct",
    "Valve_condition_pct",
    "Pump_leakage",
    "Accumulator_bar"
]).ngroup().to_numpy()

# Five-fold grouped cross-validation
cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

splits = list(cv.split(X, y, groups))

# Verify each fold
for train_idx, test_idx in splits:
    assert len(np.intersect1d(
        groups[train_idx], groups[test_idx]
    )) == 0

    assert y.iloc[train_idx].nunique() == 2
    assert y.iloc[test_idx].nunique() == 2

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000, random_state=42
    ),

    "Linear SVM": SVC(kernel="linear"),

    "Polynomial SVM Degree 2": SVC(
        kernel="poly", degree=2
    ),

    "Polynomial SVM Degree 3": SVC(
        kernel="poly", degree=3
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}

scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "balanced_accuracy"
]

results = []

print("\n========== 5-FOLD CROSS-VALIDATION ==========")

for name, model in models.items():

    print(f"\nValidating: {name}")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=splits,
        scoring=scoring,
        return_train_score=True,
        error_score="raise"
    )

    result = {
        "Model": name,
        "Training_Accuracy":
            scores["train_accuracy"].mean() * 100,

        "Accuracy":
            scores["test_accuracy"].mean() * 100,

        "Accuracy_SD":
            scores["test_accuracy"].std() * 100,

        "Precision":
            scores["test_precision"].mean() * 100,

        "Recall":
            scores["test_recall"].mean() * 100,

        "F1_Score":
            scores["test_f1"].mean() * 100,

        "ROC_AUC":
            scores["test_roc_auc"].mean() * 100,

        "Balanced_Accuracy":
            scores["test_balanced_accuracy"].mean() * 100
    }

    results.append(result)

    print(
        "Fold accuracies:",
        np.round(scores["test_accuracy"] * 100, 2)
    )

    print(f"Mean Accuracy: {result['Accuracy']:.2f}%")
    print(f"Accuracy SD: {result['Accuracy_SD']:.2f}")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Score",
    ascending=False
)

print("\n========== CROSS-VALIDATION RESULTS ==========")

print(results_df.round(2).to_string(index=False))

results_df.to_csv(
    base / "Results" / "cross_validation_results.csv",
    index=False
)

print("\nCross-validation completed successfully.")