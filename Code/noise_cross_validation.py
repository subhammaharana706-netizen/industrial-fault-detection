import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score
)

base = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    base / "Processed_Dataset" / "processed_dataset.csv"
)

original = pd.read_csv(
    base / "Dataset" / "dataset.csv"
)

X = df.drop(columns=["Target"]).to_numpy()
y = df["Target"].to_numpy()

# Verify dataset alignment
assert len(df) == len(original)

assert np.array_equal(
    y,
    (original["Pump_leakage"] != 0).astype(int).to_numpy()
)

# Experimental groups
groups = original.groupby([
    "Cooler_condition_pct",
    "Valve_condition_pct",
    "Pump_leakage",
    "Accumulator_bar"
]).ngroup().to_numpy()

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

noise_levels = [0.0, 0.1, 0.2, 0.3]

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

results = []

print("\n========== NOISE CROSS-VALIDATION ==========")

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y, groups), start=1
):

    print(f"\n========== FOLD {fold}/5 ==========")

    # Verify no experimental group overlap
    assert len(np.intersect1d(
        groups[train_idx], groups[test_idx]
    )) == 0

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    assert len(np.unique(y_train)) == 2
    assert len(np.unique(y_test)) == 2

    # Standardization inside each fold
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Generate reproducible Gaussian noise
    rng = np.random.default_rng(42 + fold)

    base_noise = rng.normal(
        0, 1, X_test.shape
    )

    noisy_datasets = {
        sigma: X_test + sigma * base_noise
        for sigma in noise_levels
    }

    for name, estimator in models.items():

        model = clone(estimator)

        # Train using clean training data
        model.fit(X_train, y_train)

        train_accuracy = model.score(
            X_train, y_train
        )

        for sigma in noise_levels:

            X_noisy = noisy_datasets[sigma]

            y_pred = model.predict(X_noisy)

            if hasattr(model, "decision_function"):
                y_score = model.decision_function(X_noisy)
            else:
                y_score = model.predict_proba(X_noisy)[:, 1]

            results.append({
                "Fold": fold,
                "Model": name,
                "Noise_Level": sigma,

                "Training_Accuracy":
                    train_accuracy * 100,

                "Accuracy":
                    accuracy_score(y_test, y_pred) * 100,

                "Precision":
                    precision_score(
                        y_test, y_pred, zero_division=0
                    ) * 100,

                "Recall":
                    recall_score(
                        y_test, y_pred, zero_division=0
                    ) * 100,

                "F1_Score":
                    f1_score(
                        y_test, y_pred, zero_division=0
                    ) * 100,

                "ROC_AUC":
                    roc_auc_score(y_test, y_score) * 100,

                "Balanced_Accuracy":
                    balanced_accuracy_score(
                        y_test, y_pred
                    ) * 100
            })

        print(f"{name}: Completed")

results_df = pd.DataFrame(results)

assert len(results_df) == 120

# Save all 120 evaluation results
results_df.to_csv(
    base / "Results" / "noise_cv_detailed.csv",
    index=False
)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "Balanced_Accuracy"
]

# Average results across five folds
summary = results_df.groupby(
    ["Model", "Noise_Level"]
)[metrics].mean().reset_index()

# Calculate accuracy standard deviation
accuracy_sd = results_df.groupby(
    ["Model", "Noise_Level"]
)["Accuracy"].std(ddof=0).reset_index(
    name="Accuracy_SD"
)

summary = summary.merge(
    accuracy_sd,
    on=["Model", "Noise_Level"]
)

summary.to_csv(
    base / "Results" / "noise_cv_summary.csv",
    index=False
)

print("\n========== AVERAGE PERFORMANCE ==========")

print(summary.round(2).to_string(index=False))

# Ranking under noisy conditions only
ranking = summary[
    summary["Noise_Level"] > 0
].groupby("Model")[metrics].mean()

ranking = ranking.sort_values(
    by=["F1_Score", "Balanced_Accuracy"],
    ascending=False
)

ranking.to_csv(
    base / "Results" / "noise_cv_ranking.csv"
)

print("\n========== FINAL ROBUSTNESS RANKING ==========")

print(ranking.round(2).to_string())

best_model = ranking.index[0]

print("\n========== FINAL CONCLUSION ==========")

print("Total evaluations:", len(results_df))
print("Most Robust Model:", best_model)

for metric in metrics:
    print(
        f"{metric}: "
        f"{ranking.loc[best_model, metric]:.2f}%"
    )

# Generate cross-validation comparison graph
fig, axes = plt.subplots(
    2, 3, figsize=(20, 12)
)

for ax, metric in zip(axes.flatten(), metrics):

    for name in models:

        model_data = summary[
            summary["Model"] == name
        ].sort_values("Noise_Level")

        ax.plot(
            model_data["Noise_Level"],
            model_data[metric],
            marker="o",
            linewidth=2,
            label=name
        )

    ax.set_title(metric, fontweight="bold")
    ax.set_xlabel("Gaussian Noise Level")
    ax.set_ylabel("Percentage (%)")
    ax.set_xticks(noise_levels)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

fig.suptitle(
    "5-Fold Cross-Validation Under Different Noise Levels",
    fontsize=22,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95],
    pad=3
)

plt.savefig(
    base / "Final_Graphs" / "08_noise_cross_validation.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("\nGraph saved successfully.")
print("Noise cross-validation completed successfully.")
