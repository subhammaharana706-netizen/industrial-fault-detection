import numpy as np
import pandas as pd
import joblib
from pathlib import Path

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
    confusion_matrix,
    balanced_accuracy_score
)

# Load dataset
base = Path(__file__).resolve().parent.parent

data = np.load(
    base / "Processed_Dataset" / "noisy_datasets.npz"
)

X_train = data["X_train"]
y_train = data["y_train"]
y_test = data["y_test"]

noise_levels = [0.0, 0.1, 0.2, 0.3]

# Define six classification models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Linear SVM": SVC(
        kernel="linear",
        random_state=42
    ),

    "Polynomial SVM Degree 2": SVC(
        kernel="poly",
        degree=2,
        random_state=42
    ),

    "Polynomial SVM Degree 3": SVC(
        kernel="poly",
        degree=3,
        random_state=42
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

# Create output folders
model_path = base / "Saved_Models"
model_path.mkdir(exist_ok=True)

result_path = base / "Results"
result_path.mkdir(exist_ok=True)

results = []
confusion_matrices = {}

print("\n========== MODEL TRAINING ==========")

# Train each model
for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)

    train_accuracy = accuracy_score(
        y_train, train_pred
    )

    # Save trained model
    file_name = model_name.lower().replace(" ", "_")

    joblib.dump(
        model,
        model_path / f"{file_name}.pkl"
    )

    # Evaluate at different noise levels
    for sigma in noise_levels:

        X_test = data[f"noise_{sigma}"]

        y_pred = model.predict(X_test)

        if hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        else:
            y_score = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        roc_auc = roc_auc_score(y_test, y_score)

        balanced_acc = balanced_accuracy_score(
            y_test, y_pred
        )

        cm = confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        )

        confusion_matrices[
            f"{file_name}_noise_{sigma}"
        ] = cm

        results.append({
            "Model": model_name,
            "Noise_Level": sigma,
            "Training_Accuracy": train_accuracy,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1,
            "ROC_AUC": roc_auc,
            "Balanced_Accuracy": balanced_acc
        })

        print(
            f"Noise: {sigma} | "
            f"Accuracy: {accuracy:.4f} | "
            f"F1: {f1:.4f} | "
            f"ROC-AUC: {roc_auc:.4f}"
        )

# Convert results into DataFrame
results_df = pd.DataFrame(results)

# Save evaluation results
results_df.to_csv(
    result_path / "model_performance.csv",
    index=False
)

# Save confusion matrices
np.savez(
    result_path / "confusion_matrices.npz",
    **confusion_matrices
)

# Display complete performance table
print("\n========== FINAL MODEL PERFORMANCE ==========")

print(results_df.round(4).to_string(index=False))

# Accuracy comparison table
print("\n========== ACCURACY COMPARISON ==========")

accuracy_table = results_df.pivot(
    index="Model",
    columns="Noise_Level",
    values="Accuracy"
)

print(accuracy_table.round(4))

# Average performance across noise levels
print("\n========== AVERAGE MODEL PERFORMANCE ==========")

average_results = results_df.groupby("Model")[
    ["Accuracy", "Precision", "Recall",
     "F1_Score", "ROC_AUC", "Balanced_Accuracy"]
].mean().sort_values("F1_Score", ascending=False)

print(average_results.round(4))

print("\nAll six models trained successfully.")
print("Performance results and models saved.")