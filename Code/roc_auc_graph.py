import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.metrics import roc_curve, auc

base = Path(__file__).resolve().parent.parent

data = np.load(
    base / "Processed_Dataset" / "noisy_datasets.npz"
)

y_test = data["y_test"]

models = [
    "Logistic Regression",
    "Linear SVM",
    "Polynomial SVM Degree 2",
    "Polynomial SVM Degree 3",
    "Decision Tree",
    "Random Forest"
]

noise_levels = [0.0, 0.1, 0.2, 0.3]

colors = [
    "blue", "green", "orange",
    "purple", "red", "brown"
]

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

for ax, sigma in zip(axes.flatten(), noise_levels):

    X_test = data[f"noise_{sigma}"]

    for model_name, color in zip(models, colors):

        file_name = model_name.lower().replace(" ", "_")

        model = joblib.load(
            base / "Saved_Models" / f"{file_name}.pkl"
        )

        if hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        else:
            y_score = model.predict_proba(X_test)[:, 1]

        fpr, tpr, thresholds = roc_curve(y_test, y_score)

        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr, tpr,
            color=color,
            linewidth=2,
            label=f"{model_name} (AUC = {roc_auc:.4f})"
        )

    ax.plot(
        [0, 1], [0, 1],
        "k--",
        label="Random Classifier"
    )

    ax.set_title(
        f"ROC Curve - Noise Level {sigma}",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

fig.suptitle(
    "ROC-AUC Comparison Across Gaussian Noise Levels",
    fontsize=22,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95], pad=3)

plt.savefig(
    base / "Final_Graphs" / "07_roc_auc_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("ROC-AUC comparison graph saved successfully.")