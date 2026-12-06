import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

base = Path(__file__).resolve().parent.parent

# Load saved confusion matrices
data = np.load(
    base / "Results" / "confusion_matrices.npz"
)

graph_path = base / "Final_Graphs"
graph_path.mkdir(exist_ok=True)

models = [
    "Logistic Regression",
    "Linear SVM",
    "Polynomial SVM Degree 2",
    "Polynomial SVM Degree 3",
    "Decision Tree",
    "Random Forest"
]

noise_levels = [0.0, 0.1, 0.2, 0.3]

# Generate confusion matrices for each model
for model_name in models:

    file_name = model_name.lower().replace(" ", "_")

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    matrices = [
        data[f"{file_name}_noise_{sigma}"]
        for sigma in noise_levels
    ]

    max_value = max(cm.max() for cm in matrices)

    for ax, sigma, cm in zip(
        axes.flatten(), noise_levels, matrices
    ):

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=max_value,
            cbar=False,
            square=True,
            annot_kws={"size": 18},
            xticklabels=["Normal", "Faulty"],
            yticklabels=["Normal", "Faulty"],
            ax=ax
        )

        accuracy = np.trace(cm) / cm.sum()

        ax.set_title(
            f"Noise = {sigma} | Accuracy = {accuracy:.2%}",
            fontsize=13
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

    fig.suptitle(
        f"{model_name} - Confusion Matrices",
        fontsize=20,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.95],
        pad=3.0
    )

    plt.savefig(
        graph_path / f"03_confusion_{file_name}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"{model_name}: Confusion matrices saved.")

print("\nAll 24 confusion matrices saved successfully.")
