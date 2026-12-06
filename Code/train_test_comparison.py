import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parent.parent

# Load performance results
df = pd.read_csv(
    base / "Results" / "model_performance.csv"
)

graph_path = base / "Final_Graphs"
graph_path.mkdir(exist_ok=True)

noise_levels = [0.0, 0.1, 0.2, 0.3]

models = [
    "Logistic Regression",
    "Linear SVM",
    "Polynomial SVM Degree 2",
    "Polynomial SVM Degree 3",
    "Decision Tree",
    "Random Forest"
]

short_names = [
    "Logistic\nRegression",
    "Linear\nSVM",
    "Polynomial\nSVM D2",
    "Polynomial\nSVM D3",
    "Decision\nTree",
    "Random\nForest"
]

x = np.arange(len(models))
width = 0.35

fig, axes = plt.subplots(2, 2, figsize=(20, 13))

for ax, sigma in zip(axes.flatten(), noise_levels):

    subset = df[
        df["Noise_Level"] == sigma
    ].set_index("Model").loc[models]

    train_acc = subset["Training_Accuracy"] * 100
    test_acc = subset["Accuracy"] * 100

    bars1 = ax.bar(
        x - width / 2,
        train_acc,
        width,
        color="steelblue",
        label="Training Accuracy"
    )

    bars2 = ax.bar(
        x + width / 2,
        test_acc,
        width,
        color="darkorange",
        label="Testing Accuracy"
    )

    ax.bar_label(
        bars1, fmt="%.1f", padding=3, fontsize=9
    )

    ax.bar_label(
        bars2, fmt="%.1f", padding=3, fontsize=9
    )

    ax.set_title(
        f"Gaussian Noise Level = {sigma}",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=10)

    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 112)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)
    ax.legend(loc="lower right")

fig.suptitle(
    "Training vs Testing Accuracy Under Different Noise Levels",
    fontsize=22,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.95],
    pad=3.5
)

plt.savefig(
    graph_path / "06_train_test_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

# Calculate accuracy gap
df["Accuracy_Gap"] = (
    df["Training_Accuracy"] - df["Accuracy"]
) * 100

print("\n========== TRAINING VS TESTING ACCURACY ==========")

print(
    df[
        ["Model", "Noise_Level", "Training_Accuracy",
         "Accuracy", "Accuracy_Gap"]
    ].round(4).to_string(index=False)
)

print("\nTraining vs testing comparison saved successfully.")