import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parent.parent

# Load model performance results
df = pd.read_csv(
    base / "Results" / "model_performance.csv"
)

graph_path = base / "Final_Graphs"
graph_path.mkdir(exist_ok=True)

# Select SVM models
models = [
    "Linear SVM",
    "Polynomial SVM Degree 2",
    "Polynomial SVM Degree 3"
]

metrics = {
    "Accuracy": "Accuracy",
    "Precision": "Precision",
    "Recall": "Recall",
    "F1_Score": "F1-score"
}

colors = ["green", "orange", "purple"]
markers = ["s", "^", "D"]

# Create comparison graphs
fig, axes = plt.subplots(2, 2, figsize=(16, 11))

for ax, (metric, title) in zip(
    axes.flatten(), metrics.items()
):

    for model, color, marker in zip(
        models, colors, markers
    ):

        model_data = df[
            df["Model"] == model
        ].sort_values("Noise_Level")

        ax.plot(
            model_data["Noise_Level"],
            model_data[metric] * 100,
            color=color,
            marker=marker,
            linewidth=2.5,
            markersize=8,
            label=model
        )

    ax.set_title(
        f"SVM {title} Comparison",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel("Gaussian Noise Level (Sigma)")
    ax.set_ylabel(f"{title} (%)")

    ax.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax.set_ylim(0, 105)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3
    )

# Common legend
handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    ncol=3,
    fontsize=12
)

fig.suptitle(
    "Linear vs Polynomial SVM Performance Comparison",
    fontsize=21,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0.08, 1, 0.94],
    pad=3.5
)

# Save graph
plt.savefig(
    graph_path / "05_svm_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

# Display SVM performance
svm_results = df[df["Model"].isin(models)]

print("\n========== SVM PERFORMANCE COMPARISON ==========")

print(
    svm_results[
        ["Model", "Noise_Level", "Accuracy",
         "Precision", "Recall", "F1_Score", "ROC_AUC"]
    ].round(4).to_string(index=False)
)

print("\nSVM comparison graph saved successfully.")