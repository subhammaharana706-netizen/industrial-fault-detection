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

# Evaluation metrics
metrics = {
    "Accuracy": "Accuracy",
    "Precision": "Precision",
    "Recall": "Recall",
    "F1_Score": "F1-score"
}

models = df["Model"].unique()

colors = [
    "blue", "green", "orange",
    "purple", "red", "brown"
]

markers = ["o", "s", "^", "D", "v", "P"]

# Create four comparison graphs
fig, axes = plt.subplots(2, 2, figsize=(18, 12))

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
            linewidth=2,
            markersize=7,
            label=model
        )

    ax.set_title(
        f"{title} Across Noise Levels",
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
    fontsize=11,
    frameon=True
)

fig.suptitle(
    "Classification Performance Under Different Noise Levels",
    fontsize=22,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0.08, 1, 0.95],
    pad=3.0
)

# Save final graph
plt.savefig(
    graph_path / "04_performance_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close(fig)

print("\nPerformance comparison graph saved successfully.")