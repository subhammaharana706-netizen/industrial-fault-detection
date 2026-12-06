import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

base = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    base / "Processed_Dataset" / "processed_dataset.csv"
)

graph_path = base / "Graphs"
graph_path.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# Class distribution
plt.figure(figsize=(8, 6))

ax = sns.countplot(
    data=df,
    x="Target",
    hue="Target",
    palette=["green", "red"],
    legend=False
)

for container in ax.containers:
    ax.bar_label(container, padding=5)

plt.xticks([0, 1], ["Normal", "Faulty"])
plt.title("Pump Fault Class Distribution")
plt.xlabel("Pump Condition")
plt.ylabel("Number of Records")
plt.ylim(0, 1250)
plt.tight_layout()

plt.savefig(
    graph_path / "01_class_distribution.png",
    dpi=300
)

plt.show()

print("Class distribution graph saved successfully.")

# STEP 7.2: Sensor Distribution Analysis

features = df.drop(columns=["Target"]).columns

# Generate histograms in groups of 12
for start in range(0, len(features), 12):

    selected = features[start:start + 12]

    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    axes = axes.flatten()

    for i, col in enumerate(selected):

        sns.histplot(
            data=df,
            x=col,
            kde=True,
            bins=30,
            color="steelblue",
            ax=axes[i]
        )

        axes[i].set_title(f"Distribution of {col}")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Frequency")

    # Hide unused subplots
    for j in range(len(selected), len(axes)):
        axes[j].axis("off")

    fig.suptitle(
        "Industrial Sensor Feature Distributions",
        fontsize=20,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    plt.savefig(
        graph_path / f"02_histogram_group_{start // 12 + 1}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

print("All 68 sensor histograms saved successfully.")

# STEP 7.3: Correlation Analysis

correlation = df.corr()

# 1. Complete correlation heatmap
plt.figure(figsize=(24, 20))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Complete Sensor Correlation Heatmap",
          fontsize=22, fontweight="bold")

plt.tight_layout()

plt.savefig(
    graph_path / "03_complete_correlation.png",
    dpi=300,
    facecolor="white"
)

plt.close()

# 2. Top 15 correlated features
target_corr = correlation["Target"].drop("Target")

top15 = target_corr.abs().nlargest(15).index.tolist()

selected = top15 + ["Target"]

plt.figure(figsize=(16, 12))

sns.heatmap(
    df[selected].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)

plt.title("Top 15 Features Correlation Heatmap",
          fontsize=18, fontweight="bold")

plt.tight_layout()

plt.savefig(
    graph_path / "04_top15_correlation.png",
    dpi=300,
    facecolor="white"
)

plt.close()

# 3. Top 20 features correlated with target
top20 = target_corr.loc[
    target_corr.abs().nlargest(20).index
].sort_values()

plt.figure(figsize=(12, 10))

colors = [
    "seagreen" if value > 0 else "indianred"
    for value in top20
]

plt.barh(top20.index, top20.values, color=colors)

plt.axvline(0, color="black", linewidth=1)

plt.title("Top 20 Features Correlated with Pump Faults",
          fontsize=16, fontweight="bold")

plt.xlabel("Correlation Coefficient")
plt.ylabel("Sensor Features")
plt.tight_layout()

plt.savefig(
    graph_path / "05_target_correlation.png",
    dpi=300,
    facecolor="white"
)

plt.close()

# Display correlation values
print("\n========== CORRELATION ANALYSIS ==========")

print("\nTop 15 Features Correlated with Target:")
print(target_corr.loc[top15].round(4))

print("\nAll 3 correlation graphs saved successfully.")