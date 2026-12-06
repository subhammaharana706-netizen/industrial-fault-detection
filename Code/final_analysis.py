import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    base / "Results" / "model_performance.csv"
)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1_Score",
    "ROC_AUC",
    "Balanced_Accuracy"
]

# 1. Complete model performance
print("\n========== COMPLETE MODEL PERFORMANCE ==========")
print(df.round(4).to_string(index=False))

# 2. Best model at each noise level
print("\n========== BEST MODEL AT EACH NOISE LEVEL ==========")

for sigma in [0.0, 0.1, 0.2, 0.3]:

    subset = df[df["Noise_Level"] == sigma]

    best = subset.sort_values(
        ["F1_Score", "Balanced_Accuracy"],
        ascending=False
    ).iloc[0]

    print(f"\nNoise Level: {sigma}")
    print("Best Model:", best["Model"])

    for metric in metrics:
        print(f"{metric}: {best[metric]:.2%}")

# 3. Average performance across all noise levels
average = df.groupby("Model")[metrics].mean()

average = average.sort_values(
    "F1_Score", ascending=False
)

print("\n========== AVERAGE PERFORMANCE ==========")
print((average * 100).round(2).to_string())

# 4. Accuracy degradation
accuracy = df.pivot(
    index="Model",
    columns="Noise_Level",
    values="Accuracy"
)

robustness = pd.DataFrame({
    "Clean_Accuracy": accuracy[0.0] * 100,
    "High_Noise_Accuracy": accuracy[0.3] * 100,
    "Accuracy_Drop": (accuracy[0.0] - accuracy[0.3]) * 100
})

robustness = robustness.sort_values(
    "Accuracy_Drop"
)

print("\n========== ACCURACY DEGRADATION ==========")
print(robustness.round(2).to_string())

# 5. Most robust model under noisy conditions
noisy = df[df["Noise_Level"] > 0]

ranking = noisy.groupby("Model")[metrics].mean()

ranking = ranking.sort_values(
    ["F1_Score", "Balanced_Accuracy"],
    ascending=False
)

print("\n========== ROBUSTNESS RANKING ==========")
print((ranking * 100).round(2).to_string())

best_model = ranking.index[0]

print("\n========== FINAL CONCLUSION ==========")

print("Most Robust Model:", best_model)

for metric in metrics:
    print(
        f"Average {metric}: "
        f"{ranking.loc[best_model, metric]:.2%}"
    )

# 6. Save final analysis
output = base / "Results"

average.to_csv(output / "average_performance.csv")

robustness.to_csv(output / "accuracy_degradation.csv")

ranking.to_csv(output / "robustness_ranking.csv")

print("\nFinal analysis completed successfully.")