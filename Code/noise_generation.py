import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parent.parent

# Load standardized data
data = np.load(
    base / "Processed_Dataset" / "train_test_data.npz"
)

X_train = data["X_train"]
X_test = data["X_test"]
y_train = data["y_train"]
y_test = data["y_test"]

# Gaussian noise levels
noise_levels = [0.0, 0.1, 0.2, 0.3]

# Reproducible Gaussian noise
rng = np.random.default_rng(42)
base_noise = rng.normal(0, 1, X_test.shape)

noisy_datasets = {}

print("\n========== GAUSSIAN NOISE GENERATION ==========")

for sigma in noise_levels:

    noise = sigma * base_noise
    X_noisy = X_test + noise

    noisy_datasets[f"noise_{sigma}"] = X_noisy

    print(f"\nNoise Level: {sigma}")
    print("Dataset Shape:", X_noisy.shape)
    print("Noise Mean:", round(noise.mean(), 4))
    print("Noise Std:", round(noise.std(), 4))
    print("First Sample:", X_noisy[0][:5].round(4))

# Save noisy datasets
np.savez(
    base / "Processed_Dataset" / "noisy_datasets.npz",
    **noisy_datasets,
    X_train=X_train,
    y_train=y_train,
    y_test=y_test
)

# Required visualization 2
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

colors = ["green", "blue", "orange", "red"]

sample_count = min(100, len(X_test))

for ax, sigma, color in zip(
    axes.flatten(), noise_levels, colors
):

    ax.plot(
        X_test[:sample_count, 0],
        color="gray",
        linestyle="--",
        alpha=0.6,
        label="Clean Signal"
    )

    ax.plot(
        noisy_datasets[f"noise_{sigma}"][:sample_count, 0],
        color=color,
        label=f"Noise Level {sigma}"
    )

    ax.set_title(f"Gaussian Noise: Sigma = {sigma}")
    ax.set_xlabel("Test Sample")
    ax.set_ylabel("Standardized Sensor Value")
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Sensor Data Under Different Gaussian Noise Levels",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

# Save final graph
graph_path = base / "Final_Graphs"
graph_path.mkdir(exist_ok=True)

plt.savefig(
    graph_path / "02_noise_level_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

print("\nAll noisy datasets saved successfully.")
print("Noise comparison graph saved successfully.")