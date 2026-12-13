import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight

root = Path(__file__).resolve().parent.parent
outputs = root / "outputs"
figures = root / "figures"

figures.mkdir(exist_ok=True)

# Load training labels only
y_train = np.load(outputs / "y_Training.npy")

classes, counts = np.unique(
    y_train,
    return_counts=True
)

legitimate = int(np.sum(y_train == 0))
fraudulent = int(np.sum(y_train == 1))

imbalance_ratio = legitimate / fraudulent

# Calculate balanced class weights
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(label): float(weight)
    for label, weight in zip(classes, weights)
}

print("=" * 65)
print("CLASS IMBALANCE ANALYSIS")
print("=" * 65)

print("Total training records:", len(y_train))
print("Legitimate transactions:", legitimate)
print("Fraudulent transactions:", fraudulent)

print(f"Imbalance ratio: {imbalance_ratio:.4f}:1")

print("\nBalanced class weights:")

for label, weight in class_weights.items():
    print(f"Class {label}: {weight:.6f}")

print(
    f"\nPositive class weight ratio: "
    f"{imbalance_ratio:.6f}"
)

# Save model weighting configuration
configuration = {
    "class_weights": class_weights,
    "scale_pos_weight": imbalance_ratio,
    "dnn_pos_weight": imbalance_ratio
}

with open(
    outputs / "Class_Weight_Configuration.json",
    "w"
) as file:
    json.dump(configuration, file, indent=4)

# Save class distribution summary
summary = pd.DataFrame({
    "Class": ["Legitimate", "Fraudulent"],
    "Count": [legitimate, fraudulent],
    "Percentage": [
        legitimate / len(y_train) * 100,
        fraudulent / len(y_train) * 100
    ],
    "Class Weight": [
        class_weights[0],
        class_weights[1]
    ]
})

summary.to_csv(
    outputs / "Class_Imbalance_Summary.csv",
    index=False
)

print("\nCLASS IMBALANCE SUMMARY")
print(summary.to_string(index=False))

# Generate class weight visualisation
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["Legitimate", "Fraudulent"],
    [class_weights[0], class_weights[1]],
    color=["#2563EB", "#DC2626"],
    width=0.5
)

ax.bar_label(bars, fmt="%.4f", padding=5)

ax.set_title("Balanced Class Weights for Fraud Detection")
ax.set_ylabel("Class Weight")
ax.set_xlabel("Transaction Class")
ax.set_ylim(0, max(weights) * 1.15)

ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    figures / "Figure_4_Class_Weights.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nClass weight configuration saved.")
print("Class imbalance summary saved.")
print("Figure 4 saved successfully.")

print("\nClass imbalance analysis completed.")