import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json
import torch
import torch.nn as nn

from pathlib import Path

from sklearn.metrics import (
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

root = Path(__file__).resolve().parent.parent
outputs = root / "outputs"
models = root / "models"
figures = root / "figures"

torch.set_num_threads(4)

print("=" * 65)
print("CLASSIFICATION THRESHOLD OPTIMISATION")
print("=" * 65)

# Load validation data only
X_val = np.load(outputs / "X_Validation.npy")
y_val = np.load(outputs / "y_Validation.npy")

feature_names = pd.read_csv(
    outputs / "Transformed_Feature_Names.csv"
)["Feature"].tolist()

X_val_df = pd.DataFrame(
    X_val,
    columns=feature_names
)

print("Validation shape:", X_val.shape)

# Load optimised tree-based models
rf = joblib.load(
    models / "Optimised_Random_Forest.joblib"
)

xgb = joblib.load(
    models / "Optimised_XGBoost.joblib"
)

lgbm = joblib.load(
    models / "Optimised_LightGBM.joblib"
)

# Define flexible DNN architecture
class FraudDetectionDNN(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_layers,
        dropout
    ):
        super().__init__()

        layers = []
        previous_size = input_size

        for hidden_size in hidden_layers:

            layers.extend([
                nn.Linear(previous_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])

            previous_size = hidden_size

        layers.append(
            nn.Linear(previous_size, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# Load selected DNN checkpoint
checkpoint = torch.load(
    models / "Optimised_DNN.pth",
    map_location="cpu",
    weights_only=True
)

dnn = FraudDetectionDNN(
    checkpoint["input_size"],
    checkpoint["hidden_layers"],
    checkpoint["dropout"]
)

dnn.load_state_dict(
    checkpoint["model_state_dict"]
)

dnn.eval()

# Generate validation prediction scores
print("\nGenerating validation predictions...")

rf_probability = rf.predict_proba(X_val)[:, 1]

xgb_probability = xgb.predict_proba(X_val)[:, 1]

lgbm_probability = lgbm.predict_proba(
    X_val_df
)[:, 1]

X_val_tensor = torch.from_numpy(
    X_val.astype(np.float32, copy=False)
)

dnn_probabilities = []

with torch.no_grad():

    for batch in X_val_tensor.split(
        checkpoint["batch_size"]
    ):

        logits = dnn(batch)

        probabilities = torch.sigmoid(logits)

        dnn_probabilities.append(
            probabilities.numpy()
        )

dnn_probability = np.concatenate(
    dnn_probabilities
).reshape(-1)

model_probabilities = {
    "Random Forest": rf_probability,
    "XGBoost": xgb_probability,
    "LightGBM": lgbm_probability,
    "Deep Neural Network": dnn_probability
}

# Store results and selected thresholds
results = []
selected_thresholds = {}

# Create threshold comparison figure
fig, ax = plt.subplots(figsize=(10, 6))

colors = {
    "Random Forest": "#2563EB",
    "XGBoost": "#0D9488",
    "LightGBM": "#7C3AED",
    "Deep Neural Network": "#EA580C"
}

for name, probabilities in model_probabilities.items():

    print("\n" + "=" * 65)
    print("Model:", name)

    # Evaluate all distinct validation score thresholds
    precision, recall, thresholds = (
        precision_recall_curve(
            y_val,
            probabilities
        )
    )

    # Last precision-recall point has no threshold
    precision = precision[:-1]
    recall = recall[:-1]

    denominator = precision + recall

    f1_values = np.divide(
        2 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    # Choose highest threshold if maximum F1 is tied
    best_index = np.flatnonzero(
        f1_values == f1_values.max()
    )[-1]

    best_threshold = float(
        thresholds[best_index]
    )

    selected_thresholds[name] = best_threshold

    print(f"Selected threshold: {best_threshold:.8f}")

    # Compare default and selected thresholds
    for label, threshold in [
        ("Default", 0.5),
        ("Optimised", best_threshold)
    ]:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        row = {
            "Model": name,
            "Dataset": "Validation",
            "Threshold Type": label,
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_val, predictions
            ),
            "Precision": precision_score(
                y_val, predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions,
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_val, predictions,
                zero_division=0
            ),
            "ROC AUC": roc_auc_score(
                y_val, probabilities
            ),
            "Average Precision": average_precision_score(
                y_val, probabilities
            ),
            "True Negatives": tn,
            "False Positives": fp,
            "False Negatives": fn,
            "True Positives": tp
        }

        results.append(row)

        print(f"\n{label} threshold results:")
        print(f"Threshold: {threshold:.8f}")
        print(f"Accuracy: {row['Accuracy']:.6f}")
        print(f"Precision: {row['Precision']:.6f}")
        print(f"Recall: {row['Recall']:.6f}")
        print(f"F1 score: {row['F1 Score']:.6f}")
        print("False positives:", fp)
        print("False negatives:", fn)

    # Plot F1 across thresholds
    ax.plot(
        thresholds,
        f1_values,
        color=colors[name],
        label=name
    )

    # Mark the maximum F1 point
    ax.scatter(
        best_threshold,
        f1_values[best_index],
        color=colors[name],
        s=60,
        zorder=5
    )

    # Save validation scores for reproducibility
    np.save(
        outputs / (
            name.replace(" ", "_")
            + "_Validation_Scores.npy"
        ),
        probabilities
    )

# Save combined results
results_df = pd.DataFrame(results)

results_df.to_csv(
    outputs / "Threshold_Optimisation_Results.csv",
    index=False
)

# Save selected thresholds without rounding
with open(
    outputs / "Optimised_Thresholds.json",
    "w"
) as file:

    json.dump(
        selected_thresholds,
        file,
        indent=4
    )

# Complete the figure
ax.axvline(
    0.5,
    color="black",
    linestyle="--",
    alpha=0.6,
    label="Default threshold (0.5)"
)

ax.set_title(
    "Validation F1-Score Across Classification Thresholds"
)

ax.set_xlabel("Classification Threshold")
ax.set_ylabel("F1-Score")
ax.set_xlim(0, 1)
ax.set_ylim(bottom=0)
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    figures / "Figure_13_Threshold_Optimisation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Display final summary
summary_columns = [
    "Model",
    "Threshold Type",
    "Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

print("\n" + "=" * 65)
print("THRESHOLD OPTIMISATION SUMMARY")
print("=" * 65)

print(
    results_df[summary_columns].to_string(
        index=False
    )
)

print("\nSelected thresholds saved.")
print("Threshold comparison results saved.")
print("Figure 13 saved successfully.")

print("\nThreshold optimisation completed.")