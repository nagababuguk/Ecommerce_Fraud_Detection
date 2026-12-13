import numpy as np
import pandas as pd
import joblib
import json
import time
import torch
import torch.nn as nn

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    balanced_accuracy_score,
    matthews_corrcoef
)

root = Path(__file__).resolve().parent.parent
outputs = root / "outputs"
models = root / "models"

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

print("=" * 65)
print("FINAL MODEL EVALUATION")
print("=" * 65)

# Load frozen classification thresholds
with open(
    outputs / "Optimised_Thresholds.json"
) as file:
    thresholds = json.load(file)

# Load transformed feature names
feature_names = pd.read_csv(
    outputs / "Transformed_Feature_Names.csv"
)["Feature"].tolist()

# Load selected tree-based models
rf = joblib.load(
    models / "Optimised_Random_Forest.joblib"
)

xgb = joblib.load(
    models / "Optimised_XGBoost.joblib"
)

lgbm = joblib.load(
    models / "Optimised_LightGBM.joblib"
)


# Define DNN architecture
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

# Held-out test datasets
test_datasets = {
    "Internal_Test": (
        "X_Testing.npy",
        "y_Testing.npy"
    ),
    "External_Test": (
        "X_External_Test.npy",
        "y_External_Test.npy"
    )
}

trained_models = {
    "Random Forest": rf,
    "XGBoost": xgb,
    "LightGBM": lgbm,
    "Deep Neural Network": dnn
}

results = []

# Evaluate both held-out datasets
for dataset_name, files in test_datasets.items():

    X = np.load(outputs / files[0])
    y = np.load(outputs / files[1])

    X_df = pd.DataFrame(
        X,
        columns=feature_names
    )

    X_tensor = torch.from_numpy(
        X.astype(np.float32, copy=False)
    )

    print("\n" + "=" * 65)
    print("Dataset:", dataset_name)
    print("Shape:", X.shape)
    print("Fraudulent transactions:", int(y.sum()))
    print(f"Fraud rate: {y.mean() * 100:.4f}%")

    for model_name, model in trained_models.items():

        print("\n" + "-" * 65)
        print("Model:", model_name)

        threshold = float(thresholds[model_name])

        # Generate prediction scores
        start_time = time.perf_counter()

        if model_name == "Deep Neural Network":

            batches = []

            with torch.no_grad():

                for batch in X_tensor.split(
                    checkpoint["batch_size"]
                ):

                    logits = model(batch)

                    batches.append(
                        torch.sigmoid(logits).numpy()
                    )

            probabilities = np.concatenate(
                batches
            ).reshape(-1)

        elif model_name == "LightGBM":

            probabilities = model.predict_proba(
                X_df
            )[:, 1]

        else:

            probabilities = model.predict_proba(
                X
            )[:, 1]

        # Apply frozen threshold
        predictions = (
            probabilities >= threshold
        ).astype(int)

        prediction_time = (
            time.perf_counter() - start_time
        )

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y,
            predictions,
            labels=[0, 1]
        ).ravel()

        # Calculate final evaluation metrics
        row = {
            "Model": model_name,
            "Dataset": dataset_name,
            "Records": len(y),
            "Threshold": threshold,

            "Accuracy": accuracy_score(
                y, predictions
            ),

            "Balanced Accuracy": balanced_accuracy_score(
                y, predictions
            ),

            "Precision": precision_score(
                y, predictions,
                zero_division=0
            ),

            "Recall": recall_score(
                y, predictions,
                zero_division=0
            ),

            "Specificity": tn / (tn + fp),

            "F1 Score": f1_score(
                y, predictions,
                zero_division=0
            ),

            "ROC AUC": roc_auc_score(
                y, probabilities
            ),

            "Average Precision": average_precision_score(
                y, probabilities
            ),

            "MCC": matthews_corrcoef(
                y, predictions
            ),

            "False Positive Rate": fp / (fp + tn),

            "False Negative Rate": fn / (fn + tp),

            "Prediction Time (s)": prediction_time,

            "Transactions per Second": (
                len(y) / prediction_time
            ),

            "True Negatives": tn,
            "False Positives": fp,
            "False Negatives": fn,
            "True Positives": tp
        }

        results.append(row)

        # Save test scores and predicted labels
        prefix = model_name.replace(" ", "_")

        np.save(
            outputs / f"{prefix}_{dataset_name}_Scores.npy",
            probabilities
        )

        np.save(
            outputs / f"{prefix}_{dataset_name}_Predictions.npy",
            predictions
        )

        # Display evaluation results
        for key, value in row.items():

            if isinstance(value, float):
                print(f"{key}: {value:.6f}")

            else:
                print(f"{key}: {value}")

# Consolidate final results
results_df = pd.DataFrame(results)

results_df.to_csv(
    outputs / "Final_Model_Evaluation.csv",
    index=False
)

# Save separate test results
for dataset_name in test_datasets:

    subset = results_df[
        results_df["Dataset"] == dataset_name
    ]

    subset.to_csv(
        outputs / f"{dataset_name}_Results.csv",
        index=False
    )

# Print consolidated results
summary_columns = [
    "Model",
    "Dataset",
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC",
    "Average Precision",
    "MCC"
]

print("\n" + "=" * 65)
print("FINAL MODEL EVALUATION SUMMARY")
print("=" * 65)

print(
    results_df[summary_columns].to_string(
        index=False
    )
)

print("\nFinal evaluation results saved.")
print("Test prediction scores saved.")
print("Test predicted labels saved.")

print("\nFinal model evaluation completed successfully.")