import numpy as np
import pandas as pd
import json
import time
import random
import gc

import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

root = Path(__file__).resolve().parent.parent
outputs = root / "outputs"
models = root / "models"

RANDOM_STATE = 42
EPOCHS = 20

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

device = torch.device("cpu")

print("=" * 65)
print("DNN HYPERPARAMETER OPTIMISATION")
print("=" * 65)

print("Device:", device)
print("CPU threads:", torch.get_num_threads())

# Load training and validation datasets
X_train = np.load(outputs / "X_Training.npy")
y_train = np.load(outputs / "y_Training.npy")

X_val = np.load(outputs / "X_Validation.npy")
y_val = np.load(outputs / "y_Validation.npy")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# Convert arrays into tensors
X_train_tensor = torch.from_numpy(
    X_train.astype(np.float32, copy=False)
)

y_train_tensor = torch.from_numpy(
    y_train.astype(np.float32)
).reshape(-1, 1)

X_val_tensor = torch.from_numpy(
    X_val.astype(np.float32, copy=False)
)

y_val_tensor = torch.from_numpy(
    y_val.astype(np.float32)
).reshape(-1, 1)

train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

# Load class weighting configuration
with open(
    outputs / "Class_Weight_Configuration.json"
) as file:
    config = json.load(file)

positive_weight = config["dnn_pos_weight"]

print("Positive class weight:", positive_weight)


# Reproducibility function
def reset_seeds():

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


# Flexible neural network architecture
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


# Candidate configurations
candidates = [
    {
        "hidden_layers": [64, 32, 16],
        "dropout": 0.2,
        "learning_rate": 0.001,
        "batch_size": 2048
    },
    {
        "hidden_layers": [128, 64, 32],
        "dropout": 0.3,
        "learning_rate": 0.0005,
        "batch_size": 4096
    },
    {
        "hidden_layers": [256, 128, 64],
        "dropout": 0.2,
        "learning_rate": 0.001,
        "batch_size": 4096
    }
]

# Load previously trained baseline checkpoint
best_checkpoint = torch.load(
    models / "DNN_Model.pth",
    map_location="cpu",
    weights_only=True
)

baseline_results = pd.read_csv(
    outputs / "DNN_Results.csv"
).iloc[0]

best_score = float(
    baseline_results["Average Precision"]
)

best_parameters = {
    "hidden_layers": [128, 64, 32],
    "dropout": 0.2,
    "learning_rate": 0.001,
    "batch_size": 2048
}

results = [{
    "Candidate": "Baseline",
    **best_parameters,
    "Epochs": EPOCHS,
    "Average Precision": best_score,
    "ROC AUC": baseline_results["ROC AUC"],
    "Precision": baseline_results["Precision"],
    "Recall": baseline_results["Recall"],
    "F1 Score": baseline_results["F1 Score"],
    "Training Time (s)": (
        baseline_results["Training Time (s)"]
    ),
    "Trainable Parameters": int(
        baseline_results["Trainable Parameters"]
    )
}]

all_history = []

print(
    f"\nBaseline average precision: "
    f"{best_score:.6f}"
)

search_start = time.perf_counter()

# Train each candidate
for index, params in enumerate(
    candidates, start=1
):

    reset_seeds()

    print("\n" + "=" * 65)
    print(f"Candidate {index}/{len(candidates)}")
    print("Parameters:", params)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=params["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    model = FraudDetectionDNN(
        input_size=X_train.shape[1],
        hidden_layers=params["hidden_layers"],
        dropout=params["dropout"]
    ).to(device)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "Trainable parameters:",
        total_parameters
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [positive_weight],
            dtype=torch.float32,
            device=device
        )
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=params["learning_rate"]
    )

    training_time = 0.0

    # Train for 20 epochs
    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        epoch_start = time.perf_counter()

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = model(batch_X)

            loss = criterion(logits, batch_y)

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item() * batch_X.size(0)
            )

        epoch_time = (
            time.perf_counter() - epoch_start
        )

        training_time += epoch_time

        train_loss = (
            running_loss / len(train_dataset)
        )

        # Calculate validation loss
        model.eval()

        running_val_loss = 0.0

        with torch.no_grad():

            for start in range(
                0,
                len(X_val_tensor),
                params["batch_size"]
            ):

                end = start + params["batch_size"]

                batch_X = X_val_tensor[start:end]
                batch_y = y_val_tensor[start:end]

                logits = model(batch_X)

                loss = criterion(logits, batch_y)

                running_val_loss += (
                    loss.item() * batch_X.size(0)
                )

        val_loss = (
            running_val_loss / len(X_val_tensor)
        )

        all_history.append({
            "Candidate": index,
            "Epoch": epoch + 1,
            "Training Loss": train_loss,
            "Validation Loss": val_loss,
            "Epoch Training Time (s)": epoch_time
        })

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Time: {epoch_time:.2f}s"
        )

    # Generate final validation predictions
    model.eval()

    probabilities = []

    with torch.no_grad():

        for batch_X in X_val_tensor.split(
            params["batch_size"]
        ):

            logits = model(batch_X)

            probabilities.append(
                torch.sigmoid(logits).cpu().numpy()
            )

    probabilities = np.concatenate(
        probabilities
    ).reshape(-1)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # Calculate performance metrics
    ap = average_precision_score(
        y_val, probabilities
    )

    roc_auc = roc_auc_score(
        y_val, probabilities
    )

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "Candidate": index,
        **params,
        "Epochs": EPOCHS,
        "Average Precision": ap,
        "ROC AUC": roc_auc,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Training Time (s)": training_time,
        "Trainable Parameters": total_parameters
    })

    print("\nCandidate evaluation:")
    print(f"Average precision: {ap:.6f}")
    print(f"ROC AUC: {roc_auc:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")
    print(f"F1 score: {f1:.6f}")
    print(f"Training time: {training_time:.4f}s")

    # Select model using average precision
    if ap > best_score:

        best_score = ap
        best_parameters = params.copy()

        best_checkpoint = {
            "model_state_dict": {
                key: value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            },
            "input_size": X_train.shape[1],
            "hidden_layers": params["hidden_layers"],
            "dropout": params["dropout"],
            "epochs": EPOCHS,
            "batch_size": params["batch_size"],
            "learning_rate": params["learning_rate"],
            "positive_weight": positive_weight
        }

        print("New best model identified.")

    del model
    del optimizer
    del train_loader
    del criterion

    gc.collect()

search_time = (
    time.perf_counter() - search_start
)

# Consolidate optimisation results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Average Precision",
    ascending=False
)

results_df.to_csv(
    outputs / "DNN_Optimisation_Results.csv",
    index=False
)

# Save training history
pd.DataFrame(all_history).to_csv(
    outputs / "DNN_Optimisation_History.csv",
    index=False
)

# Save selected model
torch.save(
    best_checkpoint,
    models / "Optimised_DNN.pth"
)

# Save selected hyperparameters
with open(
    outputs / "DNN_Best_Parameters.json",
    "w"
) as file:

    json.dump({
        "best_parameters": best_parameters,
        "best_average_precision": best_score,
        "search_time_seconds": search_time
    }, file, indent=4)

print("\n" + "=" * 65)
print("DNN OPTIMISATION RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nBest parameters:")
print(best_parameters)

print(
    f"Best average precision: "
    f"{best_score:.6f}"
)

print(
    f"Total search time: "
    f"{search_time:.4f}s"
)

print("\nOptimised DNN model saved.")
print("DNN optimisation completed.")
