import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import time
import psutil
import os
import threading
import random

import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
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

RANDOM_STATE = 42
BATCH_SIZE = 2048
EPOCHS = 20
LEARNING_RATE = 0.001

# Reproducibility
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

device = torch.device("cpu")

print("=" * 65)
print("DEEP NEURAL NETWORK MODEL DEVELOPMENT")
print("=" * 65)

print("PyTorch version:", torch.__version__)
print("Device:", device)
print("CPU threads:", torch.get_num_threads())

# Load datasets
X_train = np.load(outputs / "X_Training.npy")
y_train = np.load(outputs / "y_Training.npy")

X_val = np.load(outputs / "X_Validation.npy")
y_val = np.load(outputs / "y_Validation.npy")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# Convert arrays to PyTorch tensors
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

# Create datasets
train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

val_dataset = TensorDataset(
    X_val_tensor,
    y_val_tensor
)

# Reproducible batch shuffling
generator = torch.Generator()
generator.manual_seed(RANDOM_STATE)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Load class weighting configuration
with open(
    outputs / "Class_Weight_Configuration.json"
) as file:
    config = json.load(file)

positive_weight = config["dnn_pos_weight"]

print("Positive class weight:", positive_weight)

# Define neural network architecture
class FraudDetectionDNN(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


# Initialise model
model = FraudDetectionDNN(
    input_size=X_train.shape[1]
).to(device)

print("\nModel architecture:")
print(model)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Trainable parameters:", total_parameters)

# Weighted binary classification loss
criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        [positive_weight],
        dtype=torch.float32,
        device=device
    )
)

# Adam optimiser
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Monitor process memory
process = psutil.Process(os.getpid())

memory_before = (
    process.memory_info().rss / (1024 ** 2)
)

memory_samples = [memory_before]
stop_monitor = threading.Event()


def monitor_memory():
    while not stop_monitor.is_set():

        memory_samples.append(
            process.memory_info().rss / (1024 ** 2)
        )

        stop_monitor.wait(0.1)


monitor = threading.Thread(
    target=monitor_memory,
    daemon=True
)

# Record training history
history = []

training_time = 0.0
validation_time = 0.0

print("\nTraining Deep Neural Network...")
print("Total epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)

monitor.start()

try:

    for epoch in range(EPOCHS):

        # Training phase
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

        epoch_training_time = (
            time.perf_counter() - epoch_start
        )

        training_time += epoch_training_time

        train_loss = (
            running_loss / len(train_dataset)
        )

        # Validation phase
        model.eval()

        running_val_loss = 0.0

        val_start = time.perf_counter()

        with torch.no_grad():

            for batch_X, batch_y in val_loader:

                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                logits = model(batch_X)

                loss = criterion(logits, batch_y)

                running_val_loss += (
                    loss.item() * batch_X.size(0)
                )

        validation_time += (
            time.perf_counter() - val_start
        )

        val_loss = (
            running_val_loss / len(val_dataset)
        )

        history.append({
            "Epoch": epoch + 1,
            "Training Loss": train_loss,
            "Validation Loss": val_loss,
            "Epoch Training Time (s)": (
                epoch_training_time
            )
        })

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Time: {epoch_training_time:.2f}s"
        )

finally:

    stop_monitor.set()
    monitor.join()

memory_after = (
    process.memory_info().rss / (1024 ** 2)
)

peak_memory = max(
    memory_samples + [memory_after]
)

print("\nTraining completed.")

print(
    f"Training time: {training_time:.4f} seconds"
)

print(
    f"Epoch validation time: "
    f"{validation_time:.4f} seconds"
)

print(
    f"Peak sampled memory: {peak_memory:.2f} MiB"
)

# Final validation predictions
model.eval()

probabilities = []

start_time = time.perf_counter()

with torch.no_grad():

    for batch_X in X_val_tensor.split(BATCH_SIZE):

        logits = model(batch_X.to(device))

        batch_probabilities = torch.sigmoid(logits)

        probabilities.append(
            batch_probabilities.cpu().numpy()
        )

y_probability = np.concatenate(
    probabilities
).reshape(-1)

y_pred = (y_probability >= 0.5).astype(int)

prediction_time = (
    time.perf_counter() - start_time
)

# Evaluation metrics
accuracy = accuracy_score(y_val, y_pred)

precision = precision_score(
    y_val, y_pred, zero_division=0
)

recall = recall_score(
    y_val, y_pred, zero_division=0
)

f1 = f1_score(
    y_val, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_val, y_probability
)

average_precision = average_precision_score(
    y_val, y_probability
)

cm = confusion_matrix(y_val, y_pred)

tn, fp, fn, tp = cm.ravel()

# Save trained model
model_path = models / "DNN_Model.pth"

torch.save({
    "model_state_dict": model.state_dict(),
    "input_size": X_train.shape[1],
    "hidden_layers": [128, 64, 32],
    "dropout": 0.2,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "positive_weight": positive_weight
}, model_path)

model_size = (
    model_path.stat().st_size / (1024 ** 2)
)

# Consolidate benchmark results
results = {
    "Model": "Deep Neural Network",
    "Dataset": "Validation",
    "Threshold": 0.5,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC AUC": roc_auc,
    "Average Precision": average_precision,
    "Training Time (s)": training_time,
    "Prediction Time (s)": prediction_time,
    "Memory Before Training (MB)": memory_before,
    "Peak Sampled Memory (MB)": peak_memory,
    "Peak Memory Increase (MB)": (
        peak_memory - memory_before
    ),
    "Model Size (MB)": model_size,
    "True Negatives": tn,
    "False Positives": fp,
    "False Negatives": fn,
    "True Positives": tp,
    "Epoch Validation Time (s)": validation_time,
    "Trainable Parameters": total_parameters
}

pd.DataFrame([results]).to_csv(
    outputs / "DNN_Results.csv",
    index=False
)

# Save training history
history_df = pd.DataFrame(history)

history_df.to_csv(
    outputs / "DNN_Training_History.csv",
    index=False
)

print("\nDNN VALIDATION RESULTS")
print("=" * 65)

for key, value in results.items():

    if isinstance(value, float):
        print(f"{key}: {value:.6f}")

    else:
        print(f"{key}: {value}")

# Figure 11: Confusion matrix
fig, ax = plt.subplots(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt=",d",
    cmap="Oranges",
    xticklabels=["Legitimate", "Fraudulent"],
    yticklabels=["Legitimate", "Fraudulent"],
    ax=ax
)

ax.set_title("DNN - Validation Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

fig.tight_layout()

fig.savefig(
    figures / "Figure_11_DNN_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Figure 12: Training and validation loss
fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    history_df["Epoch"],
    history_df["Training Loss"],
    marker="o",
    color="#2563EB",
    label="Training Loss"
)

ax.plot(
    history_df["Epoch"],
    history_df["Validation Loss"],
    marker="s",
    color="#DC2626",
    label="Validation Loss"
)

ax.set_title(
    "DNN - Training and Validation Loss"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Weighted Binary Cross-Entropy Loss")
ax.set_xticks(range(1, EPOCHS + 1))
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    figures / "Figure_12_DNN_Loss_Curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nModel saved successfully.")
print("Performance results saved successfully.")
print("Training history saved successfully.")
print("Figures 11 and 12 saved successfully.")

print("\nDeep Neural Network development completed.")