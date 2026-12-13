import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import time
import psutil
import os
import threading

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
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

print("=" * 65)
print("RANDOM FOREST MODEL DEVELOPMENT")
print("=" * 65)

# Load training and validation data
X_train = np.load(outputs / "X_Training.npy")
y_train = np.load(outputs / "y_Training.npy")

X_val = np.load(outputs / "X_Validation.npy")
y_val = np.load(outputs / "y_Validation.npy")

# Load class weights
with open(
    outputs / "Class_Weight_Configuration.json"
) as file:
    config = json.load(file)

class_weights = {
    int(key): float(value)
    for key, value in config["class_weights"].items()
}

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Class weights:", class_weights)

# Initialise Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight=class_weights,
    random_state=RANDOM_STATE,
    n_jobs=4
)

# Monitor process memory during training
process = psutil.Process(os.getpid())

memory_before = process.memory_info().rss / (1024 ** 2)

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

print("\nTraining Random Forest...")
print("Please wait. Training may take several minutes.")

monitor.start()
start_time = time.perf_counter()

try:
    model.fit(X_train, y_train)
finally:
    training_time = time.perf_counter() - start_time
    stop_monitor.set()
    monitor.join()

memory_after = process.memory_info().rss / (1024 ** 2)

peak_memory = max(memory_samples + [memory_after])

print("\nTraining completed.")
print(f"Training time: {training_time:.4f} seconds")
print(f"Peak sampled memory: {peak_memory:.2f} MB")

# Validation predictions
start_time = time.perf_counter()

y_probability = model.predict_proba(X_val)[:, 1]
y_pred = (y_probability >= 0.5).astype(int)

prediction_time = time.perf_counter() - start_time

# Calculate performance metrics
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

roc_auc = roc_auc_score(y_val, y_probability)

pr_auc = average_precision_score(
    y_val, y_probability
)

cm = confusion_matrix(y_val, y_pred)

tn, fp, fn, tp = cm.ravel()

# Save trained model
model_path = models / "Random_Forest_Model.joblib"

joblib.dump(model, model_path)

model_size = model_path.stat().st_size / (1024 ** 2)

# Consolidate results
results = {
    "Model": "Random Forest",
    "Dataset": "Validation",
    "Threshold": 0.5,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC AUC": roc_auc,
    "Average Precision": pr_auc,
    "Training Time (s)": training_time,
    "Prediction Time (s)": prediction_time,
    "Memory Before Training (MB)": memory_before,
    "Peak Sampled Memory (MB)": peak_memory,
    "Peak Memory Increase (MB)": peak_memory - memory_before,
    "Model Size (MB)": model_size,
    "True Negatives": tn,
    "False Positives": fp,
    "False Negatives": fn,
    "True Positives": tp
}

results_df = pd.DataFrame([results])

results_df.to_csv(
    outputs / "Random_Forest_Results.csv",
    index=False
)

print("\nRANDOM FOREST VALIDATION RESULTS")
print("=" * 65)

for key, value in results.items():
    if isinstance(value, float):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

# Generate confusion matrix
fig, ax = plt.subplots(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt=",d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraudulent"],
    yticklabels=["Legitimate", "Fraudulent"],
    ax=ax
)

ax.set_title("Random Forest - Validation Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

fig.tight_layout()

fig.savefig(
    figures / "Figure_5_RF_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Generate feature importance
feature_names = pd.read_csv(
    outputs / "Transformed_Feature_Names.csv"
)["Feature"]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

importance.to_csv(
    outputs / "Random_Forest_Feature_Importance.csv",
    index=False
)

top_features = importance.head(15).sort_values(
    "Importance"
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="#2563EB"
)

ax.set_title("Random Forest - Top 15 Feature Importances")
ax.set_xlabel("Impurity-Based Feature Importance")

fig.tight_layout()

fig.savefig(
    figures / "Figure_6_RF_Feature_Importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nModel saved successfully.")
print("Performance results saved successfully.")
print("Figures 5 and 6 saved successfully.")

print("\nRandom Forest development completed.")