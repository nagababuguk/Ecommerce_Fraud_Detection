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
from lightgbm import LGBMClassifier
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
print("LIGHTGBM MODEL DEVELOPMENT")
print("=" * 65)

# Load training and validation datasets
X_train = np.load(outputs / "X_Training.npy")
y_train = np.load(outputs / "y_Training.npy")

X_val = np.load(outputs / "X_Validation.npy")
y_val = np.load(outputs / "y_Validation.npy")

# Load transformed feature names
feature_names = pd.read_csv(
    outputs / "Transformed_Feature_Names.csv"
)["Feature"].tolist()

# Convert arrays to DataFrames with consistent feature names
X_train = pd.DataFrame(X_train, columns=feature_names)
X_val = pd.DataFrame(X_val, columns=feature_names)

# Load class weighting configuration
with open(
    outputs / "Class_Weight_Configuration.json"
) as file:
    config = json.load(file)

positive_weight = config["scale_pos_weight"]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Positive class weight:", positive_weight)

# Initialise LightGBM
model = LGBMClassifier(
    boosting_type="gbdt",
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    scale_pos_weight=positive_weight,
    objective="binary",
    importance_type="gain",
    device_type="cpu",
    random_state=RANDOM_STATE,
    n_jobs=4,
    verbosity=-1
)

# Monitor process memory consumption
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

print("\nTraining LightGBM...")
print("Please wait.")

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
print(f"Peak sampled memory: {peak_memory:.2f} MiB")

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

average_precision = average_precision_score(
    y_val, y_probability
)

cm = confusion_matrix(y_val, y_pred)

tn, fp, fn, tp = cm.ravel()

# Save trained model
model_path = models / "LightGBM_Model.joblib"

joblib.dump(model, model_path)

model_size = model_path.stat().st_size / (1024 ** 2)

# Consolidate benchmark results
results = {
    "Model": "LightGBM",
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
    "Peak Memory Increase (MB)": peak_memory - memory_before,
    "Model Size (MB)": model_size,
    "True Negatives": tn,
    "False Positives": fp,
    "False Negatives": fn,
    "True Positives": tp
}

pd.DataFrame([results]).to_csv(
    outputs / "LightGBM_Results.csv",
    index=False
)

print("\nLIGHTGBM VALIDATION RESULTS")
print("=" * 65)

for key, value in results.items():
    if isinstance(value, float):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

# Figure 9: Confusion matrix
fig, ax = plt.subplots(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt=",d",
    cmap="Purples",
    xticklabels=["Legitimate", "Fraudulent"],
    yticklabels=["Legitimate", "Fraudulent"],
    ax=ax
)

ax.set_title("LightGBM - Validation Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

fig.tight_layout()

fig.savefig(
    figures / "Figure_9_LGBM_Confusion_Matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Figure 10: Feature importance
importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

importance.to_csv(
    outputs / "LightGBM_Feature_Importance.csv",
    index=False
)

top_features = importance.head(15).sort_values(
    "Importance"
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    top_features["Feature"],
    top_features["Importance"],
    color="#7C3AED"
)

ax.set_title("LightGBM - Top 15 Feature Importances")
ax.set_xlabel("Feature Importance (Gain)")

fig.tight_layout()

fig.savefig(
    figures / "Figure_10_LGBM_Feature_Importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nModel saved successfully.")
print("Performance results saved successfully.")
print("Figures 9 and 10 saved successfully.")

print("\nLightGBM development completed.")