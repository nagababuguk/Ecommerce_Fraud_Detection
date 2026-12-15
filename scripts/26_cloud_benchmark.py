import os

# Configure CPU thread limits before importing libraries
WORKERS = 2

os.environ["OMP_NUM_THREADS"] = str(WORKERS)
os.environ["MKL_NUM_THREADS"] = str(WORKERS)
os.environ["OPENBLAS_NUM_THREADS"] = str(WORKERS)

from pathlib import Path
import argparse
import platform
import sys
import json
import time
import gc
import threading
import hashlib

from importlib.metadata import version

import numpy as np
import pandas as pd
import psutil
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ============================================================
# CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--environment",
    required=True,
    choices=["Local", "Cloud"]
)

parser.add_argument("--data-dir", required=True)
parser.add_argument("--output-dir", required=True)

args = parser.parse_args()

ENVIRONMENT = args.environment
DATA_DIR = Path(args.data_dir)
OUTPUT_DIR = Path(args.output_dir)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_RECORDS = 200000
TRAIN_REPEATS = 3
INFERENCE_REPEATS = 5

RANDOM_STATE = 42
EPOCHS = 20
BATCH_SIZE = 2048

torch.set_num_threads(WORKERS)
torch.set_num_interop_threads(WORKERS)

print("=" * 65)
print("MATCHED LOCAL AND CLOUD COMPUTATIONAL BENCHMARK")
print("=" * 65)

print("Environment:", ENVIRONMENT)
print("CPU workers:", WORKERS)

# ============================================================
# HARDWARE AND SOFTWARE INFORMATION
# ============================================================

cpu_model = platform.processor()

if platform.system() == "Linux":

    try:
        with open("/proc/cpuinfo", "r") as file:

            for line in file:

                if line.startswith("model name"):

                    cpu_model = line.split(":", 1)[1].strip()
                    break

    except OSError:
        pass

environment_details = {
    "Environment": ENVIRONMENT,
    "Operating System": platform.platform(),
    "Processor": cpu_model,
    "Physical CPU Cores": psutil.cpu_count(logical=False),
    "Logical CPU Cores": psutil.cpu_count(logical=True),
    "RAM (GiB)": psutil.virtual_memory().total / 1024**3,
    "Python Version": sys.version,
    "CPU Workers": WORKERS,
    "Training Repetitions": TRAIN_REPEATS,
    "Inference Repetitions": INFERENCE_REPEATS,
    "NumPy": version("numpy"),
    "Pandas": version("pandas"),
    "Scikit-learn": version("scikit-learn"),
    "XGBoost": version("xgboost"),
    "LightGBM": version("lightgbm"),
    "PyTorch": version("torch"),
    "Device": "CPU"
}

# ============================================================
# LOAD IDENTICAL DATASETS
# ============================================================

X_full = np.load(
    DATA_DIR / "X_Training.npy"
).astype(np.float32)

y_full = np.load(
    DATA_DIR / "y_Training.npy"
).ravel().astype(np.int64)

X_val = np.load(
    DATA_DIR / "X_Validation.npy"
).astype(np.float32)

y_val = np.load(
    DATA_DIR / "y_Validation.npy"
).ravel().astype(np.int64)

# Select the same stratified training sample
rng = np.random.default_rng(RANDOM_STATE)

negative_indices = np.flatnonzero(y_full == 0)
positive_indices = np.flatnonzero(y_full == 1)

positive_sample_size = round(
    TRAIN_RECORDS * len(positive_indices) / len(y_full)
)

negative_sample_size = (
    TRAIN_RECORDS - positive_sample_size
)

selected_indices = np.concatenate([
    rng.choice(
        negative_indices,
        size=negative_sample_size,
        replace=False
    ),
    rng.choice(
        positive_indices,
        size=positive_sample_size,
        replace=False
    )
])

rng.shuffle(selected_indices)

X_train = np.ascontiguousarray(
    X_full[selected_indices]
)

y_train = y_full[selected_indices]

del X_full, y_full
gc.collect()

# Dataset fingerprint for reproducibility
fingerprint = hashlib.sha256()

for array in [X_train, y_train, X_val, y_val]:

    fingerprint.update(
        np.ascontiguousarray(array).tobytes()
    )

dataset_hash = fingerprint.hexdigest()

environment_details["Dataset SHA256"] = dataset_hash

environment_details["Training Records"] = len(y_train)
environment_details["Validation Records"] = len(y_val)

print("\nTraining shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Dataset SHA256:", dataset_hash)

negative_count = np.sum(y_train == 0)
positive_count = np.sum(y_train == 1)

positive_weight = float(
    negative_count / positive_count
)

class_weights = {
    0: len(y_train) / (2 * negative_count),
    1: len(y_train) / (2 * positive_count)
}

print("Positive class weight:", positive_weight)

with open(
    OUTPUT_DIR / f"{ENVIRONMENT}_Environment.json",
    "w"
) as file:

    json.dump(environment_details, file, indent=4)

# ============================================================
# SAMPLED MEMORY MONITOR
# ============================================================

class MemoryMonitor:

    def __init__(self):

        self.process = psutil.Process()
        self.stop_event = threading.Event()

        self.baseline = (
            self.process.memory_info().rss / 1024**2
        )

        self.peak = self.baseline

        self.thread = threading.Thread(
            target=self.monitor,
            daemon=True
        )

    def monitor(self):

        while not self.stop_event.is_set():

            current = (
                self.process.memory_info().rss / 1024**2
            )

            self.peak = max(self.peak, current)

            self.stop_event.wait(0.05)

    def start(self):

        self.thread.start()

    def stop(self):

        self.stop_event.set()
        self.thread.join()

        current = (
            self.process.memory_info().rss / 1024**2
        )

        self.peak = max(self.peak, current)

# ============================================================
# DEEP NEURAL NETWORK
# ============================================================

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

        return self.network(x).squeeze(-1)

# ============================================================
# CREATE MODELS
# ============================================================

def create_model(name, seed):

    if name == "Random Forest":

        return RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight=class_weights,
            random_state=seed,
            n_jobs=WORKERS
        )

    if name == "XGBoost":

        return XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=positive_weight,
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=WORKERS
        )

    if name == "LightGBM":

        return LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=0,
            colsample_bytree=0.8,
            scale_pos_weight=positive_weight,
            random_state=seed,
            n_jobs=WORKERS,
            verbosity=-1
        )

    torch.manual_seed(seed)

    return FraudDetectionDNN(X_train.shape[1])

# ============================================================
# DNN TRAINING AND PREDICTION
# ============================================================

X_tensor = torch.from_numpy(X_train)

y_tensor = torch.tensor(
    y_train,
    dtype=torch.float32
)

validation_tensor = torch.from_numpy(X_val)

def train_dnn(model, seed):

    dataset = TensorDataset(X_tensor, y_tensor)

    generator = torch.Generator().manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for features, labels in loader:

            optimizer.zero_grad()

            logits = model(features)

            loss = criterion(logits, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * len(labels)

        if (epoch + 1) % 5 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {total_loss / len(dataset):.6f}"
            )


def predict_scores(model, name):

    if name == "Deep Neural Network":

        model.eval()

        scores = []

        with torch.no_grad():

            for batch in validation_tensor.split(8192):

                predictions = torch.sigmoid(
                    model(batch)
                )

                scores.append(
                    predictions.numpy()
                )

        return np.concatenate(scores)

    return model.predict_proba(X_val)[:, 1]

# ============================================================
# BENCHMARK EXPERIMENTS
# ============================================================

model_names = [
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "Deep Neural Network"
]

results = []
inference_results = []

for name in model_names:

    print("\n" + "=" * 65)
    print("MODEL:", name)
    print("=" * 65)

    for repeat in range(1, TRAIN_REPEATS + 1):

        print(
            f"\nTraining repetition "
            f"{repeat}/{TRAIN_REPEATS}"
        )

        seed = RANDOM_STATE + repeat - 1

        gc.collect()

        model = create_model(name, seed)

        monitor = MemoryMonitor()
        monitor.start()

        start = time.perf_counter()

        try:

            if name == "Deep Neural Network":

                train_dnn(model, seed)

            else:

                model.fit(X_train, y_train)

            training_time = time.perf_counter() - start

        finally:

            monitor.stop()

        # Warm-up inference
        probabilities = predict_scores(model, name)

        inference_times = []

        for run in range(1, INFERENCE_REPEATS + 1):

            start = time.perf_counter()

            probabilities = predict_scores(model, name)

            elapsed = time.perf_counter() - start

            inference_times.append(elapsed)

            inference_results.append({
                "Environment": ENVIRONMENT,
                "Model": name,
                "Training Repetition": repeat,
                "Inference Run": run,
                "Inference Time (s)": elapsed
            })

        median_inference = float(
            np.median(inference_times)
        )

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        result = {
            "Environment": ENVIRONMENT,
            "Model": name,
            "Repetition": repeat,
            "Seed": seed,
            "Training Records": len(y_train),
            "Validation Records": len(y_val),
            "Training Time (s)": training_time,
            "Median Inference Time (s)": median_inference,
            "Throughput (Transactions/s)": (
                len(y_val) / median_inference
            ),
            "Memory Before Training (MiB)": monitor.baseline,
            "Peak Sampled Memory (MiB)": monitor.peak,
            "Memory Increase (MiB)": (
                monitor.peak - monitor.baseline
            ),
            "Precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_val, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_val, predictions, zero_division=0
            ),
            "ROC AUC": roc_auc_score(
                y_val, probabilities
            ),
            "Average Precision": average_precision_score(
                y_val, probabilities
            )
        }

        results.append(result)

        print(f"Training time: {training_time:.6f}s")
        print(f"Inference time: {median_inference:.6f}s")
        print(f"Peak memory: {monitor.peak:.2f} MiB")
        print(
            f"Average precision: "
            f"{result['Average Precision']:.6f}"
        )

        # Save progress after each completed training run
        pd.DataFrame(results).to_csv(
            OUTPUT_DIR / f"{ENVIRONMENT}_Benchmark_Runs.csv",
            index=False
        )

        pd.DataFrame(inference_results).to_csv(
            OUTPUT_DIR / f"{ENVIRONMENT}_Inference_Runs.csv",
            index=False
        )

        del model
        gc.collect()

# ============================================================
# CONSOLIDATED RESULTS
# ============================================================

results_df = pd.DataFrame(results)

summary = results_df.groupby("Model").agg(
    Training_Time_Mean=("Training Time (s)", "mean"),
    Training_Time_SD=("Training Time (s)", "std"),
    Training_Time_Median=("Training Time (s)", "median"),
    Inference_Time_Median=("Median Inference Time (s)", "median"),
    Throughput_Median=("Throughput (Transactions/s)", "median"),
    Peak_Memory_Mean=("Peak Sampled Memory (MiB)", "mean"),
    Memory_Increase_Mean=("Memory Increase (MiB)", "mean"),
    Precision_Mean=("Precision", "mean"),
    Recall_Mean=("Recall", "mean"),
    F1_Mean=("F1 Score", "mean"),
    ROC_AUC_Mean=("ROC AUC", "mean"),
    Average_Precision_Mean=("Average Precision", "mean")
).reset_index()

summary.insert(0, "Environment", ENVIRONMENT)

summary.to_csv(
    OUTPUT_DIR / f"{ENVIRONMENT}_Benchmark_Summary.csv",
    index=False
)

print("\n" + "=" * 65)
print(f"{ENVIRONMENT.upper()} BENCHMARK SUMMARY")
print("=" * 65)

print(summary.round(6).to_string(index=False))

print("\nResults saved to:", OUTPUT_DIR.resolve())

print("=" * 65)
print("BENCHMARK COMPLETED SUCCESSFULLY")
print("=" * 65)