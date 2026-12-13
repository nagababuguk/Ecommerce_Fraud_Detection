import numpy as np
import pandas as pd
import joblib
import json
import time
import psutil
import platform
import gc
import sys

import torch
import torch.nn as nn

from pathlib import Path

root = Path(__file__).resolve().parent.parent
outputs = root / "outputs"
models = root / "models"

REPETITIONS = 5

torch.set_num_threads(4)
torch.set_num_interop_threads(1)

print("=" * 65)
print("COMPUTATIONAL BENCHMARKING")
print("=" * 65)

# Record hardware and software environment
environment = {
    "Operating System": platform.platform(),
    "Processor": platform.processor(),
    "Physical CPU Cores": psutil.cpu_count(logical=False),
    "Logical CPU Cores": psutil.cpu_count(logical=True),
    "Total RAM (GiB)": (
        psutil.virtual_memory().total / (1024 ** 3)
    ),
    "Python Version": platform.python_version(),
    "PyTorch Version": str(torch.__version__),
    "NumPy Version": np.__version__,
    "Pandas Version": pd.__version__,
    "Benchmark Device": "CPU",
    "Configured Model Workers": 4,
    "Inference Repetitions": REPETITIONS
}

print("\nSYSTEM CONFIGURATION")

for key, value in environment.items():
    print(f"{key}: {value}")

with open(
    outputs / "Benchmark_Environment.json",
    "w"
) as file:

    json.dump(environment, file, indent=4)

# Load internal test features
X = np.load(outputs / "X_Testing.npy")

feature_names = pd.read_csv(
    outputs / "Transformed_Feature_Names.csv"
)["Feature"].tolist()

X_df = pd.DataFrame(
    X,
    columns=feature_names
)

X_tensor = torch.from_numpy(
    X.astype(np.float32, copy=False)
)

# Load frozen thresholds
with open(
    outputs / "Optimised_Thresholds.json"
) as file:

    thresholds = json.load(file)


# Define neural network architecture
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


# Model file configurations
configurations = [
    {
        "name": "Random Forest",
        "model_file": "Optimised_Random_Forest.joblib",
        "baseline": "Random_Forest_Results.csv",
        "optimisation": "RF_Optimisation_Results.csv",
        "parameters": "RF_Best_Parameters.json"
    },
    {
        "name": "XGBoost",
        "model_file": "Optimised_XGBoost.joblib",
        "baseline": "XGBoost_Results.csv",
        "optimisation": "XGB_Optimisation_Results.csv",
        "parameters": "XGB_Best_Parameters.json"
    },
    {
        "name": "LightGBM",
        "model_file": "Optimised_LightGBM.joblib",
        "baseline": "LightGBM_Results.csv",
        "optimisation": "LGBM_Optimisation_Results.csv",
        "parameters": "LGBM_Best_Parameters.json"
    },
    {
        "name": "Deep Neural Network",
        "model_file": "Optimised_DNN.pth",
        "baseline": "DNN_Results.csv",
        "optimisation": "DNN_Optimisation_Results.csv",
        "parameters": "DNN_Best_Parameters.json"
    }
]

summary = []
all_runs = []

print("\nBenchmark records:", len(X))

# Benchmark one model at a time
for config in configurations:

    name = config["name"]

    print("\n" + "=" * 65)
    print("Model:", name)

    model_path = models / config["model_file"]

    checkpoint = None

    # Load model
    if name == "Deep Neural Network":

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        model = FraudDetectionDNN(
            checkpoint["input_size"],
            checkpoint["hidden_layers"],
            checkpoint["dropout"]
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.eval()

    else:

        model = joblib.load(model_path)

    threshold = thresholds[name]

    # Define consistent inference procedure
    def predict():

        if name == "Deep Neural Network":

            batches = []

            with torch.no_grad():

                for batch in X_tensor.split(
                    checkpoint["batch_size"]
                ):

                    probabilities = torch.sigmoid(
                        model(batch)
                    )

                    batches.append(
                        probabilities.numpy()
                    )

            scores = np.concatenate(
                batches
            ).reshape(-1)

        elif name == "LightGBM":

            scores = model.predict_proba(
                X_df
            )[:, 1]

        else:

            scores = model.predict_proba(
                X
            )[:, 1]

        return (scores >= threshold).astype(int)

    # Perform one warm-up run
    print("Warming up model...")

    warmup = predict()
    del warmup

    # Repeat inference measurements
    times = []

    for run in range(1, REPETITIONS + 1):

        start = time.perf_counter()

        predictions = predict()

        duration = time.perf_counter() - start

        times.append(duration)

        all_runs.append({
            "Model": name,
            "Run": run,
            "Records": len(X),
            "Inference Time (s)": duration,
            "Transactions per Second": len(X) / duration
        })

        print(
            f"Run {run}: {duration:.6f} seconds"
        )

        del predictions

    # Load previously recorded training results
    baseline = pd.read_csv(
        outputs / config["baseline"]
    ).iloc[0]

    optimisation = pd.read_csv(
        outputs / config["optimisation"]
    )

    selected = optimisation.sort_values(
        "Average Precision",
        ascending=False
    ).iloc[0]

    with open(
        outputs / config["parameters"]
    ) as file:

        selection = json.load(file)

    median_time = float(np.median(times))

    result = {
        "Model": name,

        "Baseline Training Time (s)":
            baseline["Training Time (s)"],

        "Selected Training Time (s)":
            selected["Training Time (s)"],

        "Additional Search Time (s)":
            selection["search_time_seconds"],

        "Baseline Peak Memory (MiB)":
            baseline["Peak Sampled Memory (MB)"],

        "Baseline Memory Increase (MiB)":
            baseline["Peak Memory Increase (MB)"],

        "Selected Model Size (MiB)":
            model_path.stat().st_size / (1024 ** 2),

        "Median Inference Time (s)":
            median_time,

        "Mean Inference Time (s)":
            float(np.mean(times)),

        "Inference Time SD (s)":
            float(np.std(times, ddof=1)),

        "Minimum Inference Time (s)":
            min(times),

        "Maximum Inference Time (s)":
            max(times),

        "Median Throughput (Transactions/s)":
            len(X) / median_time
    }

    summary.append(result)

    print("\nMedian inference time:",
          f"{median_time:.6f} seconds")

    print("Median throughput:",
          f"{len(X) / median_time:,.2f}")

    # Release model before next benchmark
    del predict
    del model
    del checkpoint

    gc.collect()

# Save repeated inference measurements
runs_df = pd.DataFrame(all_runs)

runs_df.to_csv(
    outputs / "Repeated_Inference_Benchmark.csv",
    index=False
)

# Save computational summary
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    outputs / "Computational_Benchmark_Summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("COMPUTATIONAL BENCHMARK SUMMARY")
print("=" * 65)

print(summary_df.to_string(index=False))

print("\nEnvironment details saved.")
print("Repeated inference measurements saved.")
print("Computational benchmark summary saved.")

print("\nComputational benchmarking completed.")