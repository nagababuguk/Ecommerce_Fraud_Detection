from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = BASE_DIR / "figures"

COMPARISON_DIR = OUTPUTS_DIR / "cloud_comparison"

FIGURES_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("LOCAL VERSUS CLOUD COMPARATIVE ANALYSIS")
print("=" * 65)

# ============================================================
# VERIFY EXPERIMENTAL CONFIGURATIONS
# ============================================================

with open(
    COMPARISON_DIR / "Local_Environment.json"
) as file:

    local_environment = json.load(file)

with open(
    COMPARISON_DIR / "Cloud_Environment.json"
) as file:

    cloud_environment = json.load(file)

verification_fields = [
    "Dataset SHA256",
    "CPU Workers",
    "Training Records",
    "Validation Records",
    "Training Repetitions",
    "Inference Repetitions"
]

for field in verification_fields:

    if local_environment[field] != cloud_environment[field]:

        raise ValueError(
            f"Benchmark configuration mismatch: {field}"
        )

    print(f"Verified: {field}")

print("\nLocal and cloud configurations match.")

# ============================================================
# LOAD BENCHMARK RESULTS
# ============================================================

local = pd.read_csv(
    COMPARISON_DIR / "Local_Benchmark_Summary.csv"
)

cloud = pd.read_csv(
    COMPARISON_DIR / "Cloud_Benchmark_Summary.csv"
)

local_runs = pd.read_csv(
    COMPARISON_DIR / "Local_Benchmark_Runs.csv"
)

cloud_runs = pd.read_csv(
    COMPARISON_DIR / "Cloud_Benchmark_Runs.csv"
)

local_inference = pd.read_csv(
    COMPARISON_DIR / "Local_Inference_Runs.csv"
)

cloud_inference = pd.read_csv(
    COMPARISON_DIR / "Cloud_Inference_Runs.csv"
)

model_order = [
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "Deep Neural Network"
]

for summary in [local, cloud]:

    if (
        len(summary) != 4
        or set(summary["Model"]) != set(model_order)
    ):

        raise ValueError(
            "Missing or duplicated model summary."
        )

for runs in [local_runs, cloud_runs]:

    assert len(runs) == 12

    assert not runs.duplicated(
        ["Model", "Repetition"]
    ).any()

    assert set(runs["Model"]) == set(model_order)
    assert runs.groupby("Model").size().eq(3).all()

for runs in [local_inference, cloud_inference]:

    assert len(runs) == 60

    assert not runs.duplicated([
        "Model",
        "Training Repetition",
        "Inference Run"
    ]).any()

    assert set(runs["Model"]) == set(model_order)

    assert runs.groupby([
        "Model",
        "Training Repetition"
    ]).size().eq(5).all()

print("Local training runs verified: 12")
print("Cloud training runs verified: 12")
print("Local inference runs verified: 60")
print("Cloud inference runs verified: 60")

# ============================================================
# BUILD COMPARATIVE DATASET
# ============================================================

comparison = local.merge(
    cloud,
    on="Model",
    suffixes=("_Local", "_Cloud"),
    validate="one_to_one"
)

comparison = (
    comparison.set_index("Model")
    .loc[model_order]
    .reset_index()
)

comparison["Cloud_Local_Training_Ratio"] = (
    comparison["Training_Time_Mean_Cloud"]
    / comparison["Training_Time_Mean_Local"]
)

comparison["Cloud_Local_Inference_Ratio"] = (
    comparison["Inference_Time_Median_Cloud"]
    / comparison["Inference_Time_Median_Local"]
)

comparison["AP_Difference_Cloud_Minus_Local"] = (
    comparison["Average_Precision_Mean_Cloud"]
    - comparison["Average_Precision_Mean_Local"]
)

comparison["F1_Difference_Cloud_Minus_Local"] = (
    comparison["F1_Mean_Cloud"]
    - comparison["F1_Mean_Local"]
)

comparison.to_csv(
    COMPARISON_DIR / "Local_Cloud_Comparison.csv",
    index=False
)

print("\nLOCAL VERSUS CLOUD SUMMARY")

print(
    comparison[[
        "Model",
        "Training_Time_Mean_Local",
        "Training_Time_Mean_Cloud",
        "Cloud_Local_Training_Ratio",
        "Inference_Time_Median_Local",
        "Inference_Time_Median_Cloud",
        "Cloud_Local_Inference_Ratio",
        "AP_Difference_Cloud_Minus_Local"
    ]].round(6).to_string(index=False)
)

# ============================================================
# COMMON GRAPH FUNCTION
# ============================================================

labels = ["Random Forest", "XGBoost", "LightGBM", "DNN"]

x = np.arange(len(labels))

width = 0.35

LOCAL_COLOUR = "#2563EB"
CLOUD_COLOUR = "#0D9488"


def comparison_chart(
    local_column,
    cloud_column,
    title,
    ylabel,
    filename,
    log_scale=False,
    local_error=None,
    cloud_error=None
):

    fig, ax = plt.subplots(figsize=(11, 6))

    local_values = comparison[local_column]
    cloud_values = comparison[cloud_column]

    local_bars = ax.bar(
        x - width / 2,
        local_values,
        width,
        label="Local CPU",
        color=LOCAL_COLOUR,
        yerr=local_error,
        capsize=4 if local_error is not None else 0
    )

    cloud_bars = ax.bar(
        x + width / 2,
        cloud_values,
        width,
        label="Cloud CPU",
        color=CLOUD_COLOUR,
        yerr=cloud_error,
        capsize=4 if cloud_error is not None else 0
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()

    if log_scale:

        ax.set_yscale("log")

        minimum = min(
            local_values.min(),
            cloud_values.min()
        )

        maximum = max(
            local_values.max(),
            cloud_values.max()
        )

        ax.set_ylim(minimum / 2, maximum * 2)

    else:

        ax.set_ylim(
            0,
            max(
                local_values.max(),
                cloud_values.max()
            ) * 1.2
        )

    ax.bar_label(local_bars, fmt="%.3g", padding=4)
    ax.bar_label(cloud_bars, fmt="%.3g", padding=4)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


# ============================================================
# FIGURE 33 - TRAINING TIME
# ============================================================

comparison_chart(
    "Training_Time_Mean_Local",
    "Training_Time_Mean_Cloud",
    "Local versus Cloud Mean Training Time (± SD)",
    "Training Time (Seconds, Log Scale)",
    "Figure_33_Local_Cloud_Training_Time.png",
    log_scale=True,
    local_error=comparison["Training_Time_SD_Local"],
    cloud_error=comparison["Training_Time_SD_Cloud"]
)

# ============================================================
# FIGURE 34 - INFERENCE TIME
# ============================================================

comparison_chart(
    "Inference_Time_Median_Local",
    "Inference_Time_Median_Cloud",
    "Local versus Cloud Median Batch Inference Time",
    "Inference Time (Seconds, Log Scale)",
    "Figure_34_Local_Cloud_Inference_Time.png",
    log_scale=True
)

# ============================================================
# FIGURE 35 - PREDICTIVE PERFORMANCE
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics = [
    ("Precision_Mean", "Mean Precision"),
    ("Recall_Mean", "Mean Recall"),
    ("F1_Mean", "Mean F1 Score"),
    ("Average_Precision_Mean", "Mean Average Precision")
]

for ax, (metric, title) in zip(axes.flat, metrics):

    ax.bar(
        x - width / 2,
        comparison[f"{metric}_Local"],
        width,
        label="Local CPU",
        color=LOCAL_COLOUR
    )

    ax.bar(
        x + width / 2,
        comparison[f"{metric}_Cloud"],
        width,
        label="Cloud CPU",
        color=CLOUD_COLOUR
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.set_ylim(0, 1)

    ax.legend()

fig.suptitle(
    "Local versus Cloud Predictive Performance",
    fontsize=15,
    fontweight="bold"
)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_35_Local_Cloud_Predictive_Performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved: Figure_35_Local_Cloud_Predictive_Performance.png")

# ============================================================
# FIGURE 36 - MEMORY COMPARISON
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

memory_metrics = [
    ("Peak_Memory_Mean", "Mean Peak Sampled Process Memory"),
    ("Memory_Increase_Mean", "Mean Sampled Memory Increase")
]

for ax, (metric, title) in zip(axes, memory_metrics):

    ax.bar(
        x - width / 2,
        comparison[f"{metric}_Local"],
        width,
        label="Local CPU",
        color=LOCAL_COLOUR
    )

    ax.bar(
        x + width / 2,
        comparison[f"{metric}_Cloud"],
        width,
        label="Cloud CPU",
        color=CLOUD_COLOUR
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)

    ax.set_title(title)
    ax.set_ylabel("Memory (MiB)")
    ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_36_Local_Cloud_Memory_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Saved: Figure_36_Local_Cloud_Memory_Comparison.png")

# ============================================================
# FIGURE 37 - THROUGHPUT COMPARISON
# ============================================================

comparison_chart(
    "Throughput_Median_Local",
    "Throughput_Median_Cloud",
    "Local versus Cloud Batch Inference Throughput",
    "Transactions per Second (Log Scale)",
    "Figure_37_Local_Cloud_Throughput.png",
    log_scale=True
)

# ============================================================
# COMPLETION
# ============================================================

print("\nComparative results saved successfully.")
print("Five additional figures generated.")
print("Figures 33-37 saved at 300 DPI.")

print("=" * 65)
print("LOCAL VERSUS CLOUD COMPARISON COMPLETED")
print("=" * 65)