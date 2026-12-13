import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix
)

root = Path(__file__).resolve().parent.parent
outputs = root / "outputs"
figures = root / "figures"

figures.mkdir(exist_ok=True)

print("=" * 65)
print("FINAL COMPARATIVE VISUALISATIONS")
print("=" * 65)

# Consistent academic visualisation style
sns.set_theme(style="whitegrid")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300
})

model_names = [
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "Deep Neural Network"
]

short_names = [
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "DNN"
]

colors = {
    "Random Forest": "#2563EB",
    "XGBoost": "#0D9488",
    "LightGBM": "#7C3AED",
    "Deep Neural Network": "#EA580C"
}

datasets = {
    "Internal_Test": {
        "label_file": "y_Testing.npy",
        "title": "Internal Test Dataset"
    },
    "External_Test": {
        "label_file": "y_External_Test.npy",
        "title": "Additional Held-out Dataset"
    }
}


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        figures / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", filename)


# =================================================
# Figure 14: Comparative ROC curves
# =================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

for ax, (dataset, config) in zip(
    axes, datasets.items()
):

    y = np.load(
        outputs / config["label_file"]
    )

    for model in model_names:

        prefix = model.replace(" ", "_")

        scores = np.load(
            outputs / f"{prefix}_{dataset}_Scores.npy"
        )

        fpr, tpr, _ = roc_curve(y, scores)

        auc_score = roc_auc_score(y, scores)

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            color=colors[model],
            label=f"{model} ({auc_score:.4f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        label="Random classifier"
    )

    ax.set_title(config["title"])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")

fig.suptitle(
    "Comparative Receiver Operating Characteristic Curves",
    fontsize=15
)

save_figure(
    fig,
    "Figure_14_Comparative_ROC_Curves.png"
)


# =================================================
# Figure 15: Precision-recall curves
# =================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

for ax, (dataset, config) in zip(
    axes, datasets.items()
):

    y = np.load(
        outputs / config["label_file"]
    )

    for model in model_names:

        prefix = model.replace(" ", "_")

        scores = np.load(
            outputs / f"{prefix}_{dataset}_Scores.npy"
        )

        precision, recall, _ = (
            precision_recall_curve(y, scores)
        )

        ap = average_precision_score(y, scores)

        ax.plot(
            recall,
            precision,
            linewidth=1.8,
            color=colors[model],
            label=f"{model} (AP={ap:.4f})"
        )

    fraud_rate = y.mean()

    ax.axhline(
        fraud_rate,
        color="grey",
        linestyle="--",
        label=f"Random baseline ({fraud_rate:.4f})"
    )

    ax.set_title(config["title"])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")

fig.suptitle(
    "Comparative Precision-Recall Curves",
    fontsize=15
)

save_figure(
    fig,
    "Figure_15_Comparative_PR_Curves.png"
)


# =================================================
# Figures 16 and 17: Final confusion matrices
# =================================================

for figure_number, (dataset, config) in enumerate(
    datasets.items(),
    start=16
):

    y = np.load(
        outputs / config["label_file"]
    )

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 9)
    )

    for ax, model in zip(
        axes.flatten(), model_names
    ):

        prefix = model.replace(" ", "_")

        predictions = np.load(
            outputs /
            f"{prefix}_{dataset}_Predictions.npy"
        )

        cm = confusion_matrix(
            y,
            predictions,
            labels=[0, 1]
        )

        # Normalise by actual class
        normalised = cm / cm.sum(
            axis=1, keepdims=True
        )

        annotations = np.array([
            [
                f"{cm[i, j]:,}\n"
                f"({normalised[i, j]:.1%})"
                for j in range(2)
            ]
            for i in range(2)
        ])

        sns.heatmap(
            normalised,
            annot=annotations,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=1,
            cbar=False,
            xticklabels=[
                "Legitimate", "Fraudulent"
            ],
            yticklabels=[
                "Legitimate", "Fraudulent"
            ],
            ax=ax
        )

        ax.set_title(model)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

    fig.suptitle(
        "Comparative Confusion Matrices - "
        + config["title"],
        fontsize=15
    )

    save_figure(
        fig,
        f"Figure_{figure_number}_{dataset}_Confusion_Matrices.png"
    )


# =================================================
# Figure 18: Predictive performance comparison
# =================================================

results = pd.read_csv(
    outputs / "Final_Model_Evaluation.csv"
)

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

metrics = [
    "Precision",
    "Recall",
    "F1 Score",
    "Average Precision"
]

for ax, metric in zip(
    axes.flatten(), metrics
):

    internal = results[
        results["Dataset"] == "Internal_Test"
    ].set_index("Model").loc[model_names]

    external = results[
        results["Dataset"] == "External_Test"
    ].set_index("Model").loc[model_names]

    x = np.arange(len(model_names))
    width = 0.35

    bars1 = ax.bar(
        x - width / 2,
        internal[metric],
        width,
        label="Internal Test",
        color="#2563EB"
    )

    bars2 = ax.bar(
        x + width / 2,
        external[metric],
        width,
        label="Additional Test",
        color="#0D9488"
    )

    ax.bar_label(
        bars1,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

    ax.bar_label(
        bars2,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

    ax.set_title(metric)
    ax.set_xticks(x, short_names)
    ax.tick_params(axis="x", rotation=15)
    ax.set_ylim(0, 1)
    ax.legend()

fig.suptitle(
    "Final Predictive Performance Comparison",
    fontsize=15
)

save_figure(
    fig,
    "Figure_18_Predictive_Performance_Comparison.png"
)


# =================================================
# Figure 19: Computational efficiency comparison
# =================================================

benchmark = pd.read_csv(
    outputs / "Computational_Benchmark_Summary.csv"
)

benchmark = benchmark.set_index(
    "Model"
).loc[model_names]

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 10)
)

computational_metrics = [
    (
        "Selected Training Time (s)",
        "Selected Model Training Time",
        "Seconds",
        True
    ),
    (
        "Median Inference Time (s)",
        "Median Batch Inference Time",
        "Seconds",
        True
    ),
    (
        "Baseline Peak Memory (MiB)",
        "Baseline Peak Sampled Memory",
        "MiB",
        False
    ),
    (
        "Selected Model Size (MiB)",
        "Selected Model Storage Size",
        "MiB",
        True
    )
]

for ax, config in zip(
    axes.flatten(),
    computational_metrics
):

    column, title, ylabel, log_scale = config

    values = benchmark[column]

    bars = ax.bar(
        short_names,
        values,
        color=[
            colors[model]
            for model in model_names
        ]
    )

    if log_scale:
        ax.set_yscale("log")

    ax.bar_label(
        bars,
        labels=[
            f"{value:.3f}"
            for value in values
        ],
        padding=4,
        fontsize=10
    )

    ax.set_title(title)

    ax.set_ylabel(
        ylabel + (
            " (log scale)" if log_scale else ""
        )
    )

    ax.tick_params(
        axis="x",
        rotation=15
    )

    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.3)
    ax.grid(axis="x", visible=False)

    if not log_scale:
        ax.set_ylim(0, max(values) * 1.20)
    else:
        ax.set_ylim(top=max(values) * 2)

fig.suptitle(
    "Computational Efficiency of Fraud Detection Models",
    fontsize=15
)

save_figure(
    fig,
    "Figure_19_Computational_Efficiency.png"
)


# =================================================
# Figure 20: Repeated inference measurements
# =================================================

runs = pd.read_csv(
    outputs / "Repeated_Inference_Benchmark.csv"
)

fig, ax = plt.subplots(figsize=(10, 6))

sns.boxplot(
    data=runs,
    x="Model",
    y="Inference Time (s)",
    order=model_names,
    hue="Model",
    palette=colors,
    legend=False,
    ax=ax
)

sns.stripplot(
    data=runs,
    x="Model",
    y="Inference Time (s)",
    order=model_names,
    color="black",
    size=5,
    jitter=False,
    ax=ax
)

ax.set_yscale("log")

ax.set_title(
    "Repeated Inference Time Across Five Runs"
)

ax.set_xlabel("Machine Learning Model")
ax.set_ylabel("Inference Time (seconds, log scale)")

save_figure(
    fig,
    "Figure_20_Repeated_Inference_Boxplot.png"
)


# =================================================
# Consolidated academic results table
# =================================================

benchmark_columns = [
    "Model",
    "Selected Training Time (s)",
    "Additional Search Time (s)",
    "Median Inference Time (s)",
    "Selected Model Size (MiB)",
    "Baseline Peak Memory (MiB)"
]

summary = results.merge(
    benchmark.reset_index()[benchmark_columns],
    on="Model",
    how="left"
)

summary.to_csv(
    outputs / "Consolidated_Academic_Results.csv",
    index=False
)

print("\nConsolidated academic results saved.")
print("\nSeven comparative figures generated successfully.")
print("All figures saved at 300 DPI.")
print("\nComparative visualisation completed.")