from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = BASE_DIR / "figures"

OUTPUTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

RANDOM_STATE = 42

print("=" * 65)
print("CLASS IMBALANCE STRATEGY COMPARISON")
print("=" * 65)

# ============================================================
# LOAD TRAINING AND VALIDATION DATA
# ============================================================

X_train = np.load(
    OUTPUTS_DIR / "X_Training.npy"
).astype(np.float32)

y_train = np.load(
    OUTPUTS_DIR / "y_Training.npy"
).ravel()

X_val = np.load(
    OUTPUTS_DIR / "X_Validation.npy"
).astype(np.float32)

y_val = np.load(
    OUTPUTS_DIR / "y_Validation.npy"
).ravel()

negative_count = int(np.sum(y_train == 0))
positive_count = int(np.sum(y_train == 1))

positive_weight = negative_count / positive_count

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print("Legitimate transactions:", negative_count)
print("Fraudulent transactions:", positive_count)

print(f"Imbalance ratio: {positive_weight:.4f}:1")

# ============================================================
# EXPERIMENT STRATEGIES
# ============================================================

strategies = [
    "Unweighted Baseline",
    "Class Weighting",
    "Random Undersampling",
    "Random Oversampling"
]

results = []

for strategy in strategies:

    print("\n" + "=" * 65)
    print("Strategy:", strategy)
    print("=" * 65)

    sampling_start = time.perf_counter()

    X_current = X_train
    y_current = y_train
    weight = 1.0

    # Apply changes to training data only
    if strategy == "Class Weighting":

        weight = positive_weight

    elif strategy == "Random Undersampling":

        sampler = RandomUnderSampler(
            sampling_strategy=0.25,
            random_state=RANDOM_STATE
        )

        X_current, y_current = sampler.fit_resample(
            X_train, y_train
        )

    elif strategy == "Random Oversampling":

        sampler = RandomOverSampler(
            sampling_strategy=0.25,
            random_state=RANDOM_STATE
        )

        X_current, y_current = sampler.fit_resample(
            X_train, y_train
        )

    sampling_time = time.perf_counter() - sampling_start

    current_negative = int(np.sum(y_current == 0))
    current_positive = int(np.sum(y_current == 1))

    print("Training records:", len(y_current))
    print("Legitimate:", current_negative)
    print("Fraudulent:", current_positive)
    print("Positive class weight:", weight)

    # Keep model parameters fixed across strategies
    model = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=4
    )

    print("\nTraining model...")

    start_time = time.perf_counter()

    model.fit(X_current, y_current)

    training_time = time.perf_counter() - start_time

    probabilities = model.predict_proba(X_val)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    result = {
        "Strategy": strategy,
        "Training Records": len(y_current),
        "Legitimate": current_negative,
        "Fraudulent": current_positive,
        "Fraud Rate (%)": (
            current_positive / len(y_current) * 100
        ),
        "Accuracy": accuracy_score(y_val, predictions),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_val, probabilities),
        "Average Precision": average_precision_score(
            y_val, probabilities
        ),
        "Sampling Time (s)": sampling_time,
        "Training Time (s)": training_time,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp
    }

    results.append(result)

    for key, value in result.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.6f}")

        else:
            print(f"{key}: {value}")

    del model, X_current, y_current

# ============================================================
# SAVE COMPARATIVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUTS_DIR / "Class_Imbalance_Comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("CLASS IMBALANCE COMPARISON SUMMARY")
print("=" * 65)

print(
    results_df[
        [
            "Strategy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC",
            "Average Precision",
            "Training Time (s)"
        ]
    ].round(6).to_string(index=False)
)

# ============================================================
# FIGURE 28 - PREDICTIVE PERFORMANCE
# ============================================================

metrics = [
    "Precision",
    "Recall",
    "F1 Score",
    "Average Precision"
]

fig, ax = plt.subplots(figsize=(12, 7))

results_df.set_index("Strategy")[metrics].plot(
    kind="bar",
    ax=ax,
    color=[
        "#2563EB",
        "#0D9488",
        "#7C3AED",
        "#EA580C"
    ]
)

ax.set_title("Class Imbalance Strategy Comparison")
ax.set_xlabel("Imbalance Handling Strategy")
ax.set_ylabel("Validation Metric Score")
ax.set_ylim(0, 1)

plt.xticks(rotation=15, ha="right")

ax.legend(loc="upper right")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_28_Imbalance_Performance_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# FIGURE 29 - COMPUTATIONAL COMPARISON
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

axes[0].bar(
    results_df["Strategy"],
    results_df["Training Records"],
    color="#2563EB"
)

axes[0].set_title("Training Dataset Size")
axes[0].set_ylabel("Number of Transactions")
axes[0].tick_params(axis="x", rotation=25)

axes[1].bar(
    results_df["Strategy"],
    results_df["Training Time (s)"],
    color="#EA580C"
)

axes[1].set_title("Model Training Time")
axes[1].set_ylabel("Seconds")
axes[1].tick_params(axis="x", rotation=25)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_29_Imbalance_Computational_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nResults saved successfully.")
print("Figures 28 and 29 saved successfully.")

print("=" * 65)
print("CLASS IMBALANCE COMPARISON COMPLETED")
print("=" * 65)