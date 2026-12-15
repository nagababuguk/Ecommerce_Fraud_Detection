from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = BASE_DIR / "figures"

RANDOM_STATE = 42

sns.set_theme(style="whitegrid")

print("=" * 65)
print("FEATURE ABLATION ANALYSIS")
print("=" * 65)

# ============================================================
# LOAD ORIGINAL TRAINING AND VALIDATION DATA
# ============================================================

train_df = pd.read_csv(
    OUTPUTS_DIR / "Training_Dataset.csv"
)

val_df = pd.read_csv(
    OUTPUTS_DIR / "Validation_Dataset.csv"
)

target = "Is Fraudulent"

y_train = train_df[target].to_numpy()
y_val = val_df[target].to_numpy()

train_df.loc[
    train_df["Customer Age"] < 0,
    "Customer Age"
] = np.nan

val_df.loc[
    val_df["Customer Age"] < 0,
    "Customer Age"
] = np.nan

positive_weight = (
    np.sum(y_train == 0)
    / np.sum(y_train == 1)
)

print("Training records:", len(train_df))
print("Validation records:", len(val_df))
print("Positive weight:", positive_weight)

# ============================================================
# FEATURE GROUPS
# ============================================================

original_numerical = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour"
]

categorical = [
    "Payment Method",
    "Product Category",
    "Device Used"
]

engineered = [
    "Transaction Day",
    "Transaction Month",
    "Day of Week",
    "Is Weekend",
    "Address Mismatch"
]

configurations = {
    "Original Predictors": (
        original_numerical,
        categorical
    ),

    "Full Feature Set": (
        original_numerical + engineered,
        categorical
    ),

    "Numerical and Engineered Only": (
        original_numerical + engineered,
        []
    )
}

results = []

# ============================================================
# FEATURE ABLATION EXPERIMENTS
# ============================================================

for name, (numerical, categories) in configurations.items():

    print("\n" + "=" * 65)
    print("Configuration:", name)
    print("=" * 65)

    required_columns = numerical + categories

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    transformers = [
        ("numerical", numeric_pipeline, numerical)
    ]

    if categories:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categories
            )
        )

    preprocessor = ColumnTransformer(transformers)

    preprocess_start = time.perf_counter()

    X_train = preprocessor.fit_transform(
        train_df[required_columns]
    ).astype(np.float32)

    X_val = preprocessor.transform(
        val_df[required_columns]
    ).astype(np.float32)

    preprocess_time = (
        time.perf_counter() - preprocess_start
    )

    print("Original features:", len(required_columns))
    print("Transformed features:", X_train.shape[1])

    model = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=positive_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=4
    )

    print("Training XGBoost...")

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    probabilities = model.predict_proba(X_val)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    result = {
        "Configuration": name,
        "Original Features": len(required_columns),
        "Transformed Features": X_train.shape[1],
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
        ),
        "Preprocessing Time (s)": preprocess_time,
        "Training Time (s)": training_time
    }

    results.append(result)

    for key, value in result.items():

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    del X_train, X_val, model

# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUTS_DIR / "Feature_Ablation_Results.csv",
    index=False
)

print("\n" + "=" * 65)
print("FEATURE ABLATION SUMMARY")
print("=" * 65)

print(results_df.round(6).to_string(index=False))

# ============================================================
# FIGURE 31 - PREDICTIVE PERFORMANCE
# ============================================================

fig, ax = plt.subplots(figsize=(12, 7))

results_df.set_index("Configuration")[
    ["F1 Score", "ROC AUC", "Average Precision"]
].plot(
    kind="bar",
    ax=ax,
    color=["#2563EB", "#0D9488", "#EA580C"]
)

ax.set_title("Predictive Performance Across Feature Sets")
ax.set_ylabel("Validation Metric Score")
ax.set_xlabel("Feature Configuration")
ax.set_ylim(0, 1)

plt.xticks(rotation=15, ha="right")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_31_Feature_Ablation_Performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ============================================================
# FIGURE 32 - COMPUTATIONAL COMPARISON
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

bars = axes[0].bar(
    results_df["Configuration"],
    results_df["Transformed Features"],
    color="#2563EB"
)

axes[0].bar_label(bars)
axes[0].set_title("Transformed Feature Dimensions")
axes[0].set_ylabel("Number of Features")
axes[0].tick_params(axis="x", rotation=20)

bars = axes[1].bar(
    results_df["Configuration"],
    results_df["Training Time (s)"],
    color="#EA580C"
)

axes[1].bar_label(bars, fmt="%.2f")

axes[1].set_title("Training Time by Feature Set")
axes[1].set_ylabel("Training Time (Seconds)")
axes[1].tick_params(axis="x", rotation=20)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_32_Feature_Ablation_Efficiency.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nFeature ablation results saved successfully.")
print("Figures 31 and 32 saved successfully.")

print("=" * 65)
print("FEATURE ABLATION ANALYSIS COMPLETED")
print("=" * 65)