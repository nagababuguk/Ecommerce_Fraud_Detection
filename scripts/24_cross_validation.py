from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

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

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = BASE_DIR / "figures"

FIGURES_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 3
MAX_RECORDS = 200000
WORKERS = 4
EPOCHS = 20
BATCH_SIZE = 2048

torch.set_num_threads(WORKERS)

sns.set_theme(style="whitegrid")

print("=" * 65)
print("STRATIFIED CROSS-VALIDATION")
print("=" * 65)

# ============================================================
# LOAD UNTRANSFORMED TRAINING DATA
# ============================================================

df = pd.read_csv(
    OUTPUTS_DIR / "Training_Dataset.csv"
)

target = "Is Fraudulent"

numerical_features = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour",
    "Transaction Day",
    "Transaction Month",
    "Day of Week",
    "Is Weekend",
    "Address Mismatch"
]

categorical_features = [
    "Payment Method",
    "Product Category",
    "Device Used"
]

required_columns = (
    numerical_features
    + categorical_features
    + [target]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df = df[required_columns].copy()

df.loc[df["Customer Age"] < 0, "Customer Age"] = np.nan

# Stratified sampling for computational feasibility
if MAX_RECORDS < len(df):

    df, _ = train_test_split(
        df,
        train_size=MAX_RECORDS,
        stratify=df[target],
        random_state=RANDOM_STATE
    )

df = df.reset_index(drop=True)

X = df.drop(columns=[target])
y = df[target].to_numpy(dtype=int)

print("Cross-validation records:", len(df))
print("Number of folds:", N_SPLITS)
print("Fraud rate:", round(y.mean() * 100, 4), "%")

# ============================================================
# FOLD-SPECIFIC PREPROCESSING
# ============================================================

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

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

    return ColumnTransformer([
        ("numerical", numeric_pipeline, numerical_features),
        ("categorical", categorical_pipeline,
         categorical_features)
    ])

# ============================================================
# DNN ARCHITECTURE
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


def train_dnn(X_train, y_train, X_val, weight, seed):

    torch.manual_seed(seed)

    X_tensor = torch.tensor(
        X_train, dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_train, dtype=torch.float32
    )

    validation_tensor = torch.tensor(
        X_val, dtype=torch.float32
    )

    dataset = TensorDataset(X_tensor, y_tensor)

    generator = torch.Generator().manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    model = FraudDetectionDNN(
        X_train.shape[1]
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(weight)
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    start = time.perf_counter()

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
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"| Loss: {total_loss / len(dataset):.6f}"
            )

    training_time = time.perf_counter() - start

    model.eval()

    probabilities = []

    with torch.no_grad():

        for batch in validation_tensor.split(8192):

            scores = torch.sigmoid(model(batch))

            probabilities.append(scores.numpy())

    return np.concatenate(probabilities), training_time

# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

results = []

for fold, (train_idx, val_idx) in enumerate(
    cv.split(X, y),
    start=1
):

    print("\n" + "=" * 65)
    print(f"FOLD {fold}/{N_SPLITS}")
    print("=" * 65)

    X_fold_train_raw = X.iloc[train_idx]
    X_fold_val_raw = X.iloc[val_idx]

    y_fold_train = y[train_idx]
    y_fold_val = y[val_idx]

    preprocess_start = time.perf_counter()

    preprocessor = create_preprocessor()

    X_fold_train = preprocessor.fit_transform(
        X_fold_train_raw
    ).astype(np.float32)

    X_fold_val = preprocessor.transform(
        X_fold_val_raw
    ).astype(np.float32)

    preprocess_time = (
        time.perf_counter() - preprocess_start
    )

    negative_count = np.sum(y_fold_train == 0)
    positive_count = np.sum(y_fold_train == 1)

    weight = float(
        negative_count / positive_count
    )

    total = len(y_fold_train)

    class_weights = {
        0: total / (2 * negative_count),
        1: total / (2 * positive_count)
    }

    print("Fold training:", X_fold_train.shape)
    print("Fold validation:", X_fold_val.shape)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight=class_weights,
            random_state=RANDOM_STATE,
            n_jobs=WORKERS
        ),

        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=weight,
            tree_method="hist",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=WORKERS
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=weight,
            random_state=RANDOM_STATE,
            n_jobs=WORKERS,
            verbosity=-1
        ),

        "Deep Neural Network": None
    }

    for model_name, model in models.items():

        print("\nTraining:", model_name)

        if model_name == "Deep Neural Network":

            probabilities, training_time = train_dnn(
                X_fold_train,
                y_fold_train,
                X_fold_val,
                weight,
                RANDOM_STATE + fold
            )

        else:

            start = time.perf_counter()

            model.fit(
                X_fold_train,
                y_fold_train
            )

            training_time = (
                time.perf_counter() - start
            )

            probabilities = model.predict_proba(
                X_fold_val
            )[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        result = {
            "Model": model_name,
            "Fold": fold,
            "Training Records": len(y_fold_train),
            "Validation Records": len(y_fold_val),
            "Precision": precision_score(
                y_fold_val,
                predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_fold_val,
                predictions,
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_fold_val,
                predictions,
                zero_division=0
            ),
            "ROC AUC": roc_auc_score(
                y_fold_val,
                probabilities
            ),
            "Average Precision": average_precision_score(
                y_fold_val,
                probabilities
            ),
            "Preprocessing Time (s)": preprocess_time,
            "Training Time (s)": training_time
        }

        results.append(result)

        print("Results:")

        for key, value in result.items():

            if isinstance(value, (float, np.floating)):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

        # Save progress after each model
        pd.DataFrame(results).to_csv(
            OUTPUTS_DIR / "Cross_Validation_Fold_Results.csv",
            index=False
        )

# ============================================================
# CROSS-VALIDATION SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

metrics = [
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC",
    "Average Precision",
    "Training Time (s)"
]

summary = results_df.groupby("Model")[metrics].agg(
    ["mean", "std"]
)

summary.columns = [
    f"{metric} {statistic}"
    for metric, statistic in summary.columns
]

summary = summary.reset_index()

summary.to_csv(
    OUTPUTS_DIR / "Cross_Validation_Summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("CROSS-VALIDATION SUMMARY")
print("=" * 65)

print(summary.round(6).to_string(index=False))

# ============================================================
# FIGURE 30 - CROSS-VALIDATION PERFORMANCE
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

for ax, metric, colour in [
    (axes[0], "Average Precision", "#2563EB"),
    (axes[1], "F1 Score", "#0D9488")
]:

    ax.bar(
        summary["Model"],
        summary[f"{metric} mean"],
        yerr=summary[f"{metric} std"],
        capsize=5,
        color=colour
    )

    ax.set_title(f"Cross-Validation {metric}")
    ax.set_ylabel(f"Mean {metric}")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=25)

fig.suptitle("Stratified 3-Fold Cross-Validation: Mean ± SD")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_30_Cross_Validation_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nCross-validation results saved.")
print("Figure 30 saved successfully.")

print("=" * 65)
print("CROSS-VALIDATION COMPLETED")
print("=" * 65)