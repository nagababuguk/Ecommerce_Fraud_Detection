import numpy as np
import pandas as pd
import joblib
import json
import time

from pathlib import Path
from xgboost import XGBClassifier

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

root = Path(__file__).resolve().parent.parent
outputs = root / "outputs"
models = root / "models"

RANDOM_STATE = 42

print("=" * 65)
print("XGBOOST HYPERPARAMETER OPTIMISATION")
print("=" * 65)

# Load training and validation datasets
X_train = np.load(outputs / "X_Training.npy")
y_train = np.load(outputs / "y_Training.npy")

X_val = np.load(outputs / "X_Validation.npy")
y_val = np.load(outputs / "y_Validation.npy")

# Load class weighting configuration
with open(
    outputs / "Class_Weight_Configuration.json"
) as file:
    config = json.load(file)

positive_weight = config["scale_pos_weight"]

# Candidate hyperparameter configurations
candidates = [
    {
        "n_estimators": 150,
        "max_depth": 4,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    {
        "n_estimators": 150,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.9,
        "colsample_bytree": 0.9
    }
]

# Load previously trained baseline model
best_model = joblib.load(
    models / "XGBoost_Model.joblib"
)

baseline_results = pd.read_csv(
    outputs / "XGBoost_Results.csv"
).iloc[0]

best_score = float(
    baseline_results["Average Precision"]
)

best_parameters = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8
}

results = [{
    "Candidate": "Baseline",
    **best_parameters,
    "Average Precision": best_score,
    "ROC AUC": baseline_results["ROC AUC"],
    "Precision": baseline_results["Precision"],
    "Recall": baseline_results["Recall"],
    "F1 Score": baseline_results["F1 Score"],
    "Training Time (s)": (
        baseline_results["Training Time (s)"]
    )
}]

search_start = time.perf_counter()

print(
    f"\nBaseline average precision: "
    f"{best_score:.6f}"
)

# Train and evaluate candidate models
for index, params in enumerate(candidates, start=1):

    print("\n" + "=" * 65)
    print(f"Candidate {index}/{len(candidates)}")
    print("Parameters:", params)

    model = XGBClassifier(
        **params,
        scale_pos_weight=positive_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        device="cpu",
        random_state=RANDOM_STATE,
        n_jobs=4
    )

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = (
        time.perf_counter() - start_time
    )

    # Validation predictions
    probabilities = model.predict_proba(X_val)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # Calculate evaluation metrics
    ap = average_precision_score(
        y_val, probabilities
    )

    roc_auc = roc_auc_score(
        y_val, probabilities
    )

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "Candidate": index,
        **params,
        "Average Precision": ap,
        "ROC AUC": roc_auc,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Training Time (s)": training_time
    })

    print(f"Average precision: {ap:.6f}")
    print(f"ROC AUC: {roc_auc:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")
    print(f"F1 score: {f1:.6f}")
    print(f"Training time: {training_time:.4f}s")

    # Select model using average precision
    if ap > best_score:

        best_score = ap
        best_parameters = params.copy()
        best_model = model

        print("New best model identified.")

    del model

search_time = (
    time.perf_counter() - search_start
)

# Consolidate optimisation results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Average Precision",
    ascending=False
)

results_df.to_csv(
    outputs / "XGB_Optimisation_Results.csv",
    index=False
)

# Save selected model
joblib.dump(
    best_model,
    models / "Optimised_XGBoost.joblib"
)

# Save selected hyperparameters
with open(
    outputs / "XGB_Best_Parameters.json",
    "w"
) as file:

    json.dump({
        "best_parameters": best_parameters,
        "best_average_precision": best_score,
        "search_time_seconds": search_time
    }, file, indent=4)

print("\n" + "=" * 65)
print("XGBOOST OPTIMISATION RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nBest parameters:")
print(best_parameters)

print(
    f"Best average precision: "
    f"{best_score:.6f}"
)

print(
    f"Total search time: "
    f"{search_time:.4f}s"
)

print("\nOptimised XGBoost model saved.")

print("XGBoost optimisation completed.")