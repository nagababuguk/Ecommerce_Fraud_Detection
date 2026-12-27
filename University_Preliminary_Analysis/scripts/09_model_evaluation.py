from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import joblib
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from pipeline_paths import (
    new_run_timestamp,
    resolve_modeling_runs,
    write_completion_manifest,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STEP08_DIR = BASE_DIR / "processed_data"
STEP07_PARAMETERS_PATH = BASE_DIR / "models" / "07_model_weight_parameters.json"
STEP05_METADATA_PATH = BASE_DIR / "processed_data" / "05_split_metadata.csv.gz"
STEP08_SCALER_PATH = BASE_DIR / "models" / "08_engineered_standard_scaler.joblib"

TARGET = "Class"
RANDOM_SEED = 42
EXPECTED_PARTITIONS = {
    "Training": (199407, 346),
    "Validation": (42712, 74),
    "Testing": (42688, 72),
}

DNN_EPOCHS = 20
DNN_BATCH_SIZE = 2048
MODEL_WORKERS = 4

RUN_TIMESTAMP = new_run_timestamp(
    BASE_DIR,
    "09_model_evaluation",
    nested_output=True,
)
OUTPUT_DIR = BASE_DIR / "outputs" / "09_model_evaluation" / RUN_TIMESTAMP
LOG_PATH = OUTPUT_DIR / "09_terminal_output.txt"

STEP08_FILES = {
    "Training": (
        "08_train_engineered.csv.gz",
        "08_train_engineered_scaled.csv.gz",
    ),
    "Validation": (
        "08_validation_engineered.csv.gz",
        "08_validation_engineered_scaled.csv.gz",
    ),
    "Testing": (
        "08_test_engineered.csv.gz",
        "08_test_engineered_scaled.csv.gz",
    ),
}


def display(text: str = "") -> None:
    print(text, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(f"{text}\n")


def print_section(title: str) -> None:
    display("\n" + "=" * 72)
    display(title)
    display("=" * 72)


def record_check(
    checks: list[dict[str, str]],
    name: str,
    passed: bool,
    details: str,
) -> None:
    status = "PASS" if passed else "FAIL"
    checks.append({"Check": name, "Status": status, "Details": details})
    display(f"{status}: {name} — {details}")
    if not passed:
        raise AssertionError(f"Data/leakage check failed: {name}. {details}")


def load_step08_data() -> tuple[
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    list[str],
    list[dict[str, str]],
]:
    print_section("LOAD AND VALIDATE STEP 08 DATA")
    manifest_path = STEP08_DIR / "08_feature_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Step 08 manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    features = manifest.get("modelling_features")
    checks: list[dict[str, str]] = []
    record_check(
        checks,
        "Manifest defines 32 predictors and Class target",
        isinstance(features, list)
        and len(features) == 32
        and manifest.get("modelling_feature_count") == 32
        and manifest.get("target") == TARGET
        and manifest.get("feature_order") == features,
        f"feature_count={len(features) if isinstance(features, list) else 'invalid'}, "
        f"target={manifest.get('target')!r}",
    )

    unscaled: dict[str, pd.DataFrame] = {}
    scaled: dict[str, pd.DataFrame] = {}
    expected_columns = [*features, TARGET]

    for partition, (unscaled_name, scaled_name) in STEP08_FILES.items():
        paths = (STEP08_DIR / unscaled_name, STEP08_DIR / scaled_name)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Required Step 08 dataset not found: {path}")

        unscaled_df = pd.read_csv(paths[0], compression="gzip")
        scaled_df = pd.read_csv(paths[1], compression="gzip")
        expected_rows, expected_fraud = EXPECTED_PARTITIONS[partition]

        record_check(
            checks,
            f"{partition} rows, fraud count, and columns",
            len(unscaled_df) == expected_rows
            and len(scaled_df) == expected_rows
            and int(unscaled_df[TARGET].eq(1).sum()) == expected_fraud
            and int(scaled_df[TARGET].eq(1).sum()) == expected_fraud
            and unscaled_df.columns.tolist() == expected_columns
            and scaled_df.columns.tolist() == expected_columns,
            f"rows={len(unscaled_df):,}/{len(scaled_df):,}; "
            f"fraud={int(unscaled_df[TARGET].eq(1).sum())}/"
            f"{int(scaled_df[TARGET].eq(1).sum())}; expected="
            f"{expected_rows:,}/{expected_fraud}; columns={len(unscaled_df.columns)}",
        )
        record_check(
            checks,
            f"{partition} labels and predictors are valid",
            unscaled_df[TARGET].notna().all()
            and scaled_df[TARGET].notna().all()
            and unscaled_df[TARGET].isin([0, 1]).all()
            and scaled_df[TARGET].isin([0, 1]).all()
            and np.isfinite(unscaled_df[features].to_numpy(dtype=np.float64)).all()
            and np.isfinite(scaled_df[features].to_numpy(dtype=np.float64)).all(),
            "binary non-missing Class; all 32 predictors finite",
        )
        record_check(
            checks,
            f"{partition} scaled/unscaled labels match",
            np.array_equal(
                unscaled_df[TARGET].to_numpy(),
                scaled_df[TARGET].to_numpy(),
            ),
            "target sequence unchanged by Step 08 scaling",
        )
        unscaled[partition] = unscaled_df
        scaled[partition] = scaled_df

    record_check(
        checks,
        "Target excluded from predictors",
        TARGET not in features and len(features) == len(set(features)),
        "unique manifest predictor list excludes Class",
    )
    return unscaled, scaled, features, checks


def validate_provenance_and_splits(
    features: list[str],
    checks: list[dict[str, str]],
) -> tuple[dict[int, float], float, float]:
    print_section("VALIDATE SPLITS, WEIGHTS, AND SCALER PROVENANCE")
    if not STEP05_METADATA_PATH.is_file():
        raise FileNotFoundError(f"Step 05 split metadata not found: {STEP05_METADATA_PATH}")
    if not STEP07_PARAMETERS_PATH.is_file():
        raise FileNotFoundError(f"Step 07 model weights not found: {STEP07_PARAMETERS_PATH}")
    if not STEP08_SCALER_PATH.is_file():
        raise FileNotFoundError(f"Step 08 scaler not found: {STEP08_SCALER_PATH}")

    metadata = pd.read_csv(STEP05_METADATA_PATH, compression="gzip")
    expected_metadata_columns = [
        "Original_Row_ID",
        "Duplicate_Group_ID",
        "Assigned_Split",
    ]
    record_check(
        checks,
        "Step 05 metadata schema and row IDs",
        metadata.columns.tolist() == expected_metadata_columns
        and len(metadata) == 284807
        and metadata["Original_Row_ID"].notna().all()
        and metadata["Original_Row_ID"].is_unique
        and metadata["Duplicate_Group_ID"].notna().all(),
        f"rows={len(metadata):,}; columns={metadata.columns.tolist()}",
    )

    split_groups: dict[str, set[str]] = {}
    split_rows: dict[str, set[int]] = {}
    for partition, (expected_rows, _) in EXPECTED_PARTITIONS.items():
        rows = metadata.loc[metadata["Assigned_Split"].eq(partition)]
        split_groups[partition] = set(rows["Duplicate_Group_ID"].astype(str))
        split_rows[partition] = set(rows["Original_Row_ID"].astype(int))
        record_check(
            checks,
            f"{partition} split-metadata row count",
            len(rows) == expected_rows,
            f"observed={len(rows):,}; expected={expected_rows:,}",
        )

    overlap_free = all(
        not (split_rows[left] & split_rows[right])
        and not (split_groups[left] & split_groups[right])
        for left, right in (
            ("Training", "Validation"),
            ("Training", "Testing"),
            ("Validation", "Testing"),
        )
    )
    record_check(
        checks,
        "No row-ID or duplicate-group overlap between splits",
        overlap_free,
        "all three pairwise row and predictor-group intersections are empty",
    )

    with (STEP08_DIR / "08_feature_manifest.json").open("r", encoding="utf-8") as file:
        manifest = json.load(file)
    scaler = joblib.load(STEP08_SCALER_PATH)
    scaler_rows = np.asarray(scaler.n_samples_seen_)
    record_check(
        checks,
        "Step 08 scaler is training-only and matches the feature schema",
        manifest.get("scaler_fitted_on") == "Training engineered predictors only"
        and np.all(scaler_rows == EXPECTED_PARTITIONS["Training"][0])
        and scaler.n_features_in_ == len(features) == 32,
        f"scaler_rows={scaler_rows.tolist()}; features={scaler.n_features_in_}",
    )

    with STEP07_PARAMETERS_PATH.open("r", encoding="utf-8") as file:
        parameters = json.load(file)
    expected_weights = parameters["class_weights"]
    rf_weights = {
        int(label): float(weight)
        for label, weight in parameters["Random_Forest"]["class_weight"].items()
    }
    positive_weight = float(parameters["XGBoost"]["scale_pos_weight"])
    dnn_positive_weight = float(parameters["PyTorch_DNN"]["pos_weight"])
    training_counts = parameters["training_sample_counts"]
    weight_values = [*rf_weights.values(), positive_weight, dnn_positive_weight]
    source_path = Path(parameters["source_training_dataset"])
    weights_valid = (
        training_counts == {"total": 199407, "legitimate": 199061, "fraudulent": 346}
        and rf_weights == {int(key): float(value) for key, value in expected_weights.items()}
        and all(np.isfinite(weight) and weight > 0 for weight in weight_values)
        and np.isclose(positive_weight, parameters["LightGBM"]["scale_pos_weight"])
        and np.isclose(positive_weight, dnn_positive_weight)
        and source_path.name == "05_train.csv.gz"
        and source_path.parent.name == STEP05_METADATA_PATH.parent.name
    )
    record_check(
        checks,
        "Step 07 weights match training-only counts and model parameters",
        weights_valid,
        f"class_weights={rf_weights}; positive_weight={positive_weight:.12g}; "
        f"source={source_path}",
    )
    return rf_weights, positive_weight, dnn_positive_weight


DNN_HIDDEN_LAYERS = (128, 64, 32)
DNN_DROPOUT = 0.2
DNN_LEARNING_RATE = 0.001

TreeModel = RandomForestClassifier | XGBClassifier | LGBMClassifier


def build_tree_models(
    rf_class_weight: dict[int, float],
    positive_weight: float,
) -> tuple[dict[str, TreeModel], dict[str, dict[str, object]]]:
    models: dict[str, TreeModel] = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight=rf_class_weight,
            random_state=RANDOM_SEED,
            n_jobs=MODEL_WORKERS,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=positive_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device="cpu",
            random_state=RANDOM_SEED,
            n_jobs=MODEL_WORKERS,
        ),
        "LightGBM": LGBMClassifier(
            boosting_type="gbdt",
            n_estimators=200,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.05,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            scale_pos_weight=positive_weight,
            objective="binary",
            importance_type="gain",
            device_type="cpu",
            random_state=RANDOM_SEED,
            n_jobs=MODEL_WORKERS,
            verbosity=-1,
        ),
    }
    hyperparameters: dict[str, dict[str, object]] = {
        "Random Forest": {
            "n_estimators": 100,
            "max_depth": 20,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "class_weight": rf_class_weight,
            "random_state": RANDOM_SEED,
            "n_jobs": MODEL_WORKERS,
        },
        "XGBoost": {
            "n_estimators": 150,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": positive_weight,
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "device": "cpu",
            "random_state": RANDOM_SEED,
            "n_jobs": MODEL_WORKERS,
        },
        "LightGBM": {
            "boosting_type": "gbdt",
            "n_estimators": 200,
            "max_depth": 6,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "min_child_samples": 20,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "scale_pos_weight": positive_weight,
            "objective": "binary",
            "importance_type": "gain",
            "device_type": "cpu",
            "random_state": RANDOM_SEED,
            "n_jobs": MODEL_WORKERS,
            "verbosity": -1,
        },
    }
    return models, hyperparameters


class FraudDetectionDNN(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, DNN_HIDDEN_LAYERS[0]),
            nn.ReLU(),
            nn.Dropout(DNN_DROPOUT),
            nn.Linear(DNN_HIDDEN_LAYERS[0], DNN_HIDDEN_LAYERS[1]),
            nn.ReLU(),
            nn.Dropout(DNN_DROPOUT),
            nn.Linear(DNN_HIDDEN_LAYERS[1], DNN_HIDDEN_LAYERS[2]),
            nn.ReLU(),
            nn.Dropout(DNN_DROPOUT),
            nn.Linear(DNN_HIDDEN_LAYERS[2], 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def fit_models(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    train_x_scaled: pd.DataFrame,
    features: list[str],
    rf_class_weight: dict[int, float],
    positive_weight: float,
    dnn_positive_weight: float,
) -> tuple[
    dict[str, TreeModel],
    FraudDetectionDNN,
    dict[str, dict[str, object]],
    dict[str, float],
    list[dict[str, float]],
]:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(MODEL_WORKERS)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    display(
        f"PyTorch {torch.__version__}; device={device}; "
        f"CUDA available={torch.cuda.is_available()}"
    )

    tree_models, hyperparameters = build_tree_models(
        rf_class_weight,
        positive_weight,
    )
    training_times: dict[str, float] = {}
    for name, model in tree_models.items():
        display(f"Training {name} on {len(train_y):,} training rows")
        started = time.perf_counter()
        model.fit(train_x, train_y)
        training_times[name] = time.perf_counter() - started
        display(f"{name} training time: {training_times[name]:.4f} seconds")

    hyperparameters["Deep Neural Network"] = {
        "hidden_layers": list(DNN_HIDDEN_LAYERS),
        "dropout": DNN_DROPOUT,
        "epochs": DNN_EPOCHS,
        "batch_size": DNN_BATCH_SIZE,
        "learning_rate": DNN_LEARNING_RATE,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "pos_weight": dnn_positive_weight,
        "device": "cpu",
        "random_state": RANDOM_SEED,
        "num_threads": MODEL_WORKERS,
    }
    train_tensor = torch.from_numpy(
        train_x_scaled[features].to_numpy(dtype=np.float32)
    )
    target_tensor = torch.from_numpy(
        train_y.to_numpy(dtype=np.float32).reshape(-1, 1)
    )
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        TensorDataset(train_tensor, target_tensor),
        batch_size=DNN_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    dnn_model = FraudDetectionDNN(len(features)).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [dnn_positive_weight],
            dtype=torch.float32,
            device=device,
        )
    )
    optimizer = torch.optim.Adam(
        dnn_model.parameters(),
        lr=DNN_LEARNING_RATE,
    )
    training_history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(DNN_EPOCHS):
        dnn_model.train()
        loss_total = 0.0
        epoch_started = time.perf_counter()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = dnn_model(batch_x.to(device))
            loss = criterion(logits, batch_y.to(device))
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(batch_y)
        epoch_seconds = time.perf_counter() - epoch_started
        epoch_loss = loss_total / len(train_loader.dataset)
        training_history.append({
            "Epoch": float(epoch + 1),
            "Training Loss": epoch_loss,
            "Epoch Training Time (s)": epoch_seconds,
        })
        display(f"DNN epoch {epoch + 1}/{DNN_EPOCHS}: loss={epoch_loss:.6f}")

    training_times["Deep Neural Network"] = time.perf_counter() - started
    display(
        f"DNN training time: "
        f"{training_times['Deep Neural Network']:.4f} seconds"
    )
    return tree_models, dnn_model, hyperparameters, training_times, training_history


def predict_probabilities(
    model_name: str,
    tree_models: dict[str, TreeModel],
    dnn_model: FraudDetectionDNN,
    features: list[str],
    unscaled_df: pd.DataFrame,
    scaled_df: pd.DataFrame,
) -> np.ndarray:
    if model_name == "Deep Neural Network":
        dnn_model.eval()
        tensor = torch.from_numpy(
            scaled_df[features].to_numpy(dtype=np.float32)
        )
        batches: list[np.ndarray] = []
        with torch.no_grad():
            for batch in tensor.split(DNN_BATCH_SIZE):
                logits = dnn_model(batch)
                batches.append(
                    torch.sigmoid(logits).cpu().numpy().reshape(-1)
                )
        return np.concatenate(batches)

    probabilities = tree_models[model_name].predict_proba(
        unscaled_df[features]
    )[:, 1]
    return np.asarray(probabilities, dtype=np.float64)


MODEL_NAMES = [
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "Deep Neural Network",
]


def select_validation_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
) -> float:
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )
    precision = precision[:-1]
    recall = recall[:-1]
    denominator = precision + recall
    f1_values = np.divide(
        2.0 * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    if len(thresholds) == 0 or not np.isfinite(f1_values).all():
        raise ValueError("Validation scores did not produce usable F1 thresholds.")
    best_indices = np.flatnonzero(f1_values == f1_values.max())
    return float(thresholds[best_indices[-1]])


def probability_metrics(
    y_true: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(np.int8)
    return {
        "Precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "Recall": float(recall_score(y_true, predictions, zero_division=0)),
        "F1": float(f1_score(y_true, predictions, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, probabilities)),
        "AP": float(average_precision_score(y_true, probabilities)),
    }


def evaluate_validation(
    y_validation: pd.Series,
    probabilities_by_model: dict[str, np.ndarray],
) -> tuple[dict[str, float], list[dict[str, object]]]:
    print_section("VALIDATION THRESHOLD SELECTION")
    thresholds: dict[str, float] = {}
    rows: list[dict[str, object]] = []
    for name in MODEL_NAMES:
        probabilities = probabilities_by_model[name]
        thresholds[name] = select_validation_threshold(
            y_validation,
            probabilities,
        )
        for threshold_type, cutoff in (
            ("Default", 0.5),
            ("Validation F1 optimum", thresholds[name]),
        ):
            rows.append({
                "Model": name,
                "Threshold Type": threshold_type,
                "Cutoff": cutoff,
                **probability_metrics(y_validation, probabilities, cutoff),
            })
        display(f"{name}: validation-selected cutoff={thresholds[name]:.8f}")
    return thresholds, rows


def evaluate_test(
    y_test: pd.Series,
    probabilities_by_model: dict[str, np.ndarray],
    thresholds: dict[str, float],
    checks: list[dict[str, str]],
) -> tuple[
    pd.DataFrame,
    list[dict[str, object]],
    list[dict[str, object]],
    dict[str, np.ndarray],
]:
    print_section("FINAL TEST EVALUATION — FROZEN VALIDATION CUTOFFS")
    record_check(
        checks,
        "Held-out test class counts",
        len(y_test) == 42688
        and int(y_test.eq(0).sum()) == 42616
        and int(y_test.eq(1).sum()) == 72,
        f"total={len(y_test):,}; legitimate={int(y_test.eq(0).sum()):,}; "
        f"fraud={int(y_test.eq(1).sum()):,}",
    )

    metric_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    report_rows: list[dict[str, object]] = []
    predictions_by_model: dict[str, np.ndarray] = {}
    for name in MODEL_NAMES:
        probabilities = probabilities_by_model[name]
        cutoff = thresholds[name]
        predictions = (probabilities >= cutoff).astype(np.int8)
        predictions_by_model[name] = predictions
        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        ).ravel()
        matrix_valid = (
            len(y_test) == 42688
            and tn + fp + fn + tp == 42688
            and tn + fp == 42616
            and fn + tp == 72
        )
        record_check(
            checks,
            f"{name} test confusion-matrix totals",
            matrix_valid,
            f"total={tn + fp + fn + tp:,}; legitimate={tn + fp:,}; "
            f"fraud={fn + tp:,}; expected=42,688/42,616/72",
        )
        metric_rows.append({
            "Model": name,
            "Cutoff": cutoff,
            **probability_metrics(y_test, probabilities, cutoff),
        })
        confusion_rows.append({
            "Model": name,
            "Cutoff": cutoff,
            "True Negative": int(tn),
            "False Positive": int(fp),
            "False Negative": int(fn),
            "True Positive": int(tp),
            "Total": int(tn + fp + fn + tp),
            "Legitimate Total": int(tn + fp),
            "Fraud Total": int(fn + tp),
        })
        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Legitimate", "Fraudulent"],
            output_dict=True,
            zero_division=0,
        )
        for label in (
            "Legitimate",
            "Fraudulent",
            "macro avg",
            "weighted avg",
        ):
            values = report[label]
            report_rows.append({
                "Model": name,
                "Dataset": "Testing",
                "Class/Average": label,
                "Precision": float(values["precision"]),
                "Recall": float(values["recall"]),
                "F1": float(values["f1-score"]),
                "Support": int(values["support"]),
            })
        report_rows.append({
            "Model": name,
            "Dataset": "Testing",
            "Class/Average": "accuracy",
            "Precision": np.nan,
            "Recall": np.nan,
            "F1": float(report["accuracy"]),
            "Support": len(y_test),
        })

    test_metrics = pd.DataFrame(
        metric_rows,
        columns=["Model", "Cutoff", "Precision", "Recall", "F1", "ROC-AUC", "AP"],
    )
    return test_metrics, confusion_rows, report_rows, predictions_by_model


INFERENCE_REPEATS = 5


def measure_test_inference(
    tree_models: dict[str, TreeModel],
    dnn_model: FraudDetectionDNN,
    features: list[str],
    test_unscaled: pd.DataFrame,
    test_scaled: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    print_section("TEST-PREDICTOR INFERENCE TIMING")
    probabilities: dict[str, np.ndarray] = {}
    median_seconds: dict[str, float] = {}
    for name in MODEL_NAMES:
        predict_probabilities(
            name,
            tree_models,
            dnn_model,
            features,
            test_unscaled,
            test_scaled,
        )
        elapsed: list[float] = []
        latest_scores: np.ndarray | None = None
        for _ in range(INFERENCE_REPEATS):
            started = time.perf_counter()
            scores = predict_probabilities(
                name,
                tree_models,
                dnn_model,
                features,
                test_unscaled,
                test_scaled,
            )
            elapsed.append(time.perf_counter() - started)
            if (
                scores.shape != (len(test_unscaled),)
                or not np.isfinite(scores).all()
            ):
                raise ValueError(f"{name} produced invalid test probabilities.")
            latest_scores = scores
        if latest_scores is None:
            raise RuntimeError(
                f"No inference timing repetitions completed for {name}."
            )
        probabilities[name] = latest_scores
        median_seconds[name] = float(np.median(elapsed))
        display(
            f"{name}: median full-test inference={median_seconds[name]:.6f} s "
            f"over {INFERENCE_REPEATS} repetitions"
        )
    return probabilities, median_seconds


def save_table(
    dataframe: pd.DataFrame,
    csv_filename: str,
    title: str,
) -> None:
    csv_path = OUTPUT_DIR / csv_filename
    png_path = OUTPUT_DIR / Path(csv_filename).with_suffix(".png").name
    dataframe.to_csv(
        csv_path,
        index=False,
        float_format="%.17g",
        na_rep="",
    )

    display_df = dataframe.copy()
    for column in display_df.columns:
        if pd.api.types.is_float_dtype(display_df[column]):
            display_df[column] = display_df[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.4f}"
            )
        elif pd.api.types.is_integer_dtype(display_df[column]):
            display_df[column] = display_df[column].map(str)

    width = max(11.0, 1.65 * len(display_df.columns))
    height = max(2.8, 0.42 * (len(display_df) + 1) + 1.3)
    figure, axis = plt.subplots(figsize=(width, height), facecolor="white")
    axis.set_facecolor("white")
    axis.axis("off")
    axis.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=14)
    table = axis.table(
        cellText=display_df.astype(str).values.tolist(),
        colLabels=display_df.columns.tolist(),
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.35)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        if row == 0:
            cell.set_facecolor("#1F3A5F")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F3F6FA" if row % 2 == 0 else "white")
    figure.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display(f"Saved table CSV and PNG: {csv_path.name}, {png_path.name}")


def save_figure(figure: plt.Figure, filename: str) -> None:
    path = OUTPUT_DIR / filename
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    display(f"Saved figure: {filename}")


def create_figures(
    y_test: pd.Series,
    probabilities_by_model: dict[str, np.ndarray],
    predictions_by_model: dict[str, np.ndarray],
    test_metrics: pd.DataFrame,
    validation_metrics: pd.DataFrame,
    timings: pd.DataFrame,
) -> None:
    colors = sns.color_palette("colorblind", n_colors=len(MODEL_NAMES))

    figure, axes = plt.subplots(2, 2, figsize=(13, 10), facecolor="white")
    for axis, name in zip(axes.flat, MODEL_NAMES):
        matrix = confusion_matrix(
            y_test,
            predictions_by_model[name],
            labels=[0, 1],
        )
        sns.heatmap(
            matrix,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Legitimate", "Fraudulent"],
            yticklabels=["Legitimate", "Fraudulent"],
            linewidths=0.5,
            ax=axis,
        )
        axis.set_title(name, fontweight="bold")
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
    figure.suptitle(
        "University test-set confusion matrices",
        fontsize=16,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(figure, "U27_Confusion_Matrices.png")

    figure, axis = plt.subplots(figsize=(9, 7), facecolor="white")
    for name, color in zip(MODEL_NAMES, colors):
        false_positive_rate, true_positive_rate, _ = roc_curve(
            y_test,
            probabilities_by_model[name],
        )
        auc = roc_auc_score(y_test, probabilities_by_model[name])
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            color=color,
            linewidth=2,
            label=f"{name} (AUC={auc:.4f})",
        )
    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#6B7280",
        label="Chance",
    )
    axis.set(
        title="University test-set ROC curves",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    axis.legend(loc="lower right", frameon=True)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    save_figure(figure, "U28_ROC_Curves.png")

    figure, axis = plt.subplots(figsize=(9, 7), facecolor="white")
    for name, color in zip(MODEL_NAMES, colors):
        precision, recall, _ = precision_recall_curve(
            y_test,
            probabilities_by_model[name],
        )
        ap = average_precision_score(y_test, probabilities_by_model[name])
        axis.plot(
            recall,
            precision,
            color=color,
            linewidth=2,
            label=f"{name} (AP={ap:.4f})",
        )
    axis.axhline(
        float(y_test.mean()),
        linestyle="--",
        color="#6B7280",
        label="Test prevalence",
    )
    axis.set(
        title="University test-set precision-recall curves",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend(loc="upper right", frameon=True)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    save_figure(figure, "U29_Precision_Recall_Curves.png")

    figure, axis = plt.subplots(figsize=(11, 6), facecolor="white")
    comparison = test_metrics.set_index("Model")[
        ["Precision", "Recall", "F1", "ROC-AUC", "AP"]
    ].reindex(MODEL_NAMES)
    comparison.plot(
        kind="bar",
        ax=axis,
        color=sns.color_palette("colorblind", 5),
        width=0.8,
    )
    axis.set(
        title="University test-set model performance",
        xlabel="Model",
        ylabel="Score",
        ylim=(0, 1),
    )
    axis.tick_params(axis="x", rotation=0)
    axis.legend(title="Metric", frameon=True)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    save_figure(figure, "U30_Model_Performance_Comparison.png")

    for column, filename, title in (
        (
            "Training Time (s)",
            "U31_Training_Time_Comparison.png",
            "Model training time",
        ),
        (
            "Test Inference Median (s)",
            "U32_Inference_Time_Comparison.png",
            "Full test-set inference time (median)",
        ),
    ):
        figure, axis = plt.subplots(figsize=(9, 5), facecolor="white")
        ordered = timings.set_index("Model")[column].reindex(MODEL_NAMES)
        axis.barh(MODEL_NAMES, ordered.values, color=colors)
        axis.invert_yaxis()
        axis.set(title=title, xlabel="Seconds", ylabel="Model")
        axis.grid(axis="x", alpha=0.25)
        figure.tight_layout()
        save_figure(figure, filename)

    cutoff_table = validation_metrics.pivot(
        index="Model",
        columns="Threshold Type",
        values="Cutoff",
    ).reindex(MODEL_NAMES)
    f1_table = validation_metrics.pivot(
        index="Model",
        columns="Threshold Type",
        values="F1",
    ).reindex(MODEL_NAMES)
    figure, axes = plt.subplots(2, 1, figsize=(11, 9), facecolor="white")
    cutoff_table.plot(
        kind="bar",
        ax=axes[0],
        color=["#4C78A8", "#F58518"],
    )
    axes[0].set(
        title="Validation cutoff comparison",
        xlabel="Model",
        ylabel="Cutoff",
    )
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Threshold", frameon=True)
    f1_table.plot(
        kind="bar",
        ax=axes[1],
        color=["#4C78A8", "#F58518"],
    )
    axes[1].set(
        title="Validation F1 at each cutoff",
        xlabel="Model",
        ylabel="F1",
        ylim=(0, 1),
    )
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Threshold", frameon=True)
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    save_figure(figure, "U33_Validation_Threshold_Comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run University step 09 model evaluation."
    )
    parser.add_argument(
        "--split-run",
        help="Select a completed step 05 run ID instead of automatic discovery.",
    )
    parser.add_argument(
        "--imbalance-run",
        help="Select a completed step 07 run ID instead of automatic discovery.",
    )
    parser.add_argument(
        "--feature-run",
        help="Select a completed step 08 run ID instead of automatic discovery.",
    )
    args = parser.parse_args()
    modeling_runs = resolve_modeling_runs(
        BASE_DIR,
        split_run_id=args.split_run,
        imbalance_run_id=args.imbalance_run,
        feature_run_id=args.feature_run,
    )
    global STEP08_DIR, STEP07_PARAMETERS_PATH, STEP05_METADATA_PATH
    global STEP08_SCALER_PATH, OUTPUT_DIR, LOG_PATH
    STEP08_DIR = modeling_runs.features.artifact_dir
    STEP07_PARAMETERS_PATH = (
        modeling_runs.imbalance.artifact_dir / "07_model_weight_parameters.json"
    )
    STEP05_METADATA_PATH = (
        modeling_runs.split.artifact_dir / "05_split_metadata.csv.gz"
    )
    STEP08_SCALER_PATH = (
        BASE_DIR
        / "models"
        / f"08_feature_engineering_{modeling_runs.features.run_id}"
        / "08_engineered_standard_scaler.joblib"
    )
    OUTPUT_DIR = (
        BASE_DIR / "outputs" / "09_model_evaluation" / RUN_TIMESTAMP
    )
    LOG_PATH = OUTPUT_DIR / "09_terminal_output.txt"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now().astimezone()
    started = time.perf_counter()
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
    })
    display(f"LD7187 University Step 09 — started {started_at.isoformat()}")
    display(f"Output folder: {OUTPUT_DIR}")
    display("CPU-only execution; random seed 42")

    unscaled, scaled, features, checks = load_step08_data()
    rf_weights, positive_weight, dnn_positive_weight = (
        validate_provenance_and_splits(features, checks)
    )
    train_unscaled = unscaled["Training"]
    train_scaled = scaled["Training"]
    train_x = train_unscaled[features]
    train_y = train_unscaled[TARGET]
    record_check(
        checks,
        "Model-fitting inputs are training-only",
        len(train_x) == len(train_y) == EXPECTED_PARTITIONS["Training"][0],
        "fit_models receives only training predictors/labels; "
        "no validation or test arguments",
    )
    tree_models, dnn_model, hyperparameters, training_times, _ = fit_models(
        train_x,
        train_y,
        train_scaled,
        features,
        rf_weights,
        positive_weight,
        dnn_positive_weight,
    )

    validation_unscaled = unscaled["Validation"]
    validation_scaled = scaled["Validation"]
    y_validation = validation_unscaled[TARGET]
    validation_probabilities = {
        name: predict_probabilities(
            name,
            tree_models,
            dnn_model,
            features,
            validation_unscaled,
            validation_scaled,
        )
        for name in MODEL_NAMES
    }
    for name, scores in validation_probabilities.items():
        if (
            scores.shape != (len(y_validation),)
            or not np.isfinite(scores).all()
        ):
            raise ValueError(f"{name} produced invalid validation probabilities.")

    thresholds, validation_rows = evaluate_validation(
        y_validation,
        validation_probabilities,
    )
    record_check(
        checks,
        "Threshold selection uses validation labels only",
        set(validation_probabilities) == set(MODEL_NAMES)
        and all(np.isfinite(value) and 0 <= value <= 1 for value in thresholds.values()),
        "the threshold selector receives validation labels and scores only",
    )

    test_unscaled = unscaled["Testing"]
    test_scaled = scaled["Testing"]
    test_probabilities, inference_times = measure_test_inference(
        tree_models,
        dnn_model,
        features,
        test_unscaled,
        test_scaled,
    )
    test_metrics, confusion_rows, report_rows, predictions = evaluate_test(
        test_unscaled[TARGET],
        test_probabilities,
        thresholds,
        checks,
    )
    display("\nFINAL UNIVERSITY TEST METRICS")
    display(
        test_metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    validation_metrics = pd.DataFrame(validation_rows)
    confusion_table = pd.DataFrame(confusion_rows)
    hyperparameter_table = pd.DataFrame([
        {
            "Model": name,
            "Hyperparameters": json.dumps(parameters, sort_keys=True),
        }
        for name, parameters in hyperparameters.items()
    ])
    timing_table = pd.DataFrame([
        {
            "Model": name,
            "Training Time (s)": training_times[name],
            "Test Inference Median (s)": inference_times[name],
            "Inference per 1,000 transactions (ms)": (
                inference_times[name] * 1_000_000 / len(test_unscaled)
            ),
            "Inference Repetitions": INFERENCE_REPEATS,
        }
        for name in MODEL_NAMES
    ])
    leakage_table = pd.DataFrame(
        checks,
        columns=["Check", "Status", "Details"],
    )
    classification_table = pd.DataFrame(report_rows)

    table_outputs = [
        (
            test_metrics,
            "09_university_test_metrics.csv",
            "University test metrics (Table 8)",
        ),
        (
            validation_metrics,
            "09_validation_metrics.csv",
            "Validation threshold metrics",
        ),
        (
            confusion_table,
            "09_confusion_matrix_counts.csv",
            "Test confusion-matrix counts",
        ),
        (
            hyperparameter_table,
            "09_model_hyperparameters.csv",
            "Model hyperparameters",
        ),
        (
            timing_table,
            "09_training_inference_times.csv",
            "Training and inference times",
        ),
        (
            leakage_table,
            "09_data_leakage_checks.csv",
            "Data leakage validation checks",
        ),
        (
            classification_table,
            "09_classification_reports.csv",
            "Test classification reports",
        ),
    ]
    for dataframe, filename, title in table_outputs:
        save_table(dataframe, filename, title)

    create_figures(
        test_unscaled[TARGET],
        test_probabilities,
        predictions,
        test_metrics,
        validation_metrics,
        timing_table,
    )

    elapsed_seconds = time.perf_counter() - started
    execution_log_path = OUTPUT_DIR / "09_execution_log.json"
    table_output_files = [
        filename
        for _, csv_filename, _ in table_outputs
        for filename in (
            csv_filename,
            Path(csv_filename).with_suffix(".png").name,
        )
    ]
    figure_output_files = [
        "U27_Confusion_Matrices.png",
        "U28_ROC_Curves.png",
        "U29_Precision_Recall_Curves.png",
        "U30_Model_Performance_Comparison.png",
        "U31_Training_Time_Comparison.png",
        "U32_Inference_Time_Comparison.png",
        "U33_Validation_Threshold_Comparison.png",
    ]
    execution_log = {
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now().astimezone().isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "random_seed": RANDOM_SEED,
        "execution_device": "cpu",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "input_directory": str(STEP08_DIR),
        "class_weight_parameters": str(STEP07_PARAMETERS_PATH),
        "threshold_selection": "validation F1 only; highest cutoff wins ties",
        "test_evaluation": "held-out test at frozen validation cutoffs",
        "inference_timing_repetitions": INFERENCE_REPEATS,
        "outputs": table_output_files
        + figure_output_files
        + [LOG_PATH.name, execution_log_path.name],
    }
    with execution_log_path.open("w", encoding="utf-8") as file:
        json.dump(execution_log, file, indent=2)

    expected_files = [
        LOG_PATH,
        execution_log_path,
        *[
            OUTPUT_DIR / filename
            for filename in table_output_files + figure_output_files
        ],
    ]
    missing_or_empty = [
        str(path)
        for path in expected_files
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing_or_empty:
        raise FileNotFoundError(
            "Expected Step 09 outputs are missing or empty:\n"
            + "\n".join(missing_or_empty)
        )
    write_completion_manifest(
        BASE_DIR,
        OUTPUT_DIR,
        "09_model_evaluation",
        RUN_TIMESTAMP,
        {
            "split_run": modeling_runs.split.run_id,
            "imbalance_run": modeling_runs.imbalance.run_id,
            "feature_run": modeling_runs.features.run_id,
        },
    )
    display(f"Elapsed time: {elapsed_seconds:.2f} seconds")
    display(f"All Step 09 tables, figures, and logs verified in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
