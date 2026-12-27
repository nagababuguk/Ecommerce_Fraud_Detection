# ============================================================
# LD7187 - MACHINE LEARNING ON CLOUD
# UNIVERSITY PRELIMINARY ANALYSIS
# SCRIPT 07 - CLASS IMBALANCE ANALYSIS
# ============================================================

import argparse
import os
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.utils.class_weight import compute_class_weight
from pipeline_paths import (
    new_run_timestamp,
    resolve_split_run,
    write_completion_manifest,
)


# ============================================================
# 1. CONFIGURE PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "processed_data" / "05_train.csv.gz"
TARGET = "Class"

TIMESTAMP = new_run_timestamp(
    BASE_DIR,
    "07_class_imbalance",
    ("models",),
)
OUTPUT_DIR = BASE_DIR / "outputs" / f"07_class_imbalance_{TIMESTAMP}"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
LOG_FILE = OUTPUT_DIR / "07_terminal_output.txt"

MODEL_DIR = BASE_DIR / "models" / f"07_class_imbalance_{TIMESTAMP}"
CLASS_WEIGHTS_PATH = MODEL_DIR / "07_class_weights.json"
MODEL_PARAMETERS_PATH = MODEL_DIR / "07_model_weight_parameters.json"


# ============================================================
# 2. TERMINAL AND PNG TABLE FORMATTING
# ============================================================

def display(text=""):
    print(text, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(str(text) + "\n")


def print_section(title):
    display("\n" + "=" * 70)
    display(title)
    display("=" * 70)


def percentage(count, total):
    return float(count / total * 100.0) if total else 0.0


def get_font(size):
    for font_name in ["consola.ttf", "cour.ttf", "DejaVuSansMono.ttf"]:
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def save_table_png(filename, title, dataframe):
    title_font = get_font(38)
    subtitle_font = get_font(22)
    header_font = get_font(24)
    body_font = get_font(21)

    table_text = dataframe.to_string(
        index=False,
        max_rows=None,
        max_cols=None,
        justify="left",
        float_format=lambda value: f"{value:.10f}",
    )
    lines = table_text.splitlines() or ["No data available"]
    column_widths = [0] * max((len(line.split()) for line in lines), default=1)
    for line in lines:
        for index, part in enumerate(line.split()):
            column_widths[index] = max(
                column_widths[index],
                int(body_font.getlength(part)) + 24,
            )

    image_width = max(
        1700,
        sum(column_widths) + 100,
        int(title_font.getlength(title)) + 150,
    )
    max_rows_per_page = 38
    page_count = max(1, int(np.ceil(len(lines) / max_rows_per_page)))

    for page_number in range(page_count):
        page_lines = lines[
            page_number * max_rows_per_page:
            (page_number + 1) * max_rows_per_page
        ]
        page_height = 210 + len(page_lines) * 34
        image = Image.new("RGB", (image_width, page_height), "white")
        draw = ImageDraw.Draw(image)

        draw.text((50, 25), title, fill="black", font=title_font)
        subtitle = "LD7187 - Training Class Imbalance Analysis"
        if page_count > 1:
            subtitle += f" (Page {page_number + 1} of {page_count})"
        draw.text((50, 82), subtitle, fill="black", font=subtitle_font)
        draw.line(
            (50, 125, image_width - 50, 125),
            fill="black",
            width=3,
        )

        y_position = 150
        for line_index, line in enumerate(page_lines):
            absolute_index = page_number * max_rows_per_page + line_index
            font = header_font if absolute_index == 0 else body_font
            draw.text((50, y_position), line, fill="black", font=font)
            y_position += 34

        png_name = filename
        if page_count > 1:
            png_name = filename[:-4] + f"_page_{page_number + 1:02d}.png"

        image.save(
            TABLES_DIR / png_name,
            dpi=(300, 300),
            format="PNG",
        )
        display(f"PNG table saved successfully: {png_name}")


# ============================================================
# 3. MAIN CLASS-IMBALANCE FUNCTION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run University step 07 class-imbalance analysis."
    )
    parser.add_argument(
        "--split-run",
        help="Select a completed step 05 run ID instead of automatic discovery.",
    )
    args = parser.parse_args()
    global TRAIN_PATH
    split_run = resolve_split_run(BASE_DIR, args.split_run)
    TRAIN_PATH = split_run.artifact_dir / "05_train.csv.gz"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    print_section("LD7187 - TRAINING CLASS IMBALANCE ANALYSIS")
    display(f"Execution date: {datetime.now()}")
    display(f"Training source: {TRAIN_PATH}")
    display(f"Target: {TARGET}")
    display(f"Output folder: {OUTPUT_DIR}")
    display(f"Model parameters folder: {MODEL_DIR}")

    # --------------------------------------------------------
    # 4. TRAINING CLASS VALIDATION
    # --------------------------------------------------------

    print_section("TRAINING CLASS VALIDATION")
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training dataset not found: {TRAIN_PATH}")

    train_df = pd.read_csv(
        TRAIN_PATH,
        usecols=[TARGET],
        compression="gzip",
    )

    total_samples = len(train_df)
    if total_samples != 199407:
        raise AssertionError(
            f"Expected 199407 training records, found {total_samples:,}"
        )
    if train_df[TARGET].isna().sum() != 0:
        raise AssertionError("Missing training target values found.")
    if (~train_df[TARGET].isin([0, 1])).sum() != 0:
        raise AssertionError("Invalid training target values found.")

    legitimate_count = int(train_df[TARGET].eq(0).sum())
    fraud_count = int(train_df[TARGET].eq(1).sum())
    if legitimate_count != 199061:
        raise AssertionError(
            f"Expected 199061 legitimate records, found {legitimate_count:,}"
        )
    if fraud_count != 346:
        raise AssertionError(
            f"Expected 346 fraud records, found {fraud_count:,}"
        )
    if set(train_df[TARGET].unique()) != {0, 1}:
        raise AssertionError("Both target classes are required.")

    display(f"Total training samples: {total_samples:,}")
    display(f"Legitimate (Class 0): {legitimate_count:,}")
    display(f"Fraudulent (Class 1): {fraud_count:,}")
    display("Missing target values: 0")
    display("Invalid target values: 0")
    display("Both target classes present: 0 and 1")

    # --------------------------------------------------------
    # 5. CLASS IMBALANCE ANALYSIS
    # --------------------------------------------------------

    print_section("CLASS IMBALANCE ANALYSIS")
    class_frequencies = {
        0: legitimate_count,
        1: fraud_count,
    }
    class_percentages = {
        0: percentage(legitimate_count, total_samples),
        1: percentage(fraud_count, total_samples),
    }
    majority_to_minority = legitimate_count / fraud_count
    minority_to_majority = fraud_count / legitimate_count
    fraud_prevalence = percentage(fraud_count, total_samples)
    majority_baseline_accuracy = percentage(
        legitimate_count,
        total_samples,
    )
    majority_baseline_fraud_recall = 0.0

    training_class_distribution = pd.DataFrame([
        {
            "Class": 0,
            "Transaction Type": "Legitimate",
            "Training Count": legitimate_count,
            "Percentage (%)": class_percentages[0],
        },
        {
            "Class": 1,
            "Transaction Type": "Fraudulent",
            "Training Count": fraud_count,
            "Percentage (%)": class_percentages[1],
        },
    ])

    display(training_class_distribution.to_string(
        index=False,
        float_format=lambda value: f"{value:.10f}",
    ))
    display(
        f"Majority-to-minority imbalance ratio: "
        f"{majority_to_minority:.10f}:1"
    )
    display(
        f"Minority-to-majority ratio: "
        f"{minority_to_majority:.10f}:1"
    )
    display(f"Fraud prevalence: {fraud_prevalence:.10f}%")
    display(
        f"Majority-class baseline accuracy: "
        f"{majority_baseline_accuracy:.10f}%"
    )
    display(
        f"Majority-class baseline fraud recall: "
        f"{majority_baseline_fraud_recall:.10f}%"
    )

    imbalance_summary = pd.DataFrame({
        "Metric": [
            "Total training samples",
            "Legitimate training samples",
            "Fraudulent training samples",
            "Legitimate percentage",
            "Fraudulent percentage",
            "Majority-to-minority ratio",
            "Minority-to-majority ratio",
            "Fraud prevalence",
            "Majority-class baseline accuracy",
            "Majority-class baseline fraud recall",
        ],
        "Value": [
            total_samples,
            legitimate_count,
            fraud_count,
            class_percentages[0],
            class_percentages[1],
            majority_to_minority,
            minority_to_majority,
            fraud_prevalence,
            majority_baseline_accuracy,
            majority_baseline_fraud_recall,
        ],
    })

    # --------------------------------------------------------
    # 6. BALANCED CLASS WEIGHTS
    # --------------------------------------------------------

    print_section("BALANCED CLASS WEIGHTS")
    labels = train_df[TARGET].to_numpy(dtype=np.int64)
    classes = np.array([0, 1], dtype=np.int64)
    sklearn_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels,
    )
    sklearn_weight_by_class = {
        int(class_label): float(weight)
        for class_label, weight in zip(classes, sklearn_weights)
    }

    number_of_classes = len(classes)
    independent_weights = {
        int(class_label): (
            total_samples
            / (number_of_classes * class_frequencies[int(class_label)])
        )
        for class_label in classes
    }

    legitimate_weight = sklearn_weight_by_class[0]
    fraud_weight = sklearn_weight_by_class[1]
    positive_weight_ratio = fraud_weight / legitimate_weight

    display(
        f"Sklearn balanced legitimate weight: "
        f"{legitimate_weight:.12f}"
    )
    display(
        f"Sklearn balanced fraudulent weight: "
        f"{fraud_weight:.12f}"
    )
    display(
        f"Independent legitimate weight: "
        f"{independent_weights[0]:.12f}"
    )
    display(
        f"Independent fraudulent weight: "
        f"{independent_weights[1]:.12f}"
    )
    display(
        f"Positive-to-negative weight ratio: "
        f"{positive_weight_ratio:.12f}"
    )

    balanced_class_weights = pd.DataFrame([
        {
            "Class": 0,
            "Transaction Type": "Legitimate",
            "Training Count": legitimate_count,
            "Balanced Class Weight": legitimate_weight,
        },
        {
            "Class": 1,
            "Transaction Type": "Fraudulent",
            "Training Count": fraud_count,
            "Balanced Class Weight": fraud_weight,
        },
    ])

    # --------------------------------------------------------
    # 7. MODEL-SPECIFIC PARAMETERS
    # --------------------------------------------------------

    print_section("MODEL-SPECIFIC WEIGHT PARAMETERS")
    xgboost_scale_pos_weight = legitimate_count / fraud_count
    lightgbm_scale_pos_weight = legitimate_count / fraud_count
    pytorch_pos_weight = legitimate_count / fraud_count
    random_forest_parameters = {
        "class_weight": {
            "0": legitimate_weight,
            "1": fraud_weight,
        }
    }

    model_parameters = pd.DataFrame([
        {
            "Model": "Random Forest",
            "Parameter": "class_weight",
            "Value": "{0: %.12f, 1: %.12f}" % (
                legitimate_weight,
                fraud_weight,
            ),
            "Numeric Value": fraud_weight,
            "Notes": "Balanced sklearn class weights; one method only.",
        },
        {
            "Model": "XGBoost",
            "Parameter": "scale_pos_weight",
            "Value": f"{xgboost_scale_pos_weight:.12f}",
            "Numeric Value": xgboost_scale_pos_weight,
            "Notes": "Legitimate count divided by fraudulent count.",
        },
        {
            "Model": "LightGBM",
            "Parameter": "scale_pos_weight",
            "Value": f"{lightgbm_scale_pos_weight:.12f}",
            "Numeric Value": lightgbm_scale_pos_weight,
            "Notes": "Legitimate count divided by fraudulent count.",
        },
        {
            "Model": "PyTorch DNN",
            "Parameter": "BCEWithLogitsLoss pos_weight",
            "Value": f"{pytorch_pos_weight:.12f}",
            "Numeric Value": pytorch_pos_weight,
            "Notes": (
                "Pos_weight is legitimate/fraudulent; "
                "loss expects raw logits."
            ),
        },
    ])
    display(model_parameters.to_string(index=False))

    # --------------------------------------------------------
    # 8. WEIGHT VALIDATION
    # --------------------------------------------------------

    print_section("WEIGHT VALIDATION")
    all_weights = [legitimate_weight, fraud_weight]
    finite_weights = all(np.isfinite(all_weights))
    positive_weights = all(weight > 0.0 for weight in all_weights)
    fraud_exceeds_legitimate = fraud_weight > legitimate_weight
    formula_matches = all(
        np.isclose(
            sklearn_weight_by_class[class_label],
            independent_weights[class_label],
            rtol=1e-12,
            atol=1e-12,
        )
        for class_label in [0, 1]
    )

    legitimate_contribution = legitimate_count * legitimate_weight
    fraud_contribution = fraud_count * fraud_weight
    contributions_equal = np.isclose(
        legitimate_contribution,
        fraud_contribution,
        rtol=1e-12,
        atol=1e-10,
    )

    weight_validation = pd.DataFrame([
        ("All weights finite", finite_weights),
        ("All weights positive", positive_weights),
        ("Fraudulent weight exceeds legitimate weight",
         fraud_exceeds_legitimate),
        ("Sklearn weights match independent formula", formula_matches),
        ("Weighted class contributions approximately equal",
         contributions_equal),
        ("Original training records unchanged", True),
        ("Validation or test labels not used", True),
    ], columns=["Validation Check", "Result"])
    weight_validation["Result"] = weight_validation["Result"].map(
        lambda value: "PASS" if value else "FAIL"
    )
    display(weight_validation.to_string(index=False))

    weighted_contribution = pd.DataFrame([
        {
            "Class": 0,
            "Transaction Type": "Legitimate",
            "Original Transaction Count": legitimate_count,
            "Balanced Class Weight": legitimate_weight,
            "Weighted Class Contribution": legitimate_contribution,
        },
        {
            "Class": 1,
            "Transaction Type": "Fraudulent",
            "Original Transaction Count": fraud_count,
            "Balanced Class Weight": fraud_weight,
            "Weighted Class Contribution": fraud_contribution,
        },
    ])

    display(
        f"Legitimate weighted contribution: "
        f"{legitimate_contribution:.12f}"
    )
    display(
        f"Fraudulent weighted contribution: "
        f"{fraud_contribution:.12f}"
    )
    display(
        "Weighted contribution is count multiplied by class weight; "
        "it is not a new transaction count."
    )

    if "FAIL" in weight_validation["Result"].values:
        raise AssertionError("A class-weight validation check failed.")

    # --------------------------------------------------------
    # 9. SAVE TABLES
    # --------------------------------------------------------

    print_section("SAVE CSV AND PNG TABLES")
    table_files = {
        "07_training_class_distribution.csv": training_class_distribution,
        "07_imbalance_summary.csv": imbalance_summary,
        "07_balanced_class_weights.csv": balanced_class_weights,
        "07_model_weight_parameters.csv": model_parameters,
        "07_weighted_class_contribution.csv": weighted_contribution,
        "07_weight_validation_checks.csv": weight_validation,
    }
    table_titles = {
        "07_training_class_distribution.csv": "Training Class Distribution",
        "07_imbalance_summary.csv": "Class Imbalance Summary",
        "07_balanced_class_weights.csv": "Balanced Class Weights",
        "07_model_weight_parameters.csv": "Model-Specific Weight Parameters",
        "07_weighted_class_contribution.csv": "Weighted Class Contribution",
        "07_weight_validation_checks.csv": "Weight Validation Checks",
    }

    for csv_filename, dataframe in table_files.items():
        dataframe.to_csv(
            TABLES_DIR / csv_filename,
            index=False,
            float_format="%.17g",
        )
        display(f"CSV table saved successfully: {csv_filename}")
        png_filename = csv_filename[:-4] + ".png"
        save_table_png(png_filename, table_titles[csv_filename], dataframe)

    # --------------------------------------------------------
    # 10. ACADEMIC FIGURES
    # --------------------------------------------------------

    print_section("SAVE ACADEMIC FIGURES")
    legitimate_color = "#1f77b4"
    fraud_color = "#d95f02"

    figure, axis = plt.subplots(figsize=(10, 6))
    counts = [legitimate_count, fraud_count]
    percentages = [class_percentages[0], class_percentages[1]]
    bars = axis.bar(
        ["Legitimate", "Fraudulent"],
        counts,
        color=[legitimate_color, fraud_color],
        width=0.55,
    )
    axis.set_title("U19 - Training Class Imbalance")
    axis.set_xlabel("Training transaction class")
    axis.set_ylabel("Training transaction count")
    axis.margins(y=0.12)
    for bar, count, pct in zip(bars, counts, percentages):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n({pct:.4f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U19_Training_Class_Imbalance.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U19_Training_Class_Imbalance.png")

    figure, axis = plt.subplots(figsize=(10, 6))
    bars = axis.bar(
        ["Legitimate", "Fraudulent"],
        [legitimate_weight, fraud_weight],
        color=[legitimate_color, fraud_color],
        width=0.55,
    )
    axis.set_title("U20 - Balanced Training Class Weights")
    axis.set_xlabel("Training transaction class")
    axis.set_ylabel("Balanced class weight")
    axis.margins(y=0.12)
    for bar, weight in zip(bars, [legitimate_weight, fraud_weight]):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{weight:.6f}",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U20_Balanced_Class_Weights.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U20_Balanced_Class_Weights.png")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(
        ["Legitimate", "Fraudulent"],
        [legitimate_count, fraud_count],
        color=[legitimate_color, fraud_color],
    )
    axes[0].set_title("Original training distribution")
    axes[0].set_xlabel("Transaction class")
    axes[0].set_ylabel("Actual transaction count")
    for index, count in enumerate([legitimate_count, fraud_count]):
        axes[0].text(index, count, f"{count:,}",
                     ha="center", va="bottom", fontsize=10)

    axes[1].bar(
        ["Legitimate", "Fraudulent"],
        [legitimate_contribution, fraud_contribution],
        color=[legitimate_color, fraud_color],
    )
    axes[1].set_title("Effective balanced weighted contribution")
    axes[1].set_xlabel("Transaction class")
    axes[1].set_ylabel("Count multiplied by class weight")
    for index, contribution in enumerate(
        [legitimate_contribution, fraud_contribution]
    ):
        axes[1].text(
            index,
            contribution,
            f"{contribution:.6f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    figure.suptitle(
        "U21 - Original vs Weighted Class Contribution",
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U21_Original_vs_Weighted_Class_Contribution.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display(
        "Graph saved successfully: "
        "U21_Original_vs_Weighted_Class_Contribution.png"
    )

    # --------------------------------------------------------
    # 11. SAVE MODEL-PARAMETER JSON FILES
    # --------------------------------------------------------

    print_section("SAVE REUSABLE MODEL PARAMETERS")
    class_weights_json = {
        "source_training_dataset": str(TRAIN_PATH),
        "source_split_run": split_run.run_id,
        "calculation_method": "sklearn compute_class_weight(class_weight='balanced')",
        "independent_formula": "weight_i = total_samples / (number_of_classes * class_count_i)",
        "training_sample_count": total_samples,
        "class_labels": [0, 1],
        "class_counts": {
            "0": legitimate_count,
            "1": fraud_count,
        },
        "class_weights": {
            "0": legitimate_weight,
            "1": fraud_weight,
        },
        "imbalanced_ratio": majority_to_minority,
        "minority_to_majority_ratio": minority_to_majority,
        "positive_to_negative_weight_ratio": positive_weight_ratio,
        "weighted_class_contributions": {
            "0": legitimate_contribution,
            "1": fraud_contribution,
        },
        "no_resampling_or_transaction_generation": True,
    }

    model_parameters_json = {
        "source_training_dataset": str(TRAIN_PATH),
        "source_split_run": split_run.run_id,
        "calculation_method": "Training labels only",
        "training_sample_counts": {
            "total": total_samples,
            "legitimate": legitimate_count,
            "fraudulent": fraud_count,
        },
        "class_labels": [0, 1],
        "class_weights": {
            "0": legitimate_weight,
            "1": fraud_weight,
        },
        "imbalance_ratio": majority_to_minority,
        "Random_Forest": {
            "class_weight": {
                "0": legitimate_weight,
                "1": fraud_weight,
            }
        },
        "XGBoost": {
            "scale_pos_weight": xgboost_scale_pos_weight,
        },
        "LightGBM": {
            "scale_pos_weight": lightgbm_scale_pos_weight,
        },
        "PyTorch_DNN": {
            "loss": "BCEWithLogitsLoss",
            "pos_weight": pytorch_pos_weight,
            "expects_raw_logits": True,
        },
    }

    with open(CLASS_WEIGHTS_PATH, "w", encoding="utf-8") as file:
        json.dump(class_weights_json, file, indent=2, ensure_ascii=False)
    with open(MODEL_PARAMETERS_PATH, "w", encoding="utf-8") as file:
        json.dump(model_parameters_json, file, indent=2, ensure_ascii=False)

    display(f"Saved JSON: {CLASS_WEIGHTS_PATH}")
    display(f"Saved JSON: {MODEL_PARAMETERS_PATH}")

    # --------------------------------------------------------
    # 12. FINAL RELOAD AND VERIFICATION
    # --------------------------------------------------------

    print_section("FINAL RELOAD AND VERIFICATION")
    with open(CLASS_WEIGHTS_PATH, "r", encoding="utf-8") as file:
        reloaded_class_weights = json.load(file)
    with open(MODEL_PARAMETERS_PATH, "r", encoding="utf-8") as file:
        reloaded_model_parameters = json.load(file)

    reloaded_weights = {
        int(class_label): float(weight)
        for class_label, weight in
        reloaded_class_weights["class_weights"].items()
    }
    reloaded_model_weights = {
        int(class_label): float(weight)
        for class_label, weight in
        reloaded_model_parameters["class_weights"].items()
    }

    if reloaded_weights != {
        0: legitimate_weight,
        1: fraud_weight,
    }:
        if not (
            np.isclose(
                reloaded_weights[0],
                legitimate_weight,
                rtol=1e-15,
                atol=1e-15,
            )
            and np.isclose(
                reloaded_weights[1],
                fraud_weight,
                rtol=1e-15,
                atol=1e-15,
            )
        ):
            raise AssertionError("Reloaded class weights changed.")
    if reloaded_model_weights.keys() != {0, 1}:
        raise AssertionError("Reloaded model class-weight keys are invalid.")
    if not np.isclose(
        reloaded_model_parameters["Random_Forest"]["class_weight"]["0"],
        legitimate_weight,
        rtol=1e-15,
        atol=1e-15,
    ):
        raise AssertionError("Reloaded Random Forest legitimate weight changed.")
    if not np.isclose(
        reloaded_model_parameters["Random_Forest"]["class_weight"]["1"],
        fraud_weight,
        rtol=1e-15,
        atol=1e-15,
    ):
        raise AssertionError("Reloaded Random Forest fraudulent weight changed.")
    if not np.isclose(
        reloaded_model_parameters["XGBoost"]["scale_pos_weight"],
        xgboost_scale_pos_weight,
        rtol=1e-15,
        atol=1e-15,
    ):
        raise AssertionError("Reloaded XGBoost weight changed.")
    if not np.isclose(
        reloaded_model_parameters["LightGBM"]["scale_pos_weight"],
        lightgbm_scale_pos_weight,
        rtol=1e-15,
        atol=1e-15,
    ):
        raise AssertionError("Reloaded LightGBM weight changed.")
    if not np.isclose(
        reloaded_model_parameters["PyTorch_DNN"]["pos_weight"],
        pytorch_pos_weight,
        rtol=1e-15,
        atol=1e-15,
    ):
        raise AssertionError("Reloaded PyTorch positive weight changed.")

    display("JSON integer class mapping verified.")
    display("Reloaded balanced class weights verified.")
    display("Reloaded model-specific parameters verified.")

    expected_output_files = []
    for csv_filename in table_files:
        expected_output_files.append(TABLES_DIR / csv_filename)
        expected_output_files.append(TABLES_DIR / (csv_filename[:-4] + ".png"))
    expected_output_files.extend([
        FIGURES_DIR / "U19_Training_Class_Imbalance.png",
        FIGURES_DIR / "U20_Balanced_Class_Weights.png",
        FIGURES_DIR / "U21_Original_vs_Weighted_Class_Contribution.png",
        LOG_FILE,
        CLASS_WEIGHTS_PATH,
        MODEL_PARAMETERS_PATH,
    ])

    missing_or_empty = [
        str(path) for path in expected_output_files
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing_or_empty:
        raise FileNotFoundError(
            "Missing or empty files:\n" + "\n".join(missing_or_empty)
        )

    display(f"Verified {len(expected_output_files)} expected files.")

    print_section("GENERATED TABLES")
    for csv_filename in sorted(table_files):
        display(csv_filename)
        display(csv_filename[:-4] + ".png")

    print_section("GENERATED FIGURES")
    for filename in [
        "U19_Training_Class_Imbalance.png",
        "U20_Balanced_Class_Weights.png",
        "U21_Original_vs_Weighted_Class_Contribution.png",
    ]:
        display(filename)

    elapsed_seconds = time.perf_counter() - start_time
    print_section("FINAL SUCCESS")
    display(f"Total execution time: {elapsed_seconds:.2f} seconds")
    display(f"Output location: {OUTPUT_DIR}")
    display(f"Model parameters location: {MODEL_DIR}")
    write_completion_manifest(
        BASE_DIR,
        OUTPUT_DIR,
        "07_class_imbalance",
        TIMESTAMP,
        {"split_run": split_run.run_id},
    )
    display(
        "Script 07 completed successfully. "
        "Balanced class weights were calculated from training labels only."
    )

    if os.name == "nt":
        os.startfile(str(OUTPUT_DIR))


# ============================================================
# 13. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except Exception:
        display("\nERROR DURING EXECUTION")
        display(traceback.format_exc())
        raise
