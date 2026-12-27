# ============================================================
# LD7187 - MACHINE LEARNING ON CLOUD
# UNIVERSITY PRELIMINARY ANALYSIS
# SCRIPT 08 - FEATURE ENGINEERING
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
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont
from sklearn.preprocessing import StandardScaler
import joblib
from pipeline_paths import (
    new_run_timestamp,
    resolve_split_run,
    write_completion_manifest,
)


# ============================================================
# 1. CONFIGURE PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "processed_data"
TRAIN_PATH = INPUT_DIR / "05_train.csv.gz"
VALIDATION_PATH = INPUT_DIR / "05_validation.csv.gz"
TEST_PATH = INPUT_DIR / "05_test.csv.gz"
METADATA_PATH = INPUT_DIR / "05_split_metadata.csv.gz"

TARGET = "Class"
EXPECTED_ORIGINAL_FEATURES = (
    ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
)
EXPECTED_COLUMNS = EXPECTED_ORIGINAL_FEATURES + [TARGET]

TIMESTAMP = new_run_timestamp(
    BASE_DIR,
    "08_feature_engineering",
    ("processed_data", "models"),
)
OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / f"08_feature_engineering_{TIMESTAMP}"
)
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
LOG_FILE = OUTPUT_DIR / "08_terminal_output.txt"

PROCESSED_OUTPUT_DIR = (
    BASE_DIR
    / "processed_data"
    / f"08_feature_engineering_{TIMESTAMP}"
)

MODEL_OUTPUT_DIR = (
    BASE_DIR
    / "models"
    / f"08_feature_engineering_{TIMESTAMP}"
)
SCALER_PATH = MODEL_OUTPUT_DIR / "08_engineered_standard_scaler.joblib"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
})

LEGITIMATE_COLOR = "#1f77b4"
FRAUD_COLOR = "#d95f02"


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
        1800,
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
        subtitle = "LD7187 - University Feature Engineering"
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


def percentage(count, total):
    return float(count / total * 100.0) if total else 0.0


# ============================================================
# 3. MAIN FEATURE-ENGINEERING FUNCTION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run University step 08 feature engineering."
    )
    parser.add_argument(
        "--split-run",
        help="Select a completed step 05 run ID instead of automatic discovery.",
    )
    args = parser.parse_args()
    global INPUT_DIR, TRAIN_PATH, VALIDATION_PATH, TEST_PATH, METADATA_PATH
    split_run = resolve_split_run(BASE_DIR, args.split_run)
    INPUT_DIR = split_run.artifact_dir
    TRAIN_PATH = INPUT_DIR / "05_train.csv.gz"
    VALIDATION_PATH = INPUT_DIR / "05_validation.csv.gz"
    TEST_PATH = INPUT_DIR / "05_test.csv.gz"
    METADATA_PATH = INPUT_DIR / "05_split_metadata.csv.gz"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    print_section("LD7187 - FEATURE ENGINEERING")
    display(f"Execution date: {datetime.now()}")
    display(f"Training input: {TRAIN_PATH}")
    display(f"Validation input: {VALIDATION_PATH}")
    display(f"Testing input: {TEST_PATH}")
    display(f"Metadata input: {METADATA_PATH}")
    display(f"Output folder: {OUTPUT_DIR}")
    display(f"Processed-data folder: {PROCESSED_OUTPUT_DIR}")
    display(f"Scaler folder: {MODEL_OUTPUT_DIR}")

    # --------------------------------------------------------
    # 4. INPUT VALIDATION
    # --------------------------------------------------------

    print_section("INPUT VALIDATION")
    input_paths = [
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
        METADATA_PATH,
    ]
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    train_df = pd.read_csv(TRAIN_PATH, compression="gzip")
    validation_df = pd.read_csv(VALIDATION_PATH, compression="gzip")
    test_df = pd.read_csv(TEST_PATH, compression="gzip")
    metadata = pd.read_csv(METADATA_PATH, compression="gzip")

    expected_counts = {
        "Training": (199407, 346),
        "Validation": (42712, 74),
        "Testing": (42688, 72),
    }
    partitions = {
        "Training": train_df,
        "Validation": validation_df,
        "Testing": test_df,
    }

    for partition_name, partition_df in partitions.items():
        expected_rows, expected_fraud = expected_counts[partition_name]
        if len(partition_df) != expected_rows:
            raise AssertionError(
                f"{partition_name} expected {expected_rows:,} rows, "
                f"found {len(partition_df):,}"
            )
        if list(partition_df.columns) != EXPECTED_COLUMNS:
            raise AssertionError(
                f"{partition_name} feature names or order are invalid."
            )
        fraud_count = int(partition_df[TARGET].eq(1).sum())
        legitimate_count = int(partition_df[TARGET].eq(0).sum())
        if fraud_count != expected_fraud:
            raise AssertionError(
                f"{partition_name} expected {expected_fraud} fraud cases, "
                f"found {fraud_count}"
            )
        if legitimate_count + fraud_count != len(partition_df):
            raise AssertionError(
                f"{partition_name} contains missing or invalid target values."
            )
        if partition_df.isna().sum().sum() != 0:
            raise AssertionError(
                f"{partition_name} contains missing values."
            )
        for column in EXPECTED_COLUMNS:
            if not pd.api.types.is_numeric_dtype(partition_df[column]):
                raise AssertionError(
                    f"{partition_name} column {column} is not numeric."
                )
            values = pd.to_numeric(
                partition_df[column],
                errors="coerce",
            ).to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(values).any():
                raise AssertionError(
                    f"{partition_name} contains infinite values in {column}"
                )
        if (partition_df["Amount"] < 0).any():
            raise AssertionError(
                f"{partition_name} contains negative transaction amounts."
            )
        display(
            f"{partition_name}: {len(partition_df):,} rows; "
            f"{legitimate_count:,} legitimate; "
            f"{fraud_count:,} fraudulent"
        )

    if list(metadata.columns) != [
        "Original_Row_ID",
        "Duplicate_Group_ID",
        "Assigned_Split",
    ]:
        raise AssertionError("Unexpected Script 05 metadata structure.")
    if len(metadata) != 284807:
        raise AssertionError("Metadata does not contain 284807 records.")
    if metadata["Original_Row_ID"].duplicated().any():
        raise AssertionError("Duplicate original row identifiers found.")
    if not np.array_equal(
        metadata["Original_Row_ID"].to_numpy(),
        np.arange(1, 284808),
    ):
        raise AssertionError("Original row identifiers are not aligned.")

    for partition_name in ["Training", "Validation", "Testing"]:
        metadata_rows = int(
            metadata["Assigned_Split"].eq(partition_name).sum()
        )
        if metadata_rows != len(partitions[partition_name]):
            raise AssertionError(
                f"Metadata {partition_name} row count mismatch."
            )

    train_group_ids = set(metadata.loc[
        metadata["Assigned_Split"].eq("Training"),
        "Duplicate_Group_ID",
    ])
    validation_group_ids = set(metadata.loc[
        metadata["Assigned_Split"].eq("Validation"),
        "Duplicate_Group_ID",
    ])
    test_group_ids = set(metadata.loc[
        metadata["Assigned_Split"].eq("Testing"),
        "Duplicate_Group_ID",
    ])
    group_overlap = (
        len(train_group_ids & validation_group_ids)
        + len(train_group_ids & test_group_ids)
        + len(validation_group_ids & test_group_ids)
    )
    if group_overlap != 0:
        raise AssertionError(
            f"Group overlap found across partitions: {group_overlap}"
        )

    display("Feature names and order verified.")
    display("Missing values: 0")
    display("Infinite values: 0")
    display("Negative transaction amounts: 0")
    display("Duplicate group overlap: 0")
    display("Metadata excluded from predictive features.")

    # --------------------------------------------------------
    # 5. DETERMINE TIME UNIT DOCUMENTATION STATUS
    # --------------------------------------------------------

    print_section("TIME-FEATURE DOCUMENTATION CHECK")
    time_units_confirmed = False
    time_decision = (
        "Time is not confirmed to represent elapsed seconds in the "
        "available project documentation. Elapsed_Time_Hours, "
        "Time_Sin and Time_Cos are therefore not created."
    )
    display(time_decision)
    display(
        "U26_Cyclical_Time_Representation.png is not generated "
        "because the time-unit assumption is not confirmed."
    )

    # --------------------------------------------------------
    # 6. CREATE ENGINEERED FEATURES
    # --------------------------------------------------------

    print_section("CREATE ENGINEERED FEATURES")

    engineered_feature_names = ["Log_Amount", "Zero_Amount"]

    def add_features(partition_df):
        engineered = partition_df.copy()
        engineered["Log_Amount"] = np.log1p(engineered["Amount"])
        engineered["Zero_Amount"] = (
            engineered["Amount"].eq(0).astype("int8")
        )
        return engineered[
            EXPECTED_ORIGINAL_FEATURES
            + engineered_feature_names
            + [TARGET]
        ]

    train_engineered = add_features(train_df)
    validation_engineered = add_features(validation_df)
    test_engineered = add_features(test_df)

    modelling_features = (
        EXPECTED_ORIGINAL_FEATURES
        + engineered_feature_names
    )

    display("Created Log_Amount = np.log1p(Amount).")
    display("Created Zero_Amount = (Amount == 0).astype(int).")
    display("No target-based features were created.")
    display(f"Original features: {len(EXPECTED_ORIGINAL_FEATURES)}")
    display(f"Engineered features: {len(engineered_feature_names)}")
    display(f"Default modelling features: {len(modelling_features)}")

    # --------------------------------------------------------
    # 7. FEATURE DOCUMENTATION AND COUNTS
    # --------------------------------------------------------

    print_section("FEATURE DICTIONARY")
    feature_dictionary = pd.DataFrame([
        {
            "Feature Name": "Log_Amount",
            "Original Source Variable": "Amount",
            "Mathematical Formula": "np.log1p(Amount)",
            "Data Type": "float",
            "Purpose": "Reduce right skew in transaction amount.",
            "Interpretation": "Logarithmic scale of a non-negative amount.",
            "Limitations": "Not a currency conversion or outlier removal.",
            "Inclusion in Default Modelling Features": "Yes",
        },
        {
            "Feature Name": "Zero_Amount",
            "Original Source Variable": "Amount",
            "Mathematical Formula": "(Amount == 0).astype(int)",
            "Data Type": "integer indicator",
            "Purpose": "Identify transactions with a zero amount.",
            "Interpretation": "1 indicates zero amount; 0 indicates non-zero.",
            "Limitations": "Binary indicator may be sparse.",
            "Inclusion in Default Modelling Features": "Yes",
        },
        {
            "Feature Name": "Elapsed_Time_Hours",
            "Original Source Variable": "Time",
            "Mathematical Formula": "Time / 3600",
            "Data Type": "float",
            "Purpose": "Not created; time units are unconfirmed.",
            "Interpretation": "Would be linear rescaling only.",
            "Limitations": "No independent information beyond Time.",
            "Inclusion in Default Modelling Features": "No",
        },
        {
            "Feature Name": "Time_Sin",
            "Original Source Variable": "Time",
            "Mathematical Formula":
                "np.sin(2 * np.pi * Time / 86400)",
            "Data Type": "float",
            "Purpose": "Not created; elapsed-second units are unconfirmed.",
            "Interpretation": "Experimental 24-hour cyclical encoding.",
            "Limitations": "Would not represent actual local clock time.",
            "Inclusion in Default Modelling Features": "No",
        },
        {
            "Feature Name": "Time_Cos",
            "Original Source Variable": "Time",
            "Mathematical Formula":
                "np.cos(2 * np.pi * Time / 86400)",
            "Data Type": "float",
            "Purpose": "Not created; elapsed-second units are unconfirmed.",
            "Interpretation": "Experimental 24-hour cyclical encoding.",
            "Limitations": "Would not represent actual local clock time.",
            "Inclusion in Default Modelling Features": "No",
        },
    ])
    display(feature_dictionary.to_string(index=False))

    feature_count_comparison = pd.DataFrame([
        {
            "Dataset Partition": "Training",
            "Original Feature Count": len(EXPECTED_ORIGINAL_FEATURES),
            "Engineered Feature Count": len(engineered_feature_names),
            "Modelling Feature Count": len(modelling_features),
            "Target Column Included": "Yes",
            "Total Column Count": len(modelling_features) + 1,
        },
        {
            "Dataset Partition": "Validation",
            "Original Feature Count": len(EXPECTED_ORIGINAL_FEATURES),
            "Engineered Feature Count": len(engineered_feature_names),
            "Modelling Feature Count": len(modelling_features),
            "Target Column Included": "Yes",
            "Total Column Count": len(modelling_features) + 1,
        },
        {
            "Dataset Partition": "Testing",
            "Original Feature Count": len(EXPECTED_ORIGINAL_FEATURES),
            "Engineered Feature Count": len(engineered_feature_names),
            "Modelling Feature Count": len(modelling_features),
            "Target Column Included": "Yes",
            "Total Column Count": len(modelling_features) + 1,
        },
    ])

    # --------------------------------------------------------
    # 8. TRAINING-ONLY ENGINEERED SCALER
    # --------------------------------------------------------

    print_section("NEW ENGINEERED FEATURE SCALER")
    engineered_scaler = StandardScaler()
    train_engineered_scaled_predictors = engineered_scaler.fit_transform(
        train_engineered[modelling_features]
    )
    validation_engineered_scaled_predictors = engineered_scaler.transform(
        validation_engineered[modelling_features]
    )
    test_engineered_scaled_predictors = engineered_scaler.transform(
        test_engineered[modelling_features]
    )

    display(
        f"New scaler fitted exclusively on "
        f"{len(train_engineered):,} training rows."
    )
    display(
        f"Scaler feature dimensions: {len(modelling_features)} "
        "(30 original plus 2 engineered)."
    )
    display("Elapsed_Time_Hours and cyclic time features excluded.")
    display("Validation and test features transformed with the training scaler.")

    train_engineered_scaled = pd.DataFrame(
        train_engineered_scaled_predictors,
        columns=modelling_features,
        index=train_engineered.index,
    )
    train_engineered_scaled[TARGET] = train_engineered[TARGET].to_numpy()

    validation_engineered_scaled = pd.DataFrame(
        validation_engineered_scaled_predictors,
        columns=modelling_features,
        index=validation_engineered.index,
    )
    validation_engineered_scaled[TARGET] = (
        validation_engineered[TARGET].to_numpy()
    )

    test_engineered_scaled = pd.DataFrame(
        test_engineered_scaled_predictors,
        columns=modelling_features,
        index=test_engineered.index,
    )
    test_engineered_scaled[TARGET] = test_engineered[TARGET].to_numpy()

    # --------------------------------------------------------
    # 9. DESCRIPTIVE STATISTICS
    # --------------------------------------------------------

    print_section("ENGINEERED FEATURE DESCRIPTIVE STATISTICS")

    def descriptive_statistics(partition_df, feature_names):
        rows = []
        for feature in feature_names:
            values = partition_df[feature].to_numpy(dtype=float)
            rows.append({
                "Feature": feature,
                "Mean": float(np.mean(values)),
                "Median": float(np.median(values)),
                "Standard Deviation": float(np.std(values, ddof=1)),
                "Population Standard Deviation": float(
                    np.std(values, ddof=0)
                ),
                "Minimum": float(np.min(values)),
                "Maximum": float(np.max(values)),
                "Skewness": float(pd.Series(values).skew()),
                "First Quartile": float(np.quantile(values, 0.25)),
                "Third Quartile": float(np.quantile(values, 0.75)),
            })
        return pd.DataFrame(rows)

    engineered_statistics = descriptive_statistics(
        train_engineered,
        engineered_feature_names,
    )
    display(engineered_statistics.to_string(
        index=False,
        float_format=lambda value: f"{value:.10f}",
    ))

    amount_comparison = pd.DataFrame([
        {
            "Feature": "Amount",
            "Mean": float(train_df["Amount"].mean()),
            "Median": float(train_df["Amount"].median()),
            "Standard Deviation": float(train_df["Amount"].std(ddof=1)),
            "Minimum": float(train_df["Amount"].min()),
            "Maximum": float(train_df["Amount"].max()),
            "Skewness": float(train_df["Amount"].skew()),
            "First Quartile": float(train_df["Amount"].quantile(0.25)),
            "Third Quartile": float(train_df["Amount"].quantile(0.75)),
        },
        {
            "Feature": "Log_Amount",
            "Mean": float(train_engineered["Log_Amount"].mean()),
            "Median": float(train_engineered["Log_Amount"].median()),
            "Standard Deviation": float(
                train_engineered["Log_Amount"].std(ddof=1)
            ),
            "Minimum": float(train_engineered["Log_Amount"].min()),
            "Maximum": float(train_engineered["Log_Amount"].max()),
            "Skewness": float(train_engineered["Log_Amount"].skew()),
            "First Quartile": float(
                train_engineered["Log_Amount"].quantile(0.25)
            ),
            "Third Quartile": float(
                train_engineered["Log_Amount"].quantile(0.75)
            ),
        },
    ])

    skewness_comparison = pd.DataFrame([
        {
            "Feature": "Amount",
            "Skewness": float(train_df["Amount"].skew()),
        },
        {
            "Feature": "Log_Amount",
            "Skewness": float(train_engineered["Log_Amount"].skew()),
        },
    ])

    zero_amount_count = int(train_engineered["Zero_Amount"].sum())
    nonzero_amount_count = len(train_engineered) - zero_amount_count
    zero_amount_distribution = pd.DataFrame([
        {
            "Amount Indicator": "Zero (0)",
            "Transaction Count": zero_amount_count,
            "Percentage (%)": percentage(
                zero_amount_count,
                len(train_engineered),
            ),
        },
        {
            "Amount Indicator": "Non-zero (1)",
            "Transaction Count": nonzero_amount_count,
            "Percentage (%)": percentage(
                nonzero_amount_count,
                len(train_engineered),
            ),
        },
    ])

    correlation_features = [
        "Amount",
        "Time",
        "Log_Amount",
        "Zero_Amount",
    ]
    engineered_feature_correlation = train_engineered[
        correlation_features
    ].corr(method="spearman")

    # --------------------------------------------------------
    # 10. VALIDATION CHECKS
    # --------------------------------------------------------

    print_section("FEATURE ENGINEERING VALIDATION")
    original_row_total = sum(len(partition_df) for partition_df in partitions.values())
    engineered_row_total = sum(
        len(partition_df)
        for partition_df in [
            train_engineered,
            validation_engineered,
            test_engineered,
        ]
    )
    original_fraud_total = sum(
        int(partition_df[TARGET].eq(1).sum())
        for partition_df in partitions.values()
    )
    engineered_fraud_total = sum(
        int(partition_df[TARGET].eq(1).sum())
        for partition_df in [
            train_engineered,
            validation_engineered,
            test_engineered,
        ]
    )

    validation_rows = [
        ("Original row counts unchanged",
         original_row_total == 284807),
        ("Original class counts unchanged",
         original_fraud_total == 492),
        ("Original row order preserved",
         all(
             engineered[TARGET].tolist() == original[TARGET].tolist()
             for engineered, original in [
                 (train_engineered, train_df),
                 (validation_engineered, validation_df),
                 (test_engineered, test_df),
             ]
         )),
        ("No missing values introduced",
         all(
             partition_df.isna().sum().sum() == 0
             for partition_df in [
                 train_engineered,
                 validation_engineered,
                 test_engineered,
                 train_engineered_scaled,
                 validation_engineered_scaled,
                 test_engineered_scaled,
             ]
         )),
        ("No infinite values introduced",
         all(
             not np.isinf(
                 partition_df[modelling_features].to_numpy(dtype=float)
             ).any()
             for partition_df in [
                 train_engineered,
                 validation_engineered,
                 test_engineered,
                 train_engineered_scaled,
                 validation_engineered_scaled,
                 test_engineered_scaled,
             ]
         )),
        ("Log_Amount formula verified",
         all(
             np.allclose(
                 partition_df["Log_Amount"].to_numpy(dtype=float),
                 np.log1p(partition_df["Amount"].to_numpy(dtype=float)),
                 rtol=1e-12,
                 atol=1e-12,
             )
             for partition_df in [
                 train_engineered,
                 validation_engineered,
                 test_engineered,
             ]
         )),
        ("Zero_Amount indicator valid",
         all(
             set(partition_df["Zero_Amount"].unique()).issubset({0, 1})
             for partition_df in [
                 train_engineered,
                 validation_engineered,
                 test_engineered,
             ]
         )),
        ("Cyclical time features not created",
         time_units_confirmed is False),
        ("Consistent feature names and order",
         all(
             list(partition_df.columns) ==
             modelling_features + [TARGET]
             for partition_df in [
                 train_engineered,
                 validation_engineered,
                 test_engineered,
             ]
         )),
        ("Training-only scaler fitted",
         engineered_scaler.n_samples_seen_ == len(train_engineered)),
        ("Target excluded from scaling",
         TARGET not in modelling_features),
        ("Metadata excluded from predictors",
         not any(
             "Group" in feature or "Row" in feature
             for feature in modelling_features
         )),
    ]
    feature_validation_checks = pd.DataFrame(
        validation_rows,
        columns=["Validation Check", "Result"],
    )
    feature_validation_checks["Result"] = (
        feature_validation_checks["Result"].map(
            lambda value: "PASS" if value else "FAIL"
        )
    )
    display(feature_validation_checks.to_string(index=False))

    if "FAIL" in feature_validation_checks["Result"].values:
        raise AssertionError("One or more feature engineering checks failed.")

    feature_engineering_summary = pd.DataFrame([
        {
            "Metric": "Training rows",
            "Value": len(train_engineered),
        },
        {
            "Metric": "Validation rows",
            "Value": len(validation_engineered),
        },
        {
            "Metric": "Testing rows",
            "Value": len(test_engineered),
        },
        {
            "Metric": "Original features",
            "Value": len(EXPECTED_ORIGINAL_FEATURES),
        },
        {
            "Metric": "Engineered features",
            "Value": len(engineered_feature_names),
        },
        {
            "Metric": "Modelling features",
            "Value": len(modelling_features),
        },
        {
            "Metric": "Elapsed-time units confirmed",
            "Value": "No",
        },
        {
            "Metric": "Cyclical time features created",
            "Value": "No",
        },
        {
            "Metric": "Scaler fitting partition",
            "Value": "Training only",
        },
        {
            "Metric": "Training scaler row count",
            "Value": len(train_engineered),
        },
    ])

    # --------------------------------------------------------
    # 11. SAVE TABLES
    # --------------------------------------------------------

    print_section("SAVE TABLES")
    table_files = {
        "08_feature_engineering_summary.csv": feature_engineering_summary,
        "08_feature_dictionary.csv": feature_dictionary,
        "08_feature_count_comparison.csv": feature_count_comparison,
        "08_engineered_feature_statistics.csv": engineered_statistics,
        "08_skewness_comparison.csv": skewness_comparison,
        "08_zero_amount_distribution.csv": zero_amount_distribution,
        "08_engineered_feature_correlation.csv":
            engineered_feature_correlation.reset_index().rename(
                columns={"index": "Feature"}
            ),
        "08_feature_validation_checks.csv": feature_validation_checks,
    }
    table_titles = {
        "08_feature_engineering_summary.csv":
            "Feature Engineering Summary",
        "08_feature_dictionary.csv":
            "Feature Dictionary",
        "08_feature_count_comparison.csv":
            "Original and Engineered Feature Counts",
        "08_engineered_feature_statistics.csv":
            "Engineered Feature Training Statistics",
        "08_skewness_comparison.csv":
            "Amount Skewness Comparison",
        "08_zero_amount_distribution.csv":
            "Zero Amount Distribution",
        "08_engineered_feature_correlation.csv":
            "Engineered Feature Correlation Matrix",
        "08_feature_validation_checks.csv":
            "Feature Engineering Validation Checks",
    }

    for csv_filename, dataframe in table_files.items():
        dataframe.to_csv(
            TABLES_DIR / csv_filename,
            index=False,
            float_format="%.17g",
        )
        display(f"CSV table saved successfully: {csv_filename}")
        save_table_png(
            csv_filename[:-4] + ".png",
            table_titles[csv_filename],
            dataframe,
        )

    # --------------------------------------------------------
    # 12. SAVE ACADEMIC FIGURES
    # --------------------------------------------------------

    print_section("SAVE ACADEMIC FIGURES")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(
        train_df["Amount"],
        bins=60,
        color=LEGITIMATE_COLOR,
        alpha=0.85,
    )
    axes[0].set_title("Original Amount")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Training frequency")
    axes[1].hist(
        train_engineered["Log_Amount"],
        bins=60,
        color=FRAUD_COLOR,
        alpha=0.85,
    )
    axes[1].set_title("Log_Amount")
    axes[1].set_xlabel("np.log1p(Amount)")
    axes[1].set_ylabel("Training frequency")
    figure.suptitle(
        "U22 - Original Amount versus Log_Amount",
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U22_Original_vs_Log_Amount.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U22_Original_vs_Log_Amount.png")

    figure, axis = plt.subplots(figsize=(10, 6))
    indicator_labels = ["Zero", "Non-zero"]
    indicator_counts = [zero_amount_count, nonzero_amount_count]
    bars = axis.bar(
        indicator_labels,
        indicator_counts,
        color=[FRAUD_COLOR, LEGITIMATE_COLOR],
        width=0.55,
    )
    axis.set_title("U23 - Zero-Amount Indicator Distribution")
    axis.set_xlabel("Amount indicator")
    axis.set_ylabel("Training transaction count")
    axis.margins(y=0.12)
    for bar, count in zip(bars, indicator_counts):
        pct = percentage(count, len(train_engineered))
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n({pct:.4f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U23_Zero_Amount_Distribution.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U23_Zero_Amount_Distribution.png")

    figure, axis = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        engineered_feature_correlation,
        cmap="vlag",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".3f",
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Spearman correlation coefficient"},
        ax=axis,
    )
    axis.set_title(
        "U24 - Engineered Feature Correlation"
    )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U24_Engineered_Feature_Correlation.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U24_Engineered_Feature_Correlation.png")

    figure, axis = plt.subplots(figsize=(10, 6))
    skew_values = [
        float(train_df["Amount"].skew()),
        float(train_engineered["Log_Amount"].skew()),
    ]
    bars = axis.bar(
        ["Amount", "Log_Amount"],
        skew_values,
        color=[LEGITIMATE_COLOR, FRAUD_COLOR],
        width=0.55,
    )
    axis.axhline(0, color="black", linewidth=1)
    axis.set_title("U25 - Feature Skewness Comparison")
    axis.set_xlabel("Feature")
    axis.set_ylabel("Skewness")
    axis.margins(y=0.12)
    for bar, value in zip(bars, skew_values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.6f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U25_Feature_Skewness_Comparison.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U25_Feature_Skewness_Comparison.png")

    # U26 is intentionally omitted because elapsed-second units
    # are not confirmed by the available documentation.

    # --------------------------------------------------------
    # 13. SAVE DATASETS AND SCALER
    # --------------------------------------------------------

    print_section("SAVE ENGINEERED DATASETS")
    train_engineered.to_csv(
        PROCESSED_OUTPUT_DIR / "08_train_engineered.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    validation_engineered.to_csv(
        PROCESSED_OUTPUT_DIR / "08_validation_engineered.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    test_engineered.to_csv(
        PROCESSED_OUTPUT_DIR / "08_test_engineered.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    train_engineered_scaled.to_csv(
        PROCESSED_OUTPUT_DIR / "08_train_engineered_scaled.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    validation_engineered_scaled.to_csv(
        PROCESSED_OUTPUT_DIR / "08_validation_engineered_scaled.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    test_engineered_scaled.to_csv(
        PROCESSED_OUTPUT_DIR / "08_test_engineered_scaled.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )

    feature_manifest = {
        "source_split_run": split_run.run_id,
        "modelling_features": modelling_features,
        "original_feature_count": len(EXPECTED_ORIGINAL_FEATURES),
        "engineered_feature_names": engineered_feature_names,
        "engineered_feature_count": len(engineered_feature_names),
        "modelling_feature_count": len(modelling_features),
        "target": TARGET,
        "elapsed_time_units_confirmed": time_units_confirmed,
        "time_features_created": [],
        "redundant_elapsed_time_hours_included":
            "Elapsed_Time_Hours" in modelling_features,
        "scaler": "StandardScaler",
        "scaler_fitted_on": "Training engineered predictors only",
        "training_rows_used": len(train_engineered),
        "feature_order": modelling_features,
    }
    with open(
        PROCESSED_OUTPUT_DIR / "08_feature_manifest.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(feature_manifest, file, indent=2, ensure_ascii=False)

    joblib.dump(engineered_scaler, SCALER_PATH)
    display("Saved all 6 engineered dataset files.")
    display("Saved 08_feature_manifest.json")
    display(f"Saved new engineered scaler: {SCALER_PATH}")

    # --------------------------------------------------------
    # 14. FINAL RELOAD AND VERIFICATION
    # --------------------------------------------------------

    print_section("FINAL RELOAD AND VERIFICATION")
    reloaded_unscaled = {
        "Training": pd.read_csv(
            PROCESSED_OUTPUT_DIR / "08_train_engineered.csv.gz",
            compression="gzip",
        ),
        "Validation": pd.read_csv(
            PROCESSED_OUTPUT_DIR / "08_validation_engineered.csv.gz",
            compression="gzip",
        ),
        "Testing": pd.read_csv(
            PROCESSED_OUTPUT_DIR / "08_test_engineered.csv.gz",
            compression="gzip",
        ),
    }
    reloaded_scaled = {
        "Training": pd.read_csv(
            PROCESSED_OUTPUT_DIR / "08_train_engineered_scaled.csv.gz",
            compression="gzip",
        ),
        "Validation": pd.read_csv(
            PROCESSED_OUTPUT_DIR / "08_validation_engineered_scaled.csv.gz",
            compression="gzip",
        ),
        "Testing": pd.read_csv(
            PROCESSED_OUTPUT_DIR / "08_test_engineered_scaled.csv.gz",
            compression="gzip",
        ),
    }
    reloaded_scaler = joblib.load(SCALER_PATH)
    with open(
        PROCESSED_OUTPUT_DIR / "08_feature_manifest.json",
        "r",
        encoding="utf-8",
    ) as file:
        reloaded_manifest = json.load(file)

    reloaded_row_total = 0
    reloaded_fraud_total = 0
    for partition_name in ["Training", "Validation", "Testing"]:
        unscaled_original = {
            "Training": train_engineered,
            "Validation": validation_engineered,
            "Testing": test_engineered,
        }[partition_name]
        reloaded_unscaled_df = reloaded_unscaled[partition_name]
        reloaded_scaled_df = reloaded_scaled[partition_name]

        if len(reloaded_unscaled_df) != len(unscaled_original):
            raise AssertionError(
                f"Reloaded unscaled row count mismatch: {partition_name}"
            )
        if len(reloaded_scaled_df) != len(unscaled_original):
            raise AssertionError(
                f"Reloaded scaled row count mismatch: {partition_name}"
            )
        if not np.array_equal(
            reloaded_unscaled_df[TARGET].to_numpy(),
            unscaled_original[TARGET].to_numpy(),
        ):
            raise AssertionError(
                f"Reloaded class sequence mismatch: {partition_name}"
            )
        if not np.array_equal(
            reloaded_scaled_df[TARGET].to_numpy(),
            unscaled_original[TARGET].to_numpy(),
        ):
            raise AssertionError(
                f"Reloaded scaled class sequence mismatch: {partition_name}"
            )
        reloaded_row_total += len(reloaded_unscaled_df)
        reloaded_fraud_total += int(
            reloaded_unscaled_df[TARGET].eq(1).sum()
        )

        if reloaded_unscaled_df.isna().sum().sum() != 0:
            raise AssertionError(
                f"Reloaded unscaled missing values: {partition_name}"
            )
        if reloaded_scaled_df.isna().sum().sum() != 0:
            raise AssertionError(
                f"Reloaded scaled missing values: {partition_name}"
            )

        original_unscaled = unscaled_original[
            modelling_features + [TARGET]
        ].reset_index(drop=True)
        reloaded_unscaled_reset = reloaded_unscaled_df[
            modelling_features + [TARGET]
        ].reset_index(drop=True)
        if not np.allclose(
            original_unscaled.to_numpy(dtype=float),
            reloaded_unscaled_reset.to_numpy(dtype=float),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        ):
            raise AssertionError(
                f"Reloaded unscaled numerical mismatch: {partition_name}"
            )

        recalculated_scaled = reloaded_scaler.transform(
            unscaled_original[modelling_features]
        )
        if not np.allclose(
            reloaded_scaled_df[modelling_features].to_numpy(dtype=float),
            recalculated_scaled,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        ):
            raise AssertionError(
                f"Reloaded scaled numerical mismatch: {partition_name}"
            )

    if reloaded_row_total != 284807:
        raise AssertionError("Reloaded transaction row total mismatch.")
    if reloaded_fraud_total != 492:
        raise AssertionError("Reloaded fraudulent transaction total mismatch.")
    if reloaded_scaler.n_features_in_ != len(modelling_features):
        raise AssertionError("Reloaded scaler feature count mismatch.")
    if reloaded_scaler.n_samples_seen_ != len(train_engineered):
        raise AssertionError("Reloaded scaler training-row count mismatch.")
    if reloaded_manifest["feature_order"] != modelling_features:
        raise AssertionError("Reloaded feature manifest order mismatch.")
    if reloaded_manifest["target"] != TARGET:
        raise AssertionError("Reloaded manifest target mismatch.")

    display(f"Reloaded transaction rows: {reloaded_row_total:,}")
    display(f"Reloaded fraudulent transactions: {reloaded_fraud_total:,}")
    display(
        f"Reloaded scaler training rows: "
        f"{int(reloaded_scaler.n_samples_seen_):,}"
    )
    display(
        f"Reloaded scaler feature count: "
        f"{reloaded_scaler.n_features_in_}"
    )
    display("Reloaded unscaled and scaled numerical integrity: PASS")
    display("Reloaded class and original row-order sequences: PASS")

    expected_outputs = [
        TABLES_DIR / "08_feature_engineering_summary.csv",
        TABLES_DIR / "08_feature_engineering_summary.png",
        TABLES_DIR / "08_feature_dictionary.csv",
        TABLES_DIR / "08_feature_dictionary.png",
        TABLES_DIR / "08_feature_count_comparison.csv",
        TABLES_DIR / "08_feature_count_comparison.png",
        TABLES_DIR / "08_engineered_feature_statistics.csv",
        TABLES_DIR / "08_engineered_feature_statistics.png",
        TABLES_DIR / "08_skewness_comparison.csv",
        TABLES_DIR / "08_skewness_comparison.png",
        TABLES_DIR / "08_zero_amount_distribution.csv",
        TABLES_DIR / "08_zero_amount_distribution.png",
        TABLES_DIR / "08_engineered_feature_correlation.csv",
        TABLES_DIR / "08_engineered_feature_correlation.png",
        TABLES_DIR / "08_feature_validation_checks.csv",
        TABLES_DIR / "08_feature_validation_checks.png",
        FIGURES_DIR / "U22_Original_vs_Log_Amount.png",
        FIGURES_DIR / "U23_Zero_Amount_Distribution.png",
        FIGURES_DIR / "U24_Engineered_Feature_Correlation.png",
        FIGURES_DIR / "U25_Feature_Skewness_Comparison.png",
        LOG_FILE,
        SCALER_PATH,
    ]
    missing_or_empty = [
        str(path) for path in expected_outputs
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing_or_empty:
        raise FileNotFoundError(
            "Missing or empty files:\n" + "\n".join(missing_or_empty)
        )

    processed_expected = [
        PROCESSED_OUTPUT_DIR / "08_train_engineered.csv.gz",
        PROCESSED_OUTPUT_DIR / "08_validation_engineered.csv.gz",
        PROCESSED_OUTPUT_DIR / "08_test_engineered.csv.gz",
        PROCESSED_OUTPUT_DIR / "08_train_engineered_scaled.csv.gz",
        PROCESSED_OUTPUT_DIR / "08_validation_engineered_scaled.csv.gz",
        PROCESSED_OUTPUT_DIR / "08_test_engineered_scaled.csv.gz",
        PROCESSED_OUTPUT_DIR / "08_feature_manifest.json",
    ]
    for path in processed_expected:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing or empty processed-data file: {path}"
            )

    display("All expected output tables, graphs and log verified.")
    display("All 6 engineered datasets verified.")
    display("Feature manifest and fitted scaler verified.")

    print_section("GENERATED TABLES")
    for csv_filename in sorted(table_files):
        display(csv_filename)
        display(csv_filename[:-4] + ".png")

    print_section("GENERATED FIGURES")
    for filename in [
        "U22_Original_vs_Log_Amount.png",
        "U23_Zero_Amount_Distribution.png",
        "U24_Engineered_Feature_Correlation.png",
        "U25_Feature_Skewness_Comparison.png",
    ]:
        display(filename)
    display(
        "U26_Cyclical_Time_Representation.png not generated "
        "because Time units are unconfirmed."
    )

    elapsed_seconds = time.perf_counter() - start_time
    print_section("FINAL SUCCESS")
    display(f"Total execution time: {elapsed_seconds:.2f} seconds")
    display(f"Output location: {OUTPUT_DIR}")
    display(f"Processed-data location: {PROCESSED_OUTPUT_DIR}")
    display(f"Scaler location: {SCALER_PATH}")
    write_completion_manifest(
        BASE_DIR,
        OUTPUT_DIR,
        "08_feature_engineering",
        TIMESTAMP,
        {"split_run": split_run.run_id},
    )
    display(
        "Script 08 completed successfully. "
        "Only Log_Amount and Zero_Amount were created because "
        "the elapsed-second unit of Time could not be confirmed."
    )

    if os.name == "nt":
        os.startfile(str(OUTPUT_DIR))


# ============================================================
# 15. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except Exception:
        display("\nERROR DURING EXECUTION")
        display(traceback.format_exc())
        raise
