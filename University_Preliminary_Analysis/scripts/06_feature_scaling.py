# ============================================================
# LD7187 - MACHINE LEARNING ON CLOUD
# UNIVERSITY PRELIMINARY ANALYSIS
# SCRIPT 06 - FEATURE SCALING
# ============================================================

import argparse
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont
from sklearn.preprocessing import StandardScaler
from pipeline_paths import (
    new_run_timestamp,
    resolve_split_run,
    write_completion_manifest,
)


# ============================================================
# 1. CONFIGURE PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_BASE_DIR = BASE_DIR / "processed_data"
INPUT_DIR = PROCESSED_BASE_DIR

TRAIN_PATH = INPUT_DIR / "05_train.csv.gz"
VALIDATION_PATH = INPUT_DIR / "05_validation.csv.gz"
TEST_PATH = INPUT_DIR / "05_test.csv.gz"
METADATA_PATH = INPUT_DIR / "05_split_metadata.csv.gz"

TARGET = "Class"
EXPECTED_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
EXPECTED_COLUMNS = EXPECTED_FEATURES + [TARGET]
RANDOM_STATE = 42

TIMESTAMP = new_run_timestamp(
    BASE_DIR,
    "06_feature_scaling",
    ("processed_data", "models"),
)
OUTPUT_DIR = BASE_DIR / "outputs" / f"06_feature_scaling_{TIMESTAMP}"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
LOG_FILE = OUTPUT_DIR / "06_terminal_output.txt"

SCALED_OUTPUT_DIR = (
    PROCESSED_BASE_DIR / f"06_feature_scaling_{TIMESTAMP}"
)

MODEL_DIR = BASE_DIR / "models" / f"06_feature_scaling_{TIMESTAMP}"
SCALER_PATH = MODEL_DIR / "06_standard_scaler.joblib"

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
        float_format=lambda value: f"{value:.6f}",
    )
    lines = table_text.splitlines() or ["No data available"]

    column_widths = [0] * max((len(line.split()) for line in lines), default=1)
    for line in lines:
        for index, part in enumerate(line.split()):
            column_widths[index] = max(
                column_widths[index],
                int(body_font.getlength(part)) + 24,
            )

    table_width = max(1000, sum(column_widths) + 100)
    table_height = len(lines) * 34 + 50
    image_width = max(
        1800,
        table_width,
        int(title_font.getlength(title)) + 150,
        int(subtitle_font.getlength(
            "LD7187 - University Feature Scaling"
        )) + 150,
    )

    max_rows_per_page = 38
    page_count = max(1, int(np.ceil(len(lines) / max_rows_per_page)))

    for page_number in range(page_count):
        page_lines = lines[
            page_number * max_rows_per_page:
            (page_number + 1) * max_rows_per_page
        ]
        page_height = 210 + len(page_lines) * 34
        image = Image.new(
            "RGB",
            (image_width, page_height),
            "white",
        )
        draw = ImageDraw.Draw(image)

        draw.text((50, 25), title, fill="black", font=title_font)
        subtitle = (
            "LD7187 - University Feature Scaling"
            if page_count == 1
            else (
                "LD7187 - University Feature Scaling "
                f"(Page {page_number + 1} of {page_count})"
            )
        )
        draw.text((50, 82), subtitle, fill="black", font=subtitle_font)
        draw.line((50, 125, image_width - 50, 125),
                  fill="black", width=3)

        y_position = 150
        for line_index, line in enumerate(page_lines):
            absolute_line_index = (
                page_number * max_rows_per_page + line_index
            )
            font = (
                header_font
                if absolute_line_index == 0
                else body_font
            )
            draw.text((50, y_position), line,
                      fill="black", font=font)
            y_position += 34

        png_name = filename
        if page_count > 1:
            png_name = (
                filename[:-4]
                + f"_page_{page_number + 1:02d}.png"
            )
        image.save(
            TABLES_DIR / png_name,
            dpi=(300, 300),
            format="PNG",
        )
        display(f"PNG table saved successfully: {png_name}")


def feature_statistics(dataframe):
    rows = []
    for feature in EXPECTED_FEATURES:
        values = dataframe[feature].to_numpy(dtype=float)
        rows.append({
            "Feature": feature,
            "Mean": float(np.mean(values)),
            "Population Standard Deviation": float(np.std(values, ddof=0)),
            "Minimum": float(np.min(values)),
            "Maximum": float(np.max(values)),
            "Median": float(np.median(values)),
            "First Quartile": float(np.quantile(values, 0.25)),
            "Third Quartile": float(np.quantile(values, 0.75)),
            "Interquartile Range": float(
                np.quantile(values, 0.75) - np.quantile(values, 0.25)
            ),
        })
    return pd.DataFrame(rows)


# ============================================================
# 3. MAIN FEATURE-SCALING FUNCTION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run University step 06 feature scaling."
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
    SCALED_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    print_section("LD7187 - FEATURE SCALING")
    display(f"Execution date: {datetime.now()}")
    display(f"Random seed used by prior split: {RANDOM_STATE}")
    display(f"Training input: {TRAIN_PATH}")
    display(f"Validation input: {VALIDATION_PATH}")
    display(f"Testing input: {TEST_PATH}")
    display(f"Metadata input: {METADATA_PATH}")
    display(f"Output folder: {OUTPUT_DIR}")
    display(f"Scaled-data folder: {SCALED_OUTPUT_DIR}")
    display(f"Scaler folder: {MODEL_DIR}")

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
    split_metadata = pd.read_csv(METADATA_PATH, compression="gzip")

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
    display(
        f"Training: {len(train_df):,} rows, "
        f"{len(train_df.columns)} columns"
    )
    display(
        f"Validation: {len(validation_df):,} rows, "
        f"{len(validation_df.columns)} columns"
    )
    display(
        f"Testing: {len(test_df):,} rows, "
        f"{len(test_df.columns)} columns"
    )

    for partition_name, partition_df in partitions.items():
        if list(partition_df.columns) != EXPECTED_COLUMNS:
            raise AssertionError(
                f"{partition_name} feature order or target column is invalid."
            )
        expected_rows, expected_fraud = expected_counts[partition_name]
        if len(partition_df) != expected_rows:
            raise AssertionError(
                f"{partition_name} expected {expected_rows:,} rows, "
                f"found {len(partition_df):,}."
            )
        fraud_count = int(partition_df[TARGET].eq(1).sum())
        legitimate_count = int(partition_df[TARGET].eq(0).sum())
        if fraud_count != expected_fraud:
            raise AssertionError(
                f"{partition_name} expected {expected_fraud} fraud cases, "
                f"found {fraud_count}."
            )
        if legitimate_count + fraud_count != len(partition_df):
            raise AssertionError(
                f"{partition_name} contains missing or invalid target values."
            )
        display(
            f"{partition_name} class counts: "
            f"{legitimate_count:,} legitimate, "
            f"{fraud_count:,} fraudulent"
        )

        if partition_df.isna().sum().sum() != 0:
            raise AssertionError(
                f"{partition_name} contains missing values."
            )
        if (~partition_df[TARGET].isin([0, 1])).sum() != 0:
            raise AssertionError(
                f"{partition_name} contains invalid target labels."
            )

        for column in EXPECTED_COLUMNS:
            if not pd.api.types.is_numeric_dtype(partition_df[column]):
                raise AssertionError(
                    f"{partition_name} column {column} is not numerical."
                )
            values = pd.to_numeric(
                partition_df[column],
                errors="coerce",
            ).to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(values).any():
                raise AssertionError(
                    f"{partition_name} contains infinite values in {column}."
                )

    if list(split_metadata.columns) != [
        "Original_Row_ID",
        "Duplicate_Group_ID",
        "Assigned_Split",
    ]:
        raise AssertionError("Unexpected Script 05 metadata structure.")
    if len(split_metadata) != 284807:
        raise AssertionError("Metadata does not contain 284807 records.")
    if split_metadata["Original_Row_ID"].duplicated().any():
        raise AssertionError("Metadata contains duplicate row identifiers.")
    if not np.array_equal(
        split_metadata["Original_Row_ID"].to_numpy(),
        np.arange(1, 284808),
    ):
        raise AssertionError("Metadata row identifiers are not aligned.")

    metadata_counts = split_metadata["Assigned_Split"].value_counts()
    for split_name, (expected_rows, _) in expected_counts.items():
        metadata_rows = int(metadata_counts.get(split_name, 0))
        if metadata_rows != expected_rows:
            raise AssertionError(
                f"Metadata {split_name} count mismatch: "
                f"expected {expected_rows:,}, found {metadata_rows:,}"
            )

    train_groups = set(split_metadata.loc[
        split_metadata["Assigned_Split"].eq("Training"),
        "Duplicate_Group_ID",
    ])
    validation_groups = set(split_metadata.loc[
        split_metadata["Assigned_Split"].eq("Validation"),
        "Duplicate_Group_ID",
    ])
    test_groups = set(split_metadata.loc[
        split_metadata["Assigned_Split"].eq("Testing"),
        "Duplicate_Group_ID",
    ])
    group_overlap = (
        len(train_groups & validation_groups)
        + len(train_groups & test_groups)
        + len(validation_groups & test_groups)
    )
    if group_overlap != 0:
        raise AssertionError(
            f"Duplicate group leakage found: {group_overlap} overlapping groups."
        )
    display("Group separation verified: 0 overlapping groups.")
    display("Metadata excluded from all predictive datasets.")
    display("Missing values: 0")
    display("Infinite values: 0")
    display("Feature names and order verified.")

    # --------------------------------------------------------
    # 5. FIT TRAINING-ONLY STANDARD SCALER
    # --------------------------------------------------------

    print_section("TRAINING-ONLY FEATURE SCALING")
    train_features_before = train_df[EXPECTED_FEATURES].copy()
    validation_features_before = validation_df[EXPECTED_FEATURES].copy()
    test_features_before = test_df[EXPECTED_FEATURES].copy()

    scaler = StandardScaler()
    train_features_scaled = scaler.fit_transform(train_features_before)
    validation_features_scaled = scaler.transform(validation_features_before)
    test_features_scaled = scaler.transform(test_features_before)

    display(
        f"Scaler fitted exclusively on "
        f"{len(train_features_before):,} training rows."
    )
    display("Validation and test predictors transformed with the training scaler.")
    display("The original Script 05 datasets were not modified.")

    train_scaled_df = pd.DataFrame(
        train_features_scaled,
        columns=EXPECTED_FEATURES,
        index=train_df.index,
    )
    train_scaled_df[TARGET] = train_df[TARGET].to_numpy()

    validation_scaled_df = pd.DataFrame(
        validation_features_scaled,
        columns=EXPECTED_FEATURES,
        index=validation_df.index,
    )
    validation_scaled_df[TARGET] = validation_df[TARGET].to_numpy()

    test_scaled_df = pd.DataFrame(
        test_features_scaled,
        columns=EXPECTED_FEATURES,
        index=test_df.index,
    )
    test_scaled_df[TARGET] = test_df[TARGET].to_numpy()

    # --------------------------------------------------------
    # 6. BEFORE AND AFTER STATISTICS
    # --------------------------------------------------------

    print_section("TRAINING FEATURE STATISTICS")
    before_statistics = feature_statistics(train_df)
    after_statistics = feature_statistics(train_scaled_df)

    display("Training statistics before scaling:")
    display(before_statistics.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    ))
    display("Training statistics after scaling:")
    display(after_statistics.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    ))

    selected_features = ["Time", "Amount", "V1", "V4", "V10", "V12", "V14"]
    selected_comparison_rows = []
    before_lookup = before_statistics.set_index("Feature")
    after_lookup = after_statistics.set_index("Feature")
    for feature in selected_features:
        before_row = before_lookup.loc[feature]
        after_row = after_lookup.loc[feature]
        selected_comparison_rows.append({
            "Feature": feature,
            "Mean Before": float(before_row["Mean"]),
            "Mean After": float(after_row["Mean"]),
            "Population Std Before": float(
                before_row["Population Standard Deviation"]
            ),
            "Population Std After": float(
                after_row["Population Standard Deviation"]
            ),
            "Minimum Before": float(before_row["Minimum"]),
            "Minimum After": float(after_row["Minimum"]),
            "Maximum Before": float(before_row["Maximum"]),
            "Maximum After": float(after_row["Maximum"]),
        })
    selected_comparison = pd.DataFrame(selected_comparison_rows)

    # --------------------------------------------------------
    # 7. SCALING VALIDATION CHECKS
    # --------------------------------------------------------

    print_section("SCALING VALIDATION CHECKS")
    constant_features = [
        EXPECTED_FEATURES[index]
        for index, scale in enumerate(scaler.scale_)
        if scale == 1.0 and scaler.var_[index] == 0.0
    ]
    non_constant_features = [
        feature for feature in EXPECTED_FEATURES
        if feature not in constant_features
    ]

    mean_errors = []
    std_errors = []
    for feature in non_constant_features:
        values = train_scaled_df[feature].to_numpy(dtype=float)
        mean_errors.append(abs(float(np.mean(values))))
        std_errors.append(
            abs(float(np.std(values, ddof=0)) - 1.0)
        )

    if mean_errors and max(mean_errors) > 1e-10:
        raise AssertionError(
            f"Training feature mean tolerance failed: {max(mean_errors):.3e}"
        )
    if std_errors and max(std_errors) > 1e-10:
        raise AssertionError(
            f"Training feature standard-deviation tolerance failed: "
            f"{max(std_errors):.3e}"
        )

    validation_checks = [
        ("Training rows retained", len(train_scaled_df) == len(train_df)),
        ("Validation rows retained", len(validation_scaled_df) == len(validation_df)),
        ("Test rows retained", len(test_scaled_df) == len(test_df)),
        ("All 30 predictors retained", len(train_scaled_df.columns) == 31),
        ("Target excluded from scaler fit", TARGET not in EXPECTED_FEATURES),
        ("Metadata excluded from scaler fit", len(EXPECTED_FEATURES) == 30),
        ("Training means approximately zero", max(mean_errors) <= 1e-10),
        ("Training population standard deviations approximately one",
         max(std_errors) <= 1e-10),
        ("No missing values introduced",
         sum(
             partition_df.isna().sum().sum()
             for partition_df in [
                 train_scaled_df,
                 validation_scaled_df,
                 test_scaled_df,
             ]
         ) == 0),
        ("No infinite values introduced", all(
            not np.isinf(
                partition_df[EXPECTED_FEATURES].to_numpy(dtype=float)
            ).any()
            for partition_df in [
                train_scaled_df,
                validation_scaled_df,
                test_scaled_df,
            ]
        )),
        ("Training row order preserved",
         train_scaled_df[TARGET].tolist() == train_df[TARGET].tolist()),
        ("Validation row order preserved",
         validation_scaled_df[TARGET].tolist() == validation_df[TARGET].tolist()),
        ("Test row order preserved",
         test_scaled_df[TARGET].tolist() == test_df[TARGET].tolist()),
    ]
    scaling_validation_checks = pd.DataFrame(
        validation_checks,
        columns=["Validation Check", "Result"],
    )
    scaling_validation_checks["Result"] = (
        scaling_validation_checks["Result"].map(
            lambda value: "PASS" if value else "FAIL"
        )
    )

    display(scaling_validation_checks.to_string(index=False))
    display(
        f"Maximum non-constant training mean absolute error: "
        f"{max(mean_errors) if mean_errors else 0.0:.3e}"
    )
    display(
        f"Maximum non-constant training standard-deviation error: "
        f"{max(std_errors) if std_errors else 0.0:.3e}"
    )
    display(
        f"Constant features: "
        f"{constant_features if constant_features else 'None'}"
    )

    if "FAIL" in scaling_validation_checks["Result"].values:
        raise AssertionError("One or more scaling validation checks failed.")

    # --------------------------------------------------------
    # 8. SCALER PARAMETERS TABLE
    # --------------------------------------------------------

    scaler_parameters = pd.DataFrame({
        "Feature": EXPECTED_FEATURES,
        "Training Mean": scaler.mean_,
        "Training Population Variance": scaler.var_,
        "Feature Constant": [
            "Yes" if feature in constant_features else "No"
            for feature in EXPECTED_FEATURES
        ],
    })

    scaling_summary = pd.DataFrame({
        "Metric": [
            "Scaling Method",
            "Random Seed",
            "Training Rows",
            "Validation Rows",
            "Testing Rows",
            "Predictive Features",
            "Target",
            "Training Mean Maximum Absolute Error",
            "Training Std Maximum Absolute Error",
            "Constant Features",
            "Class Values Transformed",
            "Row Records Removed",
            "Row Records Added",
            "Validation and Test Fit",
        ],
        "Value": [
            "StandardScaler",
            RANDOM_STATE,
            len(train_df),
            len(validation_df),
            len(test_df),
            len(EXPECTED_FEATURES),
            TARGET,
            max(mean_errors) if mean_errors else 0.0,
            max(std_errors) if std_errors else 0.0,
            len(constant_features),
            "No",
            0,
            0,
            "Training data only",
        ],
    })

    # --------------------------------------------------------
    # 9. INVERSE TRANSFORMATION CHECK
    # --------------------------------------------------------

    print_section("INVERSE TRANSFORMATION VERIFICATION")
    inverse_train = scaler.inverse_transform(train_features_scaled)
    inverse_validation = scaler.inverse_transform(validation_features_scaled)
    inverse_test = scaler.inverse_transform(test_features_scaled)

    inverse_checks = [
        np.allclose(
            train_features_before.to_numpy(dtype=float),
            inverse_train,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        ),
        np.allclose(
            validation_features_before.to_numpy(dtype=float),
            inverse_validation,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        ),
        np.allclose(
            test_features_before.to_numpy(dtype=float),
            inverse_test,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True,
        ),
    ]
    if not all(inverse_checks):
        raise AssertionError(
            "Inverse transformation did not reproduce original features."
        )
    display("Training inverse transformation: PASS")
    display("Validation inverse transformation: PASS")
    display("Test inverse transformation: PASS")
    display("Inverse numerical tolerance: rtol=1e-10, atol=1e-10")

    # --------------------------------------------------------
    # 10. SAVE TABLE CSV AND PNG OUTPUTS
    # --------------------------------------------------------

    print_section("SAVE TABLES")
    table_files = {
        "06_scaling_summary.csv": scaling_summary,
        "06_training_statistics_before_scaling.csv": before_statistics,
        "06_training_statistics_after_scaling.csv": after_statistics,
        "06_selected_feature_comparison.csv": selected_comparison,
        "06_scaling_validation_checks.csv": scaling_validation_checks,
        "06_scaler_parameters.csv": scaler_parameters,
    }
    table_titles = {
        "06_scaling_summary.csv": "Scaling Summary",
        "06_training_statistics_before_scaling.csv":
            "Training Statistics Before Scaling",
        "06_training_statistics_after_scaling.csv":
            "Training Statistics After Scaling",
        "06_selected_feature_comparison.csv":
            "Selected Feature Scaling Comparison",
        "06_scaling_validation_checks.csv":
            "Feature Scaling Validation Checks",
        "06_scaler_parameters.csv":
            "Fitted StandardScaler Parameters",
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
    # 11. SAVE ACADEMIC FIGURES
    # --------------------------------------------------------

    print_section("SAVE ACADEMIC FIGURES")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(
        train_features_before["Amount"],
        bins=60,
        color="#1f77b4",
        alpha=0.85,
    )
    axes[0].set_title("Original Amount")
    axes[0].set_xlabel("Amount")
    axes[0].set_ylabel("Training frequency")
    axes[1].hist(
        train_scaled_df["Amount"],
        bins=60,
        color="#d95f02",
        alpha=0.85,
    )
    axes[1].set_title("Standardised Amount")
    axes[1].set_xlabel("Standardised Amount")
    axes[1].set_ylabel("Training frequency")
    figure.suptitle(
        "U15 - Training Amount Distribution Before and After Scaling",
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U15_Amount_Before_After_Scaling.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U15_Amount_Before_After_Scaling.png")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(
        train_features_before["Time"],
        bins=60,
        color="#1f77b4",
        alpha=0.85,
    )
    axes[0].set_title("Original Time")
    axes[0].set_xlabel("Elapsed Time (dataset units)")
    axes[0].set_ylabel("Training frequency")
    axes[1].hist(
        train_scaled_df["Time"],
        bins=60,
        color="#d95f02",
        alpha=0.85,
    )
    axes[1].set_title("Standardised Time")
    axes[1].set_xlabel("Standardised Time")
    axes[1].set_ylabel("Training frequency")
    figure.suptitle(
        "U16 - Training Time Distribution Before and After Scaling",
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U16_Time_Before_After_Scaling.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U16_Time_Before_After_Scaling.png")

    box_features = ["Amount", "V1", "V4", "V10", "V12", "V14"]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.ravel()
    axes[0].boxplot(
        [train_features_before[feature].to_numpy() for feature in box_features],
        tick_labels=box_features,
        patch_artist=True,
        boxprops={"facecolor": "#1f77b4", "alpha": 0.8},
        medianprops={"color": "black"},
    )
    axes[0].set_title("Original selected features")
    axes[0].set_ylabel("Original feature value")
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].boxplot(
        [train_scaled_df[feature].to_numpy() for feature in box_features],
        tick_labels=box_features,
        patch_artist=True,
        boxprops={"facecolor": "#d95f02", "alpha": 0.8},
        medianprops={"color": "black"},
    )
    axes[1].set_title("Standardised selected features")
    axes[1].set_ylabel("Standardised feature value")
    axes[1].tick_params(axis="x", rotation=25)

    axes[2].hist(
        train_features_before["Amount"],
        bins=50,
        color="#1f77b4",
        alpha=0.85,
    )
    axes[2].set_title("Amount detail before scaling")
    axes[2].set_xlabel("Original Amount")
    axes[2].set_ylabel("Frequency")

    axes[3].hist(
        train_scaled_df["Amount"],
        bins=50,
        color="#d95f02",
        alpha=0.85,
    )
    axes[3].set_title("Amount detail after scaling")
    axes[3].set_xlabel("Standardised Amount")
    axes[3].set_ylabel("Frequency")

    figure.suptitle(
        "U17 - Selected Feature Boxplots Before and After Scaling",
        fontweight="bold",
    )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U17_Feature_Scaling_Boxplots.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U17_Feature_Scaling_Boxplots.png")

    figure, axis = plt.subplots(figsize=(13, 9))
    positions = np.arange(len(EXPECTED_FEATURES))
    axis.plot(
        positions,
        before_statistics["Population Standard Deviation"],
        marker="o",
        linewidth=1.5,
        markersize=4,
        color="#1f77b4",
        label="Before scaling",
    )
    axis.plot(
        positions,
        after_statistics["Population Standard Deviation"],
        marker="o",
        linewidth=1.5,
        markersize=4,
        color="#d95f02",
        label="After scaling",
    )
    axis.axhline(
        1.0,
        color="#4d4d4d",
        linestyle="--",
        linewidth=1.5,
        label="Unit standard deviation",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(EXPECTED_FEATURES, rotation=90)
    axis.set_xlabel("Predictive feature")
    axis.set_ylabel("Population standard deviation")
    axis.set_title(
        "U18 - Training Feature Standard Deviation Before and After Scaling"
    )
    axis.legend()
    axis.margins(x=0.02)
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U18_Feature_Standard_Deviation_Comparison.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display(
        "Graph saved successfully: "
        "U18_Feature_Standard_Deviation_Comparison.png"
    )

    # --------------------------------------------------------
    # 12. SAVE SCALER AND SCALED DATASETS
    # --------------------------------------------------------

    print_section("SAVE SCALER AND SCALED DATASETS")
    joblib.dump(scaler, SCALER_PATH)
    display(f"Scaler saved successfully: {SCALER_PATH}")

    train_scaled_df.to_csv(
        SCALED_OUTPUT_DIR / "06_train_scaled.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    validation_scaled_df.to_csv(
        SCALED_OUTPUT_DIR / "06_validation_scaled.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    test_scaled_df.to_csv(
        SCALED_OUTPUT_DIR / "06_test_scaled.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    display("Saved 06_train_scaled.csv.gz")
    display("Saved 06_validation_scaled.csv.gz")
    display("Saved 06_test_scaled.csv.gz")

    # --------------------------------------------------------
    # 13. FINAL RELOAD AND CONSISTENT TRANSFORMATION
    # --------------------------------------------------------

    print_section("FINAL RELOAD AND VERIFICATION")
    reloaded_train = pd.read_csv(
        SCALED_OUTPUT_DIR / "06_train_scaled.csv.gz",
        compression="gzip",
    )
    reloaded_validation = pd.read_csv(
        SCALED_OUTPUT_DIR / "06_validation_scaled.csv.gz",
        compression="gzip",
    )
    reloaded_test = pd.read_csv(
        SCALED_OUTPUT_DIR / "06_test_scaled.csv.gz",
        compression="gzip",
    )
    reloaded_scaler = joblib.load(SCALER_PATH)

    reloaded_partitions = {
        "Training": reloaded_train,
        "Validation": reloaded_validation,
        "Testing": reloaded_test,
    }

    reloaded_rows = 0
    reloaded_fraud = 0
    for partition_name, reloaded_df in reloaded_partitions.items():
        expected_df = partitions[partition_name]
        if list(reloaded_df.columns) != EXPECTED_COLUMNS:
            raise AssertionError(
                f"Reloaded {partition_name} columns are invalid."
            )
        if len(reloaded_df) != len(expected_df):
            raise AssertionError(
                f"Reloaded {partition_name} row count mismatch."
            )
        reloaded_rows += len(reloaded_df)
        reloaded_fraud += int(reloaded_df[TARGET].eq(1).sum())
        if not np.array_equal(
            reloaded_df[TARGET].to_numpy(),
            expected_df[TARGET].to_numpy(),
        ):
            raise AssertionError(
                f"Reloaded {partition_name} class sequence changed."
            )
        if reloaded_df.isna().sum().sum() != 0:
            raise AssertionError(
                f"Reloaded {partition_name} contains missing values."
            )
        if np.isinf(
            reloaded_df[EXPECTED_FEATURES].to_numpy(dtype=float)
        ).any():
            raise AssertionError(
                f"Reloaded {partition_name} contains infinite values."
            )

    if reloaded_rows != 284807:
        raise AssertionError("Reloaded total transaction count mismatch.")
    if reloaded_fraud != 492:
        raise AssertionError("Reloaded fraudulent transaction count mismatch.")
    if reloaded_scaler.n_features_in_ != 30:
        raise AssertionError("Reloaded scaler feature count mismatch.")
    if reloaded_scaler.n_samples_seen_ != 199407:
        raise AssertionError(
            "Reloaded scaler was not fitted on 199407 training rows."
        )

    for partition_name, reloaded_df in reloaded_partitions.items():
        original_df = partitions[partition_name]
        recalculated = reloaded_scaler.transform(
            original_df[EXPECTED_FEATURES]
        )
        if not np.allclose(
            reloaded_df[EXPECTED_FEATURES].to_numpy(dtype=float),
            recalculated,
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        ):
            raise AssertionError(
                f"Reloaded {partition_name} differs from consistent "
                "training-fitted scaling."
            )

    display(f"Reloaded total rows: {reloaded_rows:,}")
    display(f"Reloaded fraudulent cases: {reloaded_fraud:,}")
    display("Reloaded scaler feature count: 30")
    display(
        f"Reloaded scaler training rows: "
        f"{int(reloaded_scaler.n_samples_seen_):,}"
    )
    display("Reloaded consistent transformation: PASS")
    display("Reloaded class sequences: PASS")

    expected_output_files = [
        TABLES_DIR / "06_scaling_summary.csv",
        TABLES_DIR / "06_training_statistics_before_scaling.csv",
        TABLES_DIR / "06_training_statistics_after_scaling.csv",
        TABLES_DIR / "06_selected_feature_comparison.csv",
        TABLES_DIR / "06_scaling_validation_checks.csv",
        TABLES_DIR / "06_scaler_parameters.csv",
        FIGURES_DIR / "U15_Amount_Before_After_Scaling.png",
        FIGURES_DIR / "U16_Time_Before_After_Scaling.png",
        FIGURES_DIR / "U17_Feature_Scaling_Boxplots.png",
        FIGURES_DIR / "U18_Feature_Standard_Deviation_Comparison.png",
        LOG_FILE,
        SCALER_PATH,
    ]
    for path in expected_output_files:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing or empty output file: {path}"
            )

    for path in [
        SCALED_OUTPUT_DIR / "06_train_scaled.csv.gz",
        SCALED_OUTPUT_DIR / "06_validation_scaled.csv.gz",
        SCALED_OUTPUT_DIR / "06_test_scaled.csv.gz",
    ]:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing or empty scaled-data file: {path}"
            )

    display("All expected CSV, PNG, TXT and scaler files verified.")
    display("All 3 scaled-data files verified.")

    print_section("GENERATED TABLES")
    for filename in sorted(table_files):
        display(filename)
        display(filename[:-4] + ".png")

    print_section("GENERATED FIGURES")
    for filename in [
        "U15_Amount_Before_After_Scaling.png",
        "U16_Time_Before_After_Scaling.png",
        "U17_Feature_Scaling_Boxplots.png",
        "U18_Feature_Standard_Deviation_Comparison.png",
    ]:
        display(filename)

    elapsed_seconds = time.perf_counter() - start_time
    print_section("FINAL SUCCESS")
    display(f"Total execution time: {elapsed_seconds:.2f} seconds")
    display(f"Output location: {OUTPUT_DIR}")
    display(f"Scaled-data location: {SCALED_OUTPUT_DIR}")
    display(f"Scaler location: {SCALER_PATH}")
    write_completion_manifest(
        BASE_DIR,
        OUTPUT_DIR,
        "06_feature_scaling",
        TIMESTAMP,
        {"split_run": split_run.run_id},
    )
    display(
        "Script 06 completed successfully. "
        "The training-fitted StandardScaler was applied consistently "
        "to training, validation and testing predictors."
    )

    if os.name == "nt":
        os.startfile(str(OUTPUT_DIR))


# ============================================================
# 14. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except Exception:
        display("\nERROR DURING EXECUTION")
        display(traceback.format_exc())
        raise
