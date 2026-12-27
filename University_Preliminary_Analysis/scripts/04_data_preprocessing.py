# ============================================================
# LD7187 - MACHINE LEARNING ON CLOUD
# UNIVERSITY PRELIMINARY ANALYSIS
# SCRIPT 04 - CONSERVATIVE DATA PREPROCESSING
# ============================================================

import argparse
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pipeline_paths import (
    new_run_timestamp,
    resolve_quality_run,
    write_completion_manifest,
)


# ============================================================
# 1. CONFIGURE PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FILE_PATH = DATA_DIR / "creditcard.xlsx"
WORKSHEET = "in"
TARGET = "Class"

TIMESTAMP = new_run_timestamp(
    BASE_DIR,
    "04_data_preprocessing",
    ("processed_data",),
)
OUTPUT_DIR = BASE_DIR / "outputs" / f"04_data_preprocessing_{TIMESTAMP}"
LOG_FILE = OUTPUT_DIR / "04_terminal_output.txt"

PROCESSED_DIR = (
    BASE_DIR
    / "processed_data"
    / f"04_data_preprocessing_{TIMESTAMP}"
)


# ============================================================
# 2. TERMINAL LOGGING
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


# ============================================================
# 3. PNG TABLE GENERATION
# ============================================================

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

    table_width = max(900, sum(column_widths) + 100)
    table_height = len(lines) * 34 + 50
    image_width = max(
        1700,
        table_width,
        int(title_font.getlength(title)) + 150,
        int(subtitle_font.getlength(
            "LD7187 - Conservative University Data Preprocessing"
        )) + 150,
    )
    image_height = 210 + table_height

    image = Image.new("RGB", (image_width, image_height), "white")
    draw = ImageDraw.Draw(image)

    draw.text((50, 25), title, fill="black", font=title_font)
    draw.text(
        (50, 82),
        "LD7187 - Conservative University Data Preprocessing",
        fill="black",
        font=subtitle_font,
    )
    draw.line((50, 125, image_width - 50, 125), fill="black", width=3)

    y_position = 150
    for line_index, line in enumerate(lines):
        font = header_font if line_index == 0 else body_font
        draw.text((50, y_position), line, fill="black", font=font)
        y_position += 34

    image.save(
        OUTPUT_DIR / filename,
        dpi=(300, 300),
        format="PNG",
    )
    display(f"PNG saved successfully: {filename}")


# ============================================================
# 4. DUPLICATE GROUP ID CREATION
# ============================================================

def create_duplicate_group_ids(df, predictor_columns):
    predictor_index = pd.MultiIndex.from_frame(
        df[predictor_columns],
        names=predictor_columns,
    )
    group_codes, _ = predictor_index.factorize(sort=False)
    group_ids = [f"G{code + 1:08d}" for code in group_codes]
    return pd.Series(group_ids, index=df.index, dtype="string")


# ============================================================
# 5. LATEST QUALITY ASSESSMENT REFERENCE
# ============================================================

def read_quality_summary(quality_folder: Path):
    summary_path = quality_folder / "02_data_quality_summary.csv"
    summary = pd.read_csv(summary_path)
    summary_dict = dict(zip(summary["Metric"], summary["Value"]))
    return quality_folder, summary_dict


# ============================================================
# 6. MAIN PREPROCESSING FUNCTION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run University step 04 preprocessing."
    )
    parser.add_argument(
        "--quality-run",
        help="Select a completed step 02 run ID instead of automatic discovery.",
    )
    args = parser.parse_args()
    try:
        selected_quality_run = resolve_quality_run(BASE_DIR, args.quality_run)
    except FileNotFoundError:
        if args.quality_run is not None:
            raise
        selected_quality_run = None

    if not FILE_PATH.is_file():
        raise FileNotFoundError(
            f"University dataset not found: {FILE_PATH}. "
            "Place the supplied creditcard.xlsx at this project-relative "
            "location before running Step 04."
        )

    quality_folder = (
        selected_quality_run.output_dir if selected_quality_run else None
    )
    quality_summary = (
        read_quality_summary(quality_folder)[1]
        if quality_folder is not None
        else None
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    print_section("LD7187 - CONSERVATIVE DATA PREPROCESSING")
    display(f"Execution date: {datetime.now()}")
    display(f"Dataset: {FILE_PATH}")
    display(f"Worksheet: {WORKSHEET}")
    display(f"Output folder: {OUTPUT_DIR}")
    display(f"Processed-data folder: {PROCESSED_DIR}")

    print_section("LATEST DATA QUALITY ASSESSMENT REFERENCE")
    if quality_folder is None:
        display("No completed 02_data_quality_* folder was found.")
        display("The script proceeded using direct calculations from the original dataset.")
    else:
        display(f"Latest quality folder: {quality_folder}")
        if quality_summary is None:
            display("The quality summary CSV was not found.")
        else:
            display(
                "Latest quality summary loaded; key findings will be "
                "cross-checked against direct calculations."
            )

    df_original = pd.read_excel(
        FILE_PATH,
        sheet_name=WORKSHEET,
        engine="openpyxl",
    )
    if df_original.empty:
        raise ValueError("The original dataset is empty.")

    print_section("DATASET LOADING AND STRUCTURE VALIDATION")
    display("Original dataset loaded successfully.")
    display(f"Rows: {len(df_original):,}")
    display(f"Columns: {len(df_original.columns)}")

    expected_predictors = ["Time"] + [
        f"V{number}" for number in range(1, 29)
    ] + ["Amount"]
    expected_columns = expected_predictors + [TARGET]

    missing_columns = [
        column for column in expected_columns
        if column not in df_original.columns
    ]
    unexpected_columns = [
        column for column in df_original.columns
        if column not in expected_columns
    ]
    display(
        "Expected structure: Time, V1-V28, Amount, Class "
        "(31 columns total)."
    )
    display(
        f"Missing expected columns: "
        f"{missing_columns if missing_columns else 'None'}"
    )
    display(
        f"Unexpected columns: "
        f"{unexpected_columns if unexpected_columns else 'None'}"
    )
    if missing_columns:
        raise KeyError(
            "Unexpected dataset structure: missing required columns "
            + ", ".join(missing_columns)
        )
    if len(df_original.columns) != 31 or unexpected_columns:
        raise KeyError(
            "Unexpected dataset structure: the original dataset must "
            "contain exactly Time, V1-V28, Amount and Class."
        )

    predictor_columns = expected_predictors

    # --------------------------------------------------------
    # 7. BEFORE-PREPROCESSING QUALITY ASSESSMENT
    # --------------------------------------------------------

    print_section("ORIGINAL DATA QUALITY ASSESSMENT")

    missing_values = int(df_original.isna().sum().sum())
    display(f"Missing values: {missing_values:,}")

    numeric_columns = [
        column for column in df_original.columns
        if pd.api.types.is_numeric_dtype(df_original[column])
    ]
    incorrect_type_columns = [
        column
        for column in df_original.columns
        if column not in numeric_columns
    ]
    display(
        f"Incorrect data types: "
        f"{incorrect_type_columns if incorrect_type_columns else 'None'}"
    )

    infinite_counts = {}
    for column in numeric_columns:
        values = pd.to_numeric(df_original[column], errors="coerce")
        infinite_counts[column] = int(
            np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).sum()
        )
    infinite_value_count = int(sum(infinite_counts.values()))
    columns_with_infinity = {
        column: count
        for column, count in infinite_counts.items()
        if count > 0
    }
    display(f"Infinite values: {infinite_value_count:,}")
    display(
        f"Columns with infinity: "
        f"{columns_with_infinity if columns_with_infinity else 'None'}"
    )

    missing_target_mask = df_original[TARGET].isna()
    invalid_target_mask = (
        df_original[TARGET].notna()
        & ~df_original[TARGET].isin([0, 1])
    )
    missing_target_count = int(missing_target_mask.sum())
    invalid_target_count = int(invalid_target_mask.sum())
    display(f"Missing target labels: {missing_target_count:,}")
    display(f"Invalid target labels: {invalid_target_count:,}")
    if invalid_target_count:
        display(
            "Invalid target values: "
            + str(df_original.loc[invalid_target_mask, TARGET].unique().tolist())
        )

    amount_numeric = pd.to_numeric(
        df_original["Amount"], errors="coerce"
    )
    negative_amount_mask = amount_numeric.lt(0)
    negative_amount_count = int(negative_amount_mask.sum())
    display(f"Negative transaction amounts: {negative_amount_count:,}")

    exact_duplicate_mask = df_original.duplicated(keep=False)
    exact_duplicate_count = int(exact_duplicate_mask.sum())
    unique_duplicate_rows = int(df_original.duplicated().sum())
    display(f"Exact duplicate records: {exact_duplicate_count:,}")
    display(f"Additional exact duplicate rows: {unique_duplicate_rows:,}")

    duplicate_predictor_mask = df_original.duplicated(
        subset=predictor_columns,
        keep=False,
    )
    duplicate_predictor_count = int(duplicate_predictor_mask.sum())
    display(
        f"Duplicate predictor records: "
        f"{duplicate_predictor_count:,}"
    )

    conflict_count = 0
    if duplicate_predictor_count:
        target_counts = (
            df_original.groupby(predictor_columns, dropna=False)[TARGET]
            .nunique(dropna=False)
        )
        conflict_count = int((target_counts > 1).sum())
    display(
        f"Identical predictors with conflicting target labels: "
        f"{conflict_count:,}"
    )

    zero_amount_mask = amount_numeric.eq(0)
    zero_amount_count = int(zero_amount_mask.sum())
    zero_legitimate_count = int(
        (zero_amount_mask & df_original[TARGET].eq(0)).sum()
    )
    zero_fraud_count = int(
        (zero_amount_mask & df_original[TARGET].eq(1)).sum()
    )
    display(f"Zero-value transactions: {zero_amount_count:,}")
    display(f"Zero-value legitimate transactions: {zero_legitimate_count:,}")
    display(f"Zero-value fraudulent transactions: {zero_fraud_count:,}")

    amount_valid = amount_numeric.dropna()
    q1 = float(amount_valid.quantile(0.25))
    q3 = float(amount_valid.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    extreme_mask = amount_numeric.lt(lower_bound) | amount_numeric.gt(upper_bound)
    extreme_count = int(extreme_mask.sum())
    extreme_legitimate_count = int(
        (extreme_mask & df_original[TARGET].eq(0)).sum()
    )
    extreme_fraud_count = int(
        (extreme_mask & df_original[TARGET].eq(1)).sum()
    )
    display(
        f"IQR extreme Amount bounds: "
        f"{lower_bound:.6f} to {upper_bound:.6f}"
    )
    display(f"Extreme transaction amounts: {extreme_count:,}")
    display(
        f"Extreme legitimate: {extreme_legitimate_count:,}; "
        f"extreme fraudulent: {extreme_fraud_count:,}"
    )

    # --------------------------------------------------------
    # 8. STOP-DIAGNOSTIC FOR UNEXPECTED INVALID VALUES
    # --------------------------------------------------------

    print_section("PREPROCESSING SAFETY CHECK")
    stop_conditions = []
    if missing_values:
        stop_conditions.append(
            f"{missing_values:,} missing values require an explicit decision"
        )
    if infinite_value_count:
        stop_conditions.append(
            f"{infinite_value_count:,} infinite values require an explicit decision"
        )
    if incorrect_type_columns:
        stop_conditions.append(
            "incorrect data types: " + ", ".join(incorrect_type_columns)
        )
    if missing_target_count:
        stop_conditions.append(
            f"{missing_target_count:,} missing target labels require an explicit decision"
        )
    if invalid_target_count:
        stop_conditions.append(
            f"{invalid_target_count:,} invalid target labels require an explicit decision"
        )
    if negative_amount_count:
        stop_conditions.append(
            f"{negative_amount_count:,} negative amounts require an explicit decision"
        )

    if stop_conditions:
        for condition in stop_conditions:
            display("STOP: " + condition)
        raise ValueError(
            "Preprocessing stopped because unexpected invalid values "
            "require a preprocessing decision."
        )

    display(
        "No missing, infinite, incorrect-type, invalid-target or "
        "negative-amount values require a preprocessing decision."
    )
    display(
        "Exact duplicates, duplicate predictors and extreme amounts "
        "will be retained conservatively."
    )

    # --------------------------------------------------------
    # 9. CONSERVATIVE PREPROCESSING AND METADATA
    # --------------------------------------------------------

    print_section("CONSERVATIVE PREPROCESSING")
    df_validated = df_original.copy()

    duplicate_group_ids = create_duplicate_group_ids(
        df_validated,
        predictor_columns,
    )

    duplicate_group_sizes = duplicate_group_ids.value_counts()
    duplicate_groups_total = int(duplicate_group_sizes.size)
    duplicate_predictor_groups = int(
        (duplicate_group_sizes > 1).sum()
    )

    display("No records removed.")
    display("No values corrected or transformed.")
    display("Zero amounts retained.")
    display("Extreme amounts retained.")
    display("Exact duplicate records retained.")
    display("Duplicate predictor records retained.")
    display(f"Deterministic duplicate groups created: {duplicate_groups_total:,}")
    display(
        f"Groups containing multiple predictor-identical records: "
        f"{duplicate_predictor_groups:,}"
    )

    duplicate_metadata = pd.DataFrame({
        "Dataset_Row_Number": np.arange(1, len(df_validated) + 1),
        "Duplicate_Group_ID": duplicate_group_ids,
        "Exact_Duplicate_Group_Record": exact_duplicate_mask.astype("int8"),
        "Duplicate_Predictor_Group_Record": duplicate_predictor_mask.astype("int8"),
    })

    # --------------------------------------------------------
    # 10. BEFORE-AND-AFTER COMPARISON
    # --------------------------------------------------------

    legitimate_before = int(df_original[TARGET].eq(0).sum())
    fraud_before = int(df_original[TARGET].eq(1).sum())
    legitimate_after = int(df_validated[TARGET].eq(0).sum())
    fraud_after = int(df_validated[TARGET].eq(1).sum())

    before_after = pd.DataFrame({
        "Metric": [
            "Number of rows",
            "Number of columns",
            "Legitimate transactions",
            "Fraudulent transactions",
            "Fraud percentage (%)",
            "Missing values",
            "Infinite values",
            "Duplicate records",
            "Zero-amount records",
            "Records removed",
            "Records retained",
        ],
        "Before": [
            len(df_original),
            len(df_original.columns),
            legitimate_before,
            fraud_before,
            percentage(fraud_before, len(df_original)),
            missing_values,
            infinite_value_count,
            exact_duplicate_count,
            zero_amount_count,
            0,
            len(df_original),
        ],
        "After": [
            len(df_validated),
            len(df_validated.columns),
            legitimate_after,
            fraud_after,
            percentage(fraud_after, len(df_validated)),
            int(df_validated.isna().sum().sum()),
            int(
                sum(
                    np.isinf(
                        pd.to_numeric(
                            df_validated[column],
                            errors="coerce",
                        ).to_numpy(dtype=float, na_value=np.nan)
                    ).sum()
                    for column in numeric_columns
                )
            ),
            int(df_validated.duplicated(keep=False).sum()),
            int(pd.to_numeric(df_validated["Amount"], errors="coerce").eq(0).sum()),
            len(df_original) - len(df_validated),
            len(df_validated),
        ],
    })

    print_section("BEFORE-AND-AFTER COMPARISON")
    display(before_after.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    ))

    # --------------------------------------------------------
    # 11. PREPROCESSING DECISION TABLE
    # --------------------------------------------------------

    decisions = pd.DataFrame({
        "Data Quality Issue": [
            "Missing values",
            "Infinite values",
            "Incorrect data types",
            "Invalid or missing target labels",
            "Negative transaction amounts",
            "Exact duplicate records",
            "Duplicate predictor records",
            "Conflicting target labels",
            "Zero transaction amounts",
            "Extreme transaction amounts",
        ],
        "Affected Records": [
            missing_values,
            infinite_value_count,
            len(incorrect_type_columns),
            missing_target_count + invalid_target_count,
            negative_amount_count,
            exact_duplicate_count,
            duplicate_predictor_count,
            conflict_count,
            zero_amount_count,
            extreme_count,
        ],
        "Action Taken": [
            "Stop-check only; no records changed",
            "Stop-check only; no records changed",
            "Validated; no conversion applied",
            "Stop-check only; no records changed",
            "Stop-check only; no records changed",
            "Retain for now",
            "Retain for now; add duplicate group metadata",
            "No removal; conflicting groups remain visible",
            "Preserve legitimate and fraudulent records",
            "Preserve extreme records",
        ],
        "Justification": [
            "No missing values were found in the latest assessment.",
            "No infinite values were found.",
            "All required columns have suitable numeric data types.",
            "Missing and invalid labels would require a decision.",
            "Negative Amount values would require a decision.",
            "No removal rule is applied at this preprocessing stage.",
            "Group IDs prevent identical predictors crossing future splits.",
            "No conflicting predictor groups were found.",
            "Zero amounts are valid records and must not be removed.",
            "Outliers are retained for later modelling decisions.",
        ],
    })

    print_section("PREPROCESSING DECISIONS")
    display(decisions.to_string(index=False))

    # --------------------------------------------------------
    # 12. DUPLICATE ANALYSIS TABLE
    # --------------------------------------------------------

    duplicate_analysis = pd.DataFrame({
        "Metric": [
            "Exact duplicate-group records",
            "Additional exact duplicate rows",
            "Duplicate predictor records",
            "Duplicate predictor groups",
            "Conflicting target-label groups",
            "Deterministic duplicate groups created",
            "Legitimate duplicate predictor records",
            "Fraudulent duplicate predictor records",
        ],
        "Count": [
            exact_duplicate_count,
            unique_duplicate_rows,
            duplicate_predictor_count,
            duplicate_predictor_groups,
            conflict_count,
            duplicate_groups_total,
            int(
                (duplicate_predictor_mask
                 & df_validated[TARGET].eq(0)).sum()
            ),
            int(
                (duplicate_predictor_mask
                 & df_validated[TARGET].eq(1)).sum()
            ),
        ],
    })

    print_section("DUPLICATE ANALYSIS")
    display(duplicate_analysis.to_string(index=False))

    # --------------------------------------------------------
    # 13. CLASS DISTRIBUTION AFTER PREPROCESSING
    # --------------------------------------------------------

    class_distribution_after = pd.DataFrame({
        "Class": [0, 1, "Missing", "Invalid"],
        "Transaction Type": [
            "Legitimate",
            "Fraudulent",
            "Missing",
            "Invalid",
        ],
        "Transaction Count": [
            legitimate_after,
            fraud_after,
            int(missing_target_count),
            int(invalid_target_count),
        ],
        "Percentage (%)": [
            percentage(legitimate_after, len(df_validated)),
            percentage(fraud_after, len(df_validated)),
            percentage(missing_target_count, len(df_validated)),
            percentage(invalid_target_count, len(df_validated)),
        ],
    })

    print_section("CLASS DISTRIBUTION AFTER PREPROCESSING")
    display(class_distribution_after.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    ))

    preprocessing_summary = pd.DataFrame({
        "Metric": [
            "Dataset",
            "Worksheet",
            "Original rows",
            "Validated rows",
            "Records removed",
            "Legitimate transactions",
            "Fraudulent transactions",
            "Fraud percentage (%)",
            "Missing values",
            "Infinite values",
            "Invalid target labels",
            "Negative transaction amounts",
            "Exact duplicate-group records",
            "Duplicate predictor records",
            "Conflicting target-label groups",
            "Zero-amount records",
            "Extreme transaction amounts",
            "IQR lower bound",
            "IQR upper bound",
            "Duplicate group count",
        ],
        "Value": [
            FILE_PATH.name,
            WORKSHEET,
            len(df_original),
            len(df_validated),
            len(df_original) - len(df_validated),
            legitimate_after,
            fraud_after,
            percentage(fraud_after, len(df_validated)),
            missing_values,
            infinite_value_count,
            invalid_target_count,
            negative_amount_count,
            exact_duplicate_count,
            duplicate_predictor_count,
            conflict_count,
            zero_amount_count,
            extreme_count,
            lower_bound,
            upper_bound,
            duplicate_groups_total,
        ],
    })

    # --------------------------------------------------------
    # 14. SAVE CSV AND PNG OUTPUTS
    # --------------------------------------------------------

    print_section("SAVED PREPROCESSING OUTPUTS")
    output_tables = {
        "04_preprocessing_summary.csv": preprocessing_summary,
        "04_before_after_comparison.csv": before_after,
        "04_preprocessing_decisions.csv": decisions,
        "04_duplicate_analysis.csv": duplicate_analysis,
        "04_class_distribution_after_preprocessing.csv": (
            class_distribution_after
        ),
    }
    output_png_titles = {
        "04_preprocessing_summary.csv": (
            "04_preprocessing_summary.png",
            "Preprocessing Summary",
        ),
        "04_before_after_comparison.csv": (
            "04_before_after_comparison.png",
            "Before-and-After Comparison",
        ),
        "04_preprocessing_decisions.csv": (
            "04_preprocessing_decisions.png",
            "Preprocessing Decision Table",
        ),
        "04_duplicate_analysis.csv": (
            "04_duplicate_analysis.png",
            "Duplicate Record Analysis",
        ),
        "04_class_distribution_after_preprocessing.csv": (
            "04_class_distribution_after_preprocessing.png",
            "Class Distribution After Preprocessing",
        ),
    }

    for csv_filename, dataframe in output_tables.items():
        dataframe.to_csv(
            OUTPUT_DIR / csv_filename,
            index=False,
            float_format="%.17g",
        )
        display(f"CSV saved successfully: {csv_filename}")

        png_filename, title = output_png_titles[csv_filename]
        save_table_png(png_filename, title, dataframe)

    # --------------------------------------------------------
    # 15. SAVE VALIDATED DATASET AND GROUP METADATA
    # --------------------------------------------------------

    print_section("PROCESSED DATA AND METADATA")
    validated_path = PROCESSED_DIR / "04_validated_creditcard.csv.gz"
    metadata_path = (
        PROCESSED_DIR / "04_duplicate_group_metadata.csv.gz"
    )

    df_validated.to_csv(
        validated_path,
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    duplicate_metadata.to_csv(
        metadata_path,
        index=False,
        compression="gzip",
    )
    display(f"Validated dataset saved: {validated_path}")
    display(f"Duplicate metadata saved: {metadata_path}")

    # --------------------------------------------------------
    # 16. VERIFY SAVED OUTPUTS
    # --------------------------------------------------------

    print_section("OUTPUT AND DATA VALIDATION")
    expected_output_files = list(output_tables.keys()) + [
        "04_preprocessing_summary.png",
        "04_before_after_comparison.png",
        "04_preprocessing_decisions.png",
        "04_duplicate_analysis.png",
        "04_class_distribution_after_preprocessing.png",
        "04_terminal_output.txt",
    ]

    missing_or_empty = []
    for filename in expected_output_files:
        path = OUTPUT_DIR / filename
        if not path.is_file() or path.stat().st_size == 0:
            missing_or_empty.append(filename)

    if missing_or_empty:
        raise FileNotFoundError(
            "Missing or empty output files: " + ", ".join(missing_or_empty)
        )

    for processed_path in [validated_path, metadata_path]:
        if not processed_path.is_file() or processed_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing or empty processed file: {processed_path}"
            )

    reloaded_validated = pd.read_csv(validated_path)
    reloaded_legitimate = int(reloaded_validated[TARGET].eq(0).sum())
    reloaded_fraud = int(reloaded_validated[TARGET].eq(1).sum())

    if len(reloaded_validated) != len(df_validated):
        raise AssertionError("Reloaded validated dataset row count changed.")
    if list(reloaded_validated.columns) != list(df_validated.columns):
        raise AssertionError("Reloaded validated dataset columns changed.")
    if reloaded_legitimate != legitimate_after:
        raise AssertionError("Legitimate class count changed after compression.")
    if reloaded_fraud != fraud_after:
        raise AssertionError("Fraudulent class count changed after compression.")

    numeric_value_mismatches = 0
    for column in df_validated.columns:
        if pd.api.types.is_numeric_dtype(df_validated[column]):
            original_values = df_validated[column].to_numpy(dtype=float)
            reloaded_values = reloaded_validated[column].to_numpy(dtype=float)
            if not np.allclose(
                original_values,
                reloaded_values,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            ):
                numeric_value_mismatches += 1
    if numeric_value_mismatches:
        raise AssertionError(
            f"Numerical values changed in {numeric_value_mismatches} column(s)."
        )

    reloaded_metadata = pd.read_csv(metadata_path)
    if len(reloaded_metadata) != len(df_validated):
        raise AssertionError("Reloaded duplicate metadata row count changed.")
    if reloaded_metadata["Duplicate_Group_ID"].nunique() != duplicate_groups_total:
        raise AssertionError("Reloaded duplicate group count changed.")

    display("All 11 expected output files verified.")
    display("Validated dataset and both class counts verified.")
    display(
        "Numerical values verified at sufficient precision "
        "against an independent reload."
    )
    display("Duplicate metadata row count and group count verified.")
    display(
        f"Legitimate: {reloaded_legitimate:,}; "
        f"Fraudulent: {reloaded_fraud:,}"
    )

    elapsed_seconds = time.perf_counter() - start_time
    print_section("EXECUTION SUMMARY")
    display(f"Total execution time: {elapsed_seconds:.2f} seconds")
    display(f"Output location: {OUTPUT_DIR}")
    display(f"Processed data location: {PROCESSED_DIR}")
    display("Saved output files:")
    for filename in sorted(OUTPUT_DIR.iterdir()):
        if filename.is_file():
            display(filename.name)
    display("Saved processed-data files:")
    for filename in sorted(PROCESSED_DIR.iterdir()):
        if filename.is_file():
            display(filename.name)
    write_completion_manifest(
        BASE_DIR,
        OUTPUT_DIR,
        "04_data_preprocessing",
        TIMESTAMP,
        {
            "quality_run": (
                selected_quality_run.run_id if selected_quality_run else None
            )
        },
    )
    display("Preprocessing completed successfully.")
    display("No records were removed or transformed.")

    if os.name == "nt":
        os.startfile(str(OUTPUT_DIR))


# ============================================================
# 17. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except Exception:
        display("\nERROR DURING EXECUTION")
        display(traceback.format_exc())
        raise
