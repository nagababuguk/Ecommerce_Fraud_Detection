# ============================================================
# LD7187 - MACHINE LEARNING ON CLOUD
# UNIVERSITY PRELIMINARY ANALYSIS
# SCRIPT 05 - REPRODUCIBLE DATASET SPLITTING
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
from sklearn.model_selection import train_test_split
from pipeline_paths import (
    new_run_timestamp,
    resolve_preprocessing_run,
    write_completion_manifest,
)


# ============================================================
# 1. CONFIGURE PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_BASE_DIR = BASE_DIR / "processed_data"
INPUT_DIR = PROCESSED_BASE_DIR
DATASET_PATH = INPUT_DIR / "04_validated_creditcard.csv.gz"
METADATA_PATH = INPUT_DIR / "04_duplicate_group_metadata.csv.gz"

TARGET = "Class"
RANDOM_STATE = 42

TIMESTAMP = new_run_timestamp(
    BASE_DIR,
    "05_dataset_splitting",
    ("processed_data",),
)
OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / f"05_dataset_splitting_{TIMESTAMP}"
)
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
LOG_FILE = OUTPUT_DIR / "05_terminal_output.txt"

SPLIT_OUTPUT_DIR = (
    PROCESSED_BASE_DIR
    / f"05_dataset_splitting_{TIMESTAMP}"
)


# ============================================================
# 2. TERMINAL AND TABLE-IMAGE FORMATTING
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
            "LD7187 - Reproducible Dataset Splitting"
        )) + 150,
    )
    image_height = 210 + table_height

    image = Image.new("RGB", (image_width, image_height), "white")
    draw = ImageDraw.Draw(image)

    draw.text((50, 25), title, fill="black", font=title_font)
    draw.text(
        (50, 82),
        "LD7187 - Reproducible Dataset Splitting",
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
        TABLES_DIR / filename,
        dpi=(300, 300),
        format="PNG",
    )
    display(f"PNG table saved successfully: {filename}")


# ============================================================
# 3. MAIN DATASET-SPLITTING FUNCTION
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run University step 05 dataset splitting."
    )
    parser.add_argument(
        "--preprocessing-run",
        help="Select a completed step 04 run ID instead of automatic discovery.",
    )
    args = parser.parse_args()
    global INPUT_DIR, DATASET_PATH, METADATA_PATH
    preprocessing_run = resolve_preprocessing_run(
        BASE_DIR,
        args.preprocessing_run,
    )
    INPUT_DIR = preprocessing_run.artifact_dir
    DATASET_PATH = INPUT_DIR / "04_validated_creditcard.csv.gz"
    METADATA_PATH = INPUT_DIR / "04_duplicate_group_metadata.csv.gz"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    print_section("LD7187 - REPRODUCIBLE DATASET SPLITTING")
    display(f"Execution date: {datetime.now()}")
    display(f"Random seed: {RANDOM_STATE}")
    display(f"Dataset input: {DATASET_PATH}")
    display(f"Metadata input: {METADATA_PATH}")
    display(f"Output folder: {OUTPUT_DIR}")
    display(f"Processed-data folder: {SPLIT_OUTPUT_DIR}")

    # --------------------------------------------------------
    # 4. LOAD AND VALIDATE INPUT FILES
    # --------------------------------------------------------

    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"Processed dataset not found: {DATASET_PATH}")
    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

    print_section("INPUT VALIDATION")
    df = pd.read_csv(DATASET_PATH, compression="gzip")
    metadata = pd.read_csv(METADATA_PATH, compression="gzip")

    expected_predictors = ["Time"] + [
        f"V{number}" for number in range(1, 29)
    ] + ["Amount"]
    expected_columns = expected_predictors + [TARGET]

    display(f"Loaded dataset rows: {len(df):,}")
    display(f"Loaded dataset columns: {len(df.columns)}")
    display(f"Loaded metadata rows: {len(metadata):,}")
    display(f"Loaded metadata columns: {len(metadata.columns)}")

    if len(df) != 284807:
        raise AssertionError(
            f"Expected 284807 dataset rows, found {len(df):,}"
        )
    if len(metadata) != 284807:
        raise AssertionError(
            f"Expected 284807 metadata rows, found {len(metadata):,}"
        )
    if list(df.columns) != expected_columns:
        raise AssertionError(
            "Validated dataset columns do not match "
            "Time, V1-V28, Amount, Class."
        )
    if metadata.columns.tolist() != [
        "Dataset_Row_Number",
        "Duplicate_Group_ID",
        "Exact_Duplicate_Group_Record",
        "Duplicate_Predictor_Group_Record",
    ]:
        raise AssertionError(
            "Unexpected metadata structure in Script 04 output."
        )

    legitimate_count = int(df[TARGET].eq(0).sum())
    fraud_count = int(df[TARGET].eq(1).sum())
    if legitimate_count != 284315:
        raise AssertionError(
            f"Expected 284315 legitimate records, found {legitimate_count:,}"
        )
    if fraud_count != 492:
        raise AssertionError(
            f"Expected 492 fraudulent records, found {fraud_count:,}"
        )
    if int(df[TARGET].isna().sum()) != 0:
        raise AssertionError("Missing target labels found.")
    if int((~df[TARGET].isin([0, 1])).sum()) != 0:
        raise AssertionError("Invalid target labels found.")
    if int(df.isna().sum().sum()) != 0:
        raise AssertionError("Missing predictor values found.")

    numeric_columns = df.columns
    for column in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise AssertionError(f"Incorrect data type: {column}")
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(
            dtype=float,
            na_value=np.nan,
        )
        if np.isinf(values).any():
            raise AssertionError(f"Infinite values found in {column}.")

    row_numbers = metadata["Dataset_Row_Number"].to_numpy()
    if not np.array_equal(row_numbers, np.arange(1, len(df) + 1)):
        raise AssertionError(
            "Dataset_Row_Number metadata is not aligned 1-to-1 "
            "with the dataset row order."
        )
    if metadata["Duplicate_Group_ID"].isna().any():
        raise AssertionError("Missing duplicate group identifiers found.")
    if metadata["Duplicate_Group_ID"].duplicated().sum() < 0:
        raise AssertionError("Internal duplicate-ID validation failed.")

    group_ids = metadata["Duplicate_Group_ID"].astype(str)
    unique_group_count = int(group_ids.nunique())
    if unique_group_count != 283726:
        raise AssertionError(
            f"Expected 283726 unique predictor groups, "
            f"found {unique_group_count:,}"
        )
    group_sizes = group_ids.value_counts()
    duplicate_group_count = int((group_sizes > 1).sum())
    if duplicate_group_count != 773:
        raise AssertionError(
            f"Expected 773 duplicate predictor groups, "
            f"found {duplicate_group_count:,}"
        )

    display("Dataset dimensions: 284807 rows x 31 columns")
    display(
        f"Predictive features: {len(expected_predictors)} "
        f"(Time, V1-V28, Amount)"
    )
    display(f"Legitimate transactions: {legitimate_count:,}")
    display(f"Fraudulent transactions: {fraud_count:,}")
    display(f"Missing values: {int(df.isna().sum().sum())}")
    display(f"Unique predictor groups: {unique_group_count:,}")
    display(f"Duplicate predictor groups: {duplicate_group_count:,}")
    display("Input validation completed successfully.")

    # --------------------------------------------------------
    # 5. BUILD GROUP-LEVEL STRATIFICATION DATA
    # --------------------------------------------------------

    print_section("REPRODUCIBLE STRATIFIED GROUP-AWARE SPLITTING")
    display("Method: group-level train_test_split in two stages.")
    display("Stage 1: assign 15% test groups using fraud-stratified groups.")
    display(
        "Stage 2: assign 15% validation and 70% training groups "
        "using the remaining groups."
    )
    display("Identical predictor groups remain within one partition.")

    work = pd.DataFrame({
        "Original_Row_ID": metadata["Dataset_Row_Number"].astype("int64"),
        "Duplicate_Group_ID": group_ids,
        "Class": df[TARGET].astype("int64"),
    })

    group_table = work.groupby(
        "Duplicate_Group_ID",
        sort=False,
    ).agg(
        Group_Size=("Original_Row_ID", "size"),
        Legitimate_Count=("Class", lambda values: int(values.eq(0).sum())),
        Fraudulent_Count=("Class", lambda values: int(values.eq(1).sum())),
    ).reset_index()

    conflicting_groups = (
        (group_table["Legitimate_Count"] > 0)
        & (group_table["Fraudulent_Count"] > 0)
    )
    if int(conflicting_groups.sum()) != 0:
        raise AssertionError(
            "A predictor group contains conflicting target labels."
        )

    group_table["Stratum"] = np.where(
        group_table["Fraudulent_Count"] > 0,
        "Fraud",
        "Legitimate",
    )

    all_group_ids = group_table["Duplicate_Group_ID"].to_numpy()
    all_strata = group_table["Stratum"].to_numpy()

    remaining_groups, test_groups = train_test_split(
        all_group_ids,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=all_strata,
        shuffle=True,
    )

    remaining_strata = group_table.set_index(
        "Duplicate_Group_ID"
    ).loc[remaining_groups, "Stratum"].to_numpy()

    train_groups, validation_groups = train_test_split(
        remaining_groups,
        test_size=(0.15 / 0.85),
        random_state=RANDOM_STATE,
        stratify=remaining_strata,
        shuffle=True,
    )

    test_set = set(test_groups.tolist())
    validation_set = set(validation_groups.tolist())
    train_set = set(train_groups.tolist())

    if test_set & validation_set or test_set & train_set or validation_set & train_set:
        raise AssertionError("Group overlap found during partition creation.")
    if len(test_set | validation_set | train_set) != unique_group_count:
        raise AssertionError("Not all predictor groups were assigned.")

    split_lookup = pd.Series("Training", index=df.index, dtype="object")
    split_lookup.loc[
        metadata["Duplicate_Group_ID"].astype(str).isin(validation_set)
    ] = "Validation"
    split_lookup.loc[
        metadata["Duplicate_Group_ID"].astype(str).isin(test_set)
    ] = "Testing"

    split_metadata = pd.DataFrame({
        "Original_Row_ID": metadata["Dataset_Row_Number"].astype("int64"),
        "Duplicate_Group_ID": group_ids,
        "Assigned_Split": split_lookup.to_numpy(),
    })

    train_df = df.loc[split_lookup.eq("Training"), expected_columns].copy()
    validation_df = df.loc[
        split_lookup.eq("Validation"), expected_columns
    ].copy()
    test_df = df.loc[split_lookup.eq("Testing"), expected_columns].copy()

    display(
        f"Training group count: "
        f"{split_metadata.loc[split_metadata['Assigned_Split'].eq('Training'), 'Duplicate_Group_ID'].nunique():,}"
    )
    display(
        f"Validation group count: "
        f"{split_metadata.loc[split_metadata['Assigned_Split'].eq('Validation'), 'Duplicate_Group_ID'].nunique():,}"
    )
    display(
        f"Testing group count: "
        f"{split_metadata.loc[split_metadata['Assigned_Split'].eq('Testing'), 'Duplicate_Group_ID'].nunique():,}"
    )

    # --------------------------------------------------------
    # 6. STATISTICAL SPLIT SUMMARY
    # --------------------------------------------------------

    print_section("STATISTICAL SPLIT SUMMARY")
    partition_datasets = [
        ("Training", train_df, 0.70),
        ("Validation", validation_df, 0.15),
        ("Testing", test_df, 0.15),
    ]
    split_summary_rows = []
    for partition_name, partition_df, intended_fraction in partition_datasets:
        total = len(partition_df)
        legitimate = int(partition_df[TARGET].eq(0).sum())
        fraudulent = int(partition_df[TARGET].eq(1).sum())
        partition_metadata = split_metadata[
            split_metadata["Assigned_Split"].eq(partition_name)
        ]
        unique_groups = int(partition_metadata["Duplicate_Group_ID"].nunique())
        duplicate_group_rows = partition_metadata["Duplicate_Group_ID"].value_counts()
        duplicate_groups = int((duplicate_group_rows > 1).sum())

        split_summary_rows.append({
            "Dataset Partition": partition_name,
            "Total Transactions": total,
            "Legitimate Transactions": legitimate,
            "Fraudulent Transactions": fraudulent,
            "Legitimate Percentage (%)": percentage(legitimate, total),
            "Fraud Percentage (%)": percentage(fraudulent, total),
            "Actual Split Percentage (%)": percentage(total, len(df)),
            "Intended Split Percentage (%)": intended_fraction * 100.0,
            "Difference from Intended (%)": (
                percentage(total, len(df)) - intended_fraction * 100.0
            ),
            "Number of Unique Groups": unique_groups,
            "Number of Duplicate Groups": duplicate_groups,
            "Number of Predictive Features": len(expected_predictors),
        })

    split_summary = pd.DataFrame(split_summary_rows)
    display(split_summary.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}",
    ))

    class_distribution_by_split = pd.DataFrame([
        {
            "Dataset Partition": row["Dataset Partition"],
            "Class": 0,
            "Transaction Type": "Legitimate",
            "Transaction Count": int(row["Legitimate Transactions"]),
            "Percentage within Partition (%)": (
                percentage(
                    int(row["Legitimate Transactions"]),
                    int(row["Total Transactions"]),
                )
            ),
        }
        for row in split_summary.to_dict("records")
    ] + [
        {
            "Dataset Partition": row["Dataset Partition"],
            "Class": 1,
            "Transaction Type": "Fraudulent",
            "Transaction Count": int(row["Fraudulent Transactions"]),
            "Percentage within Partition (%)": (
                percentage(
                    int(row["Fraudulent Transactions"]),
                    int(row["Total Transactions"]),
                )
            ),
        }
        for row in split_summary.to_dict("records")
    ])

    # --------------------------------------------------------
    # 7. DATA LEAKAGE AND RECONCILIATION CHECKS
    # --------------------------------------------------------

    print_section("DATA LEAKAGE CHECKS")
    train_ids = set(split_metadata.loc[
        split_metadata["Assigned_Split"].eq("Training"),
        "Duplicate_Group_ID",
    ])
    validation_ids = set(split_metadata.loc[
        split_metadata["Assigned_Split"].eq("Validation"),
        "Duplicate_Group_ID",
    ])
    test_ids = set(split_metadata.loc[
        split_metadata["Assigned_Split"].eq("Testing"),
        "Duplicate_Group_ID",
    ])

    train_rows = set(split_metadata.loc[
        split_metadata["Assigned_Split"].eq("Training"),
        "Original_Row_ID",
    ])
    validation_rows = set(split_metadata.loc[
        split_metadata["Assigned_Split"].eq("Validation"),
        "Original_Row_ID",
    ])
    test_rows = set(split_metadata.loc[
        split_metadata["Assigned_Split"].eq("Testing"),
        "Original_Row_ID",
    ])

    train_validation_overlap = len(train_ids & validation_ids)
    train_test_overlap = len(train_ids & test_ids)
    validation_test_overlap = len(validation_ids & test_ids)
    identical_predictor_overlap = (
        train_validation_overlap
        + train_test_overlap
        + validation_test_overlap
    )
    original_row_overlap = (
        len(train_rows & validation_rows)
        + len(train_rows & test_rows)
        + len(validation_rows & test_rows)
    )

    all_assigned_rows = train_rows | validation_rows | test_rows
    original_rows = set(range(1, len(df) + 1))
    missing_original_records = len(original_rows - all_assigned_rows)
    unexpected_records = len(all_assigned_rows - original_rows)

    split_total = len(train_df) + len(validation_df) + len(test_df)
    split_legitimate = (
        int(train_df[TARGET].eq(0).sum())
        + int(validation_df[TARGET].eq(0).sum())
        + int(test_df[TARGET].eq(0).sum())
    )
    split_fraud = (
        int(train_df[TARGET].eq(1).sum())
        + int(validation_df[TARGET].eq(1).sum())
        + int(test_df[TARGET].eq(1).sum())
    )

    predictor_feature_columns = [
        column
        for column in train_df.columns
        if column != TARGET
    ]
    target_excluded = TARGET not in predictor_feature_columns
    group_excluded = not any(
        "Duplicate_Group" in column or "Group_ID" in column
        for column in predictor_feature_columns
    )
    row_id_excluded = not any(
        "Row_ID" in column or "Original_Row" in column
        for column in predictor_feature_columns
    )

    leakage_rows = [
        ("Training-validation group overlap", train_validation_overlap),
        ("Training-testing group overlap", train_test_overlap),
        ("Validation-testing group overlap", validation_test_overlap),
        ("Identical predictor overlap across partitions", identical_predictor_overlap),
        ("Original row identifier overlap", original_row_overlap),
        ("Missing original records", missing_original_records),
        ("Additional unexpected records", unexpected_records),
        ("Target excluded from predictive features", int(target_excluded)),
        ("Group metadata excluded from predictive features", int(group_excluded)),
        ("Row identifier excluded from predictive features", int(row_id_excluded)),
    ]
    data_leakage_checks = pd.DataFrame(
        leakage_rows,
        columns=["Check", "Count"],
    )
    display(data_leakage_checks.to_string(index=False))

    overlap_checks = [
        train_validation_overlap,
        train_test_overlap,
        validation_test_overlap,
        identical_predictor_overlap,
        original_row_overlap,
        missing_original_records,
        unexpected_records,
    ]
    if any(count != 0 for count in overlap_checks):
        raise AssertionError(
            "Data leakage or record reconciliation failure detected."
        )
    if split_total != len(df):
        raise AssertionError("Split transaction reconciliation failed.")
    if split_legitimate != legitimate_count:
        raise AssertionError("Legitimate transaction reconciliation failed.")
    if split_fraud != fraud_count:
        raise AssertionError("Fraudulent transaction reconciliation failed.")
    if not target_excluded or not group_excluded or not row_id_excluded:
        raise AssertionError(
            "Target, group metadata or row identifiers remain "
            "as predictive features."
        )

    split_reconciliation = pd.DataFrame({
        "Reconciliation Check": [
            "Original transaction total",
            "Split transaction total",
            "Original legitimate total",
            "Split legitimate total",
            "Original fraudulent total",
            "Split fraudulent total",
            "Missing original records",
            "Unexpected additional records",
            "Group overlap",
            "Original row overlap",
        ],
        "Count": [
            len(df),
            split_total,
            legitimate_count,
            split_legitimate,
            fraud_count,
            split_fraud,
            missing_original_records,
            unexpected_records,
            identical_predictor_overlap,
            original_row_overlap,
        ],
    })

    duplicate_group_distribution = []
    for partition_name, _, _ in partition_datasets:
        partition_metadata = split_metadata[
            split_metadata["Assigned_Split"].eq(partition_name)
        ]
        group_counts = partition_metadata["Duplicate_Group_ID"].value_counts()
        duplicate_group_distribution.append({
            "Dataset Partition": partition_name,
            "Unique Groups": int(partition_metadata["Duplicate_Group_ID"].nunique()),
            "Single-Record Groups": int((group_counts == 1).sum()),
            "Duplicate Predictor Groups": int((group_counts > 1).sum()),
            "Transactions in Duplicate Groups": int(
                partition_metadata["Duplicate_Group_ID"].isin(
                    group_counts[group_counts > 1].index
                ).sum()
            ),
        })
    duplicate_group_distribution_df = pd.DataFrame(
        duplicate_group_distribution
    )

    print_section("DATASET RECONCILIATION")
    display(split_reconciliation.to_string(index=False))
    display(
        "All partition leakage checks returned zero and "
        "all reconciliation totals matched."
    )

    # --------------------------------------------------------
    # 8. SAVE TABLES
    # --------------------------------------------------------

    print_section("SAVE TABLES")
    table_files = {
        "05_split_summary.csv": split_summary,
        "05_class_distribution_by_split.csv": class_distribution_by_split,
        "05_data_leakage_checks.csv": data_leakage_checks,
        "05_split_reconciliation.csv": split_reconciliation,
        "05_duplicate_group_distribution.csv": duplicate_group_distribution_df,
    }
    table_titles = {
        "05_split_summary.csv": "Dataset Split Summary",
        "05_class_distribution_by_split.csv": (
            "Class Distribution by Split"
        ),
        "05_data_leakage_checks.csv": "Data Leakage Checks",
        "05_split_reconciliation.csv": "Dataset Split Reconciliation",
        "05_duplicate_group_distribution.csv": (
            "Duplicate Group Distribution"
        ),
    }

    for filename, dataframe in table_files.items():
        dataframe.to_csv(
            TABLES_DIR / filename,
            index=False,
            float_format="%.17g",
        )
        display(f"CSV table saved successfully: {filename}")
        png_name = filename[:-4] + ".png"
        save_table_png(png_name, table_titles[filename], dataframe)

    # --------------------------------------------------------
    # 9. CREATE AND SAVE FIGURES
    # --------------------------------------------------------

    print_section("CREATE ACADEMIC FIGURES")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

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
    legitimate_color = "#1f77b4"
    fraud_color = "#d95f02"
    original_fraud_percentage = percentage(fraud_count, len(df))

    figure, axis = plt.subplots(figsize=(11, 6))
    partition_order = ["Training", "Validation", "Testing"]
    split_counts = [
        int(split_summary.loc[
            split_summary["Dataset Partition"].eq(name),
            "Total Transactions",
        ].iloc[0])
        for name in partition_order
    ]
    bars = axis.bar(partition_order, split_counts, color=[
        legitimate_color,
        "#4c78a8",
        "#72a2c0",
    ])
    axis.set_title("U11 - Dataset Split Distribution")
    axis.set_xlabel("Dataset partition")
    axis.set_ylabel("Number of transactions")
    axis.margins(y=0.12)
    for bar, count in zip(bars, split_counts):
        pct = percentage(count, len(df))
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U11_Dataset_Split_Distribution.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U11_Dataset_Split_Distribution.png")

    figure, axis = plt.subplots(figsize=(11, 6))
    x = np.arange(len(partition_order))
    width = 0.36
    legitimate_counts = [
        int(split_summary.loc[
            split_summary["Dataset Partition"].eq(name),
            "Legitimate Transactions",
        ].iloc[0])
        for name in partition_order
    ]
    fraud_counts = [
        int(split_summary.loc[
            split_summary["Dataset Partition"].eq(name),
            "Fraudulent Transactions",
        ].iloc[0])
        for name in partition_order
    ]
    legitimate_bars = axis.bar(
        x - width / 2,
        legitimate_counts,
        width,
        color=legitimate_color,
        label="Legitimate",
    )
    fraud_bars = axis.bar(
        x + width / 2,
        fraud_counts,
        width,
        color=fraud_color,
        label="Fraudulent",
    )
    axis.set_title("U12 - Legitimate and Fraudulent Counts by Dataset Split")
    axis.set_xlabel("Dataset partition")
    axis.set_ylabel("Number of transactions")
    axis.set_xticks(x)
    axis.set_xticklabels(partition_order)
    axis.legend()
    axis.margins(y=0.12)
    for bars in [legitimate_bars, fraud_bars]:
        for bar in bars:
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(bar.get_height()):,}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U12_Class_Distribution_By_Split.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U12_Class_Distribution_By_Split.png")

    figure, axis = plt.subplots(figsize=(11, 6))
    fraud_percentages = [
        float(split_summary.loc[
            split_summary["Dataset Partition"].eq(name),
            "Fraud Percentage (%)",
        ].iloc[0])
        for name in partition_order
    ]
    bars = axis.bar(
        partition_order,
        fraud_percentages,
        color=fraud_color,
    )
    axis.axhline(
        original_fraud_percentage,
        color="#4d4d4d",
        linestyle="--",
        linewidth=2,
        label=f"Original fraud prevalence ({original_fraud_percentage:.4f}%)",
    )
    axis.set_title("U13 - Fraud Percentage by Dataset Split")
    axis.set_xlabel("Dataset partition")
    axis.set_ylabel("Fraud percentage (%)")
    axis.legend()
    axis.margins(y=0.15)
    for bar, percentage_value in zip(bars, fraud_percentages):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{percentage_value:.4f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U13_Fraud_Percentage_By_Split.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U13_Fraud_Percentage_By_Split.png")

    figure, axis = plt.subplots(figsize=(11, 6))
    bars = axis.bar(partition_order, fraud_counts, color=fraud_color)
    axis.set_title("U14 - Fraudulent Transaction Count by Dataset Split")
    axis.set_xlabel("Dataset partition")
    axis.set_ylabel("Fraudulent transaction count")
    axis.margins(y=0.12)
    for bar, count in zip(bars, fraud_counts):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / "U14_Fraudulent_Transaction_Count_By_Split.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    display("Graph saved successfully: U14_Fraudulent_Transaction_Count_By_Split.png")

    # --------------------------------------------------------
    # 10. SAVE PARTITION DATASETS AND METADATA
    # --------------------------------------------------------

    print_section("SAVE DATASET PARTITIONS")
    train_df.to_csv(
        SPLIT_OUTPUT_DIR / "05_train.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    validation_df.to_csv(
        SPLIT_OUTPUT_DIR / "05_validation.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    test_df.to_csv(
        SPLIT_OUTPUT_DIR / "05_test.csv.gz",
        index=False,
        compression="gzip",
        float_format="%.17g",
    )
    split_metadata.to_csv(
        SPLIT_OUTPUT_DIR / "05_split_metadata.csv.gz",
        index=False,
        compression="gzip",
    )
    display("Saved 05_train.csv.gz")
    display("Saved 05_validation.csv.gz")
    display("Saved 05_test.csv.gz")
    display("Saved 05_split_metadata.csv.gz")

    # --------------------------------------------------------
    # 11. RELOAD AND FINAL INDEPENDENT VALIDATION
    # --------------------------------------------------------

    print_section("FINAL INDEPENDENT VALIDATION")
    reloaded_train = pd.read_csv(
        SPLIT_OUTPUT_DIR / "05_train.csv.gz",
        compression="gzip",
    )
    reloaded_validation = pd.read_csv(
        SPLIT_OUTPUT_DIR / "05_validation.csv.gz",
        compression="gzip",
    )
    reloaded_test = pd.read_csv(
        SPLIT_OUTPUT_DIR / "05_test.csv.gz",
        compression="gzip",
    )
    reloaded_metadata = pd.read_csv(
        SPLIT_OUTPUT_DIR / "05_split_metadata.csv.gz",
        compression="gzip",
    )

    reloaded_partitions = {
        "Training": reloaded_train,
        "Validation": reloaded_validation,
        "Testing": reloaded_test,
    }
    reloaded_rows = 0
    reloaded_legitimate = 0
    reloaded_fraud = 0
    reloaded_ids = set()
    reloaded_row_ids = set()

    for partition_name, reloaded_df in reloaded_partitions.items():
        if list(reloaded_df.columns) != expected_columns:
            raise AssertionError(
                f"Incorrect reloaded columns in {partition_name}."
            )
        if len(reloaded_df) == 0:
            raise AssertionError(
                f"Reloaded {partition_name} partition is empty."
            )
        reloaded_rows += len(reloaded_df)
        reloaded_legitimate += int(reloaded_df[TARGET].eq(0).sum())
        reloaded_fraud += int(reloaded_df[TARGET].eq(1).sum())

    if reloaded_rows != len(df):
        raise AssertionError("Reloaded split row count mismatch.")
    if reloaded_legitimate != legitimate_count:
        raise AssertionError("Reloaded legitimate count mismatch.")
    if reloaded_fraud != fraud_count:
        raise AssertionError("Reloaded fraudulent count mismatch.")

    if len(reloaded_metadata) != len(df):
        raise AssertionError("Reloaded split metadata row count mismatch.")
    if set(reloaded_metadata["Assigned_Split"]) != {
        "Training",
        "Validation",
        "Testing",
    }:
        raise AssertionError("Unexpected assigned split values.")
    if reloaded_metadata["Original_Row_ID"].duplicated().any():
        raise AssertionError("Duplicate original row identifiers in metadata.")
    if not np.array_equal(
        reloaded_metadata["Original_Row_ID"].to_numpy(),
        np.arange(1, len(df) + 1),
    ):
        raise AssertionError("Reloaded metadata row alignment mismatch.")

    reloaded_train_rows = set(reloaded_metadata.loc[
        reloaded_metadata["Assigned_Split"].eq("Training"),
        "Original_Row_ID",
    ])
    reloaded_validation_rows = set(reloaded_metadata.loc[
        reloaded_metadata["Assigned_Split"].eq("Validation"),
        "Original_Row_ID",
    ])
    reloaded_test_rows = set(reloaded_metadata.loc[
        reloaded_metadata["Assigned_Split"].eq("Testing"),
        "Original_Row_ID",
    ])
    if reloaded_train_rows & reloaded_validation_rows:
        raise AssertionError("Reloaded train-validation row overlap.")
    if reloaded_train_rows & reloaded_test_rows:
        raise AssertionError("Reloaded train-testing row overlap.")
    if reloaded_validation_rows & reloaded_test_rows:
        raise AssertionError("Reloaded validation-testing row overlap.")

    reloaded_train_groups = set(reloaded_metadata.loc[
        reloaded_metadata["Assigned_Split"].eq("Training"),
        "Duplicate_Group_ID",
    ])
    reloaded_validation_groups = set(reloaded_metadata.loc[
        reloaded_metadata["Assigned_Split"].eq("Validation"),
        "Duplicate_Group_ID",
    ])
    reloaded_test_groups = set(reloaded_metadata.loc[
        reloaded_metadata["Assigned_Split"].eq("Testing"),
        "Duplicate_Group_ID",
    ])
    if reloaded_train_groups & reloaded_validation_groups:
        raise AssertionError("Reloaded train-validation group overlap.")
    if reloaded_train_groups & reloaded_test_groups:
        raise AssertionError("Reloaded train-testing group overlap.")
    if reloaded_validation_groups & reloaded_test_groups:
        raise AssertionError("Reloaded validation-testing group overlap.")

    numerical_mismatch = False
    source_by_original_id = df.copy()
    source_by_original_id["Original_Row_ID"] = np.arange(1, len(df) + 1)
    for partition_name, reloaded_df in reloaded_partitions.items():
        partition_original_ids = reloaded_metadata.loc[
            reloaded_metadata["Assigned_Split"].eq(partition_name),
            "Original_Row_ID",
        ].to_numpy()
        source_partition = source_by_original_id.set_index(
            "Original_Row_ID"
        ).loc[partition_original_ids, expected_columns].reset_index(
            drop=True
        )
        reloaded_reset = reloaded_df.reset_index(drop=True)
        if len(source_partition) != len(reloaded_reset):
            raise AssertionError(
                f"Numerical integrity row mismatch in {partition_name}."
            )
        for column in expected_columns:
            if pd.api.types.is_numeric_dtype(source_partition[column]):
                if not np.allclose(
                    source_partition[column].to_numpy(dtype=float),
                    reloaded_reset[column].to_numpy(dtype=float),
                    rtol=1e-12,
                    atol=1e-12,
                    equal_nan=True,
                ):
                    numerical_mismatch = True
    if numerical_mismatch:
        raise AssertionError("Numerical values changed after saving/reloading.")

    expected_output_files = [
        TABLES_DIR / "05_split_summary.csv",
        TABLES_DIR / "05_split_summary.png",
        TABLES_DIR / "05_class_distribution_by_split.csv",
        TABLES_DIR / "05_class_distribution_by_split.png",
        TABLES_DIR / "05_data_leakage_checks.csv",
        TABLES_DIR / "05_data_leakage_checks.png",
        TABLES_DIR / "05_split_reconciliation.csv",
        TABLES_DIR / "05_split_reconciliation.png",
        TABLES_DIR / "05_duplicate_group_distribution.csv",
        TABLES_DIR / "05_duplicate_group_distribution.png",
        FIGURES_DIR / "U11_Dataset_Split_Distribution.png",
        FIGURES_DIR / "U12_Class_Distribution_By_Split.png",
        FIGURES_DIR / "U13_Fraud_Percentage_By_Split.png",
        FIGURES_DIR / "U14_Fraudulent_Transaction_Count_By_Split.png",
        LOG_FILE,
    ]
    for path in expected_output_files:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing or empty output file: {path}"
            )

    expected_partition_files = [
        SPLIT_OUTPUT_DIR / "05_train.csv.gz",
        SPLIT_OUTPUT_DIR / "05_validation.csv.gz",
        SPLIT_OUTPUT_DIR / "05_test.csv.gz",
        SPLIT_OUTPUT_DIR / "05_split_metadata.csv.gz",
    ]
    for path in expected_partition_files:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Missing or empty processed-data file: {path}"
            )

    display(
        f"Reloaded row total: {reloaded_rows:,}; "
        f"legitimate: {reloaded_legitimate:,}; "
        f"fraudulent: {reloaded_fraud:,}"
    )
    display("Reloaded numerical data integrity verified.")
    display("Reloaded zero group overlap verified.")
    display("Reloaded zero row overlap verified.")
    display("All 15 output files verified as present and non-empty.")
    display("All 4 processed-data files verified as present and non-empty.")

    print_section("GENERATED TABLES")
    for filename in sorted(table_files):
        display(filename)
        display(filename[:-4] + ".png")

    print_section("GENERATED FIGURES")
    for filename in [
        "U11_Dataset_Split_Distribution.png",
        "U12_Class_Distribution_By_Split.png",
        "U13_Fraud_Percentage_By_Split.png",
        "U14_Fraudulent_Transaction_Count_By_Split.png",
    ]:
        display(filename)

    elapsed_seconds = time.perf_counter() - start_time
    print_section("FINAL SUCCESS")
    display(f"Random seed: {RANDOM_STATE}")
    display(f"Total execution time: {elapsed_seconds:.2f} seconds")
    display(f"Output location: {OUTPUT_DIR}")
    display(f"Processed-data location: {SPLIT_OUTPUT_DIR}")
    write_completion_manifest(
        BASE_DIR,
        OUTPUT_DIR,
        "05_dataset_splitting",
        TIMESTAMP,
        {"preprocessing_run": preprocessing_run.run_id},
    )
    display(
        "Script 05 completed successfully. "
        "Training, validation and testing partitions are ready "
        "with no detected group or row leakage."
    )

    if os.name == "nt":
        os.startfile(str(OUTPUT_DIR))


# ============================================================
# 12. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except Exception:
        display("\nERROR DURING EXECUTION")
        display(traceback.format_exc())
        raise
