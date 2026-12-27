# ============================================================
# LD7187 - MACHINE LEARNING ON CLOUD
# UNIVERSITY PRELIMINARY ANALYSIS
# SCRIPT 02 - DATA QUALITY ASSESSMENT
# ============================================================

import os
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# 1. CONFIGURE PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FILE_PATH = DATA_DIR / "creditcard.xlsx"
WORKSHEET = "in"
TARGET = "Class"

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = BASE_DIR / "outputs" / f"02_data_quality_{TIMESTAMP}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUTPUT_DIR / "02_terminal_output.txt"


# ============================================================
# 2. AUTOMATIC TERMINAL OUTPUT SAVING
# ============================================================

def display(text=""):
    print(text, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(str(text) + "\n")


# ============================================================
# 3. PNG FORMATTING AND RESULT IMAGE GENERATION
# ============================================================

def get_font(size):
    for font_name in ["consola.ttf", "cour.ttf", "DejaVuSansMono.ttf"]:
        try:
            return ImageFont.truetype(font_name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def format_table(dataframe):
    return dataframe.to_string(
        index=False,
        max_rows=None,
        max_cols=None,
        justify="left",
        float_format=lambda value: f"{value:.6f}",
    )


def save_png(filename, title, subtitle, dataframe):
    title_font = get_font(38)
    subtitle_font = get_font(22)
    header_font = get_font(24)
    body_font = get_font(21)

    table_text = format_table(dataframe)
    lines = table_text.splitlines()
    if not lines:
        lines = ["No data available"]

    cell_padding = 20
    line_height = 34
    column_widths = []
    for line in lines:
        parts = line.split()
        while len(column_widths) < len(parts):
            column_widths.append(0)
        for index, part in enumerate(parts):
            column_widths[index] = max(
                column_widths[index],
                int(body_font.getlength(part)) + cell_padding,
            )

    table_width = max(800, sum(column_widths) + 100)
    table_height = len(lines) * line_height + 40
    image_width = max(
        1600,
        table_width,
        int(title_font.getlength(title)) + 150,
        int(subtitle_font.getlength(subtitle)) + 150,
    )
    image_height = 190 + table_height

    image = Image.new("RGB", (image_width, image_height), "white")
    draw = ImageDraw.Draw(image)

    draw.text((50, 25), title, fill="black", font=title_font)
    draw.text((50, 82), subtitle, fill="black", font=subtitle_font)
    draw.line((50, 125, image_width - 50, 125), fill="black", width=3)

    y_position = 150
    for line_index, line in enumerate(lines):
        font = header_font if line_index == 0 else body_font
        draw.text((50, y_position), line, fill="black", font=font)
        y_position += line_height

    image.save(OUTPUT_DIR / filename, dpi=(300, 300))
    display(f"PNG saved successfully: {filename}")


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def percentage(count, total):
    return (count / total * 100.0) if total else 0.0


def print_section(title):
    display("\n" + "=" * 70)
    display(title)
    display("=" * 70)


def target_type_label(value):
    if pd.isna(value):
        return "Missing"
    if value == 0:
        return "Legitimate"
    if value == 1:
        return "Fraudulent"
    return "Invalid"


# ============================================================
# 5. MAIN DATA QUALITY ASSESSMENT
# ============================================================

def main():
    print_section("LD7187 - DATA QUALITY ASSESSMENT")
    display(f"Execution date: {datetime.now()}")
    display(f"Dataset: {FILE_PATH}")
    display(f"Worksheet: {WORKSHEET}")
    display(f"Output folder: {OUTPUT_DIR}")

    if not FILE_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {FILE_PATH}")

    df = pd.read_excel(FILE_PATH, sheet_name=WORKSHEET, engine="openpyxl")
    if df.empty:
        raise ValueError("The dataset is empty.")
    if TARGET not in df.columns:
        raise KeyError(f"Target variable '{TARGET}' was not found.")

    total_rows = len(df)
    total_columns = len(df.columns)

    # --------------------------------------------------------
    # 6. DATASET DIMENSIONS
    # --------------------------------------------------------

    print_section("DATASET DIMENSIONS")
    display(f"Total records: {total_rows:,}")
    display(f"Total columns: {total_columns}")
    display(f"Predictor columns: {total_columns - 1}")
    display(f"Total data cells: {df.size:,}")

    # --------------------------------------------------------
    # 7. MISSING VALUES BY COLUMN AND PERCENTAGE
    # --------------------------------------------------------

    print_section("MISSING VALUES BY COLUMN")
    missing_counts = df.isna().sum()
    missing_values = pd.DataFrame({
        "Column": missing_counts.index,
        "Missing Values": missing_counts.values,
        "Missing Percentage (%)": [
            percentage(int(count), total_rows)
            for count in missing_counts.values
        ],
    })
    display(missing_values.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    display(f"Total missing values: {int(missing_counts.sum()):,}")
    missing_values.to_csv(OUTPUT_DIR / "02_missing_values.csv", index=False)
    save_png(
        "02_missing_values.png",
        "Missing Values by Column",
        "LD7187 - University Data Quality Assessment",
        missing_values,
    )

    # --------------------------------------------------------
    # 8. DUPLICATE RECORDS AND DUPLICATE-GROUP RECORDS
    # --------------------------------------------------------

    print_section("DUPLICATE RECORD ASSESSMENT")
    duplicate_mask = df.duplicated(keep=False)
    duplicate_count = int(duplicate_mask.sum())
    display(f"All records belonging to duplicate groups: {duplicate_count:,}")
    display(f"Duplicate percentage: {percentage(duplicate_count, total_rows):.6f}%")

    duplicate_records = df.loc[duplicate_mask].copy()
    if not duplicate_records.empty:
        duplicate_records.insert(0, "Dataset Row Number", np.flatnonzero(duplicate_mask) + 2)
        display(duplicate_records.to_string(index=False, max_rows=100))
        if len(duplicate_records) > 100:
            display(f"... displaying first 100 of {len(duplicate_records):,} duplicate-group records")

    duplicates_by_class = []
    for label, name in [(0, "Legitimate"), (1, "Fraudulent")]:
        count = int((duplicate_mask & df[TARGET].eq(label)).sum())
        duplicates_by_class.append({
            "Class": label,
            "Transaction Type": name,
            "Duplicate Records": count,
            "Percentage of Dataset (%)": percentage(count, total_rows),
        })

    missing_duplicate_count = int((duplicate_mask & df[TARGET].isna()).sum())
    duplicates_by_class.append({
        "Class": "Missing",
        "Transaction Type": "Missing",
        "Duplicate Records": missing_duplicate_count,
        "Percentage of Dataset (%)": percentage(missing_duplicate_count, total_rows),
    })

    numeric_target = pd.to_numeric(df[TARGET], errors="coerce")
    invalid_duplicate_mask = duplicate_mask & df[TARGET].notna() & ~numeric_target.isin([0, 1])
    invalid_duplicate_count = int(invalid_duplicate_mask.sum())
    duplicates_by_class.append({
        "Class": "Invalid",
        "Transaction Type": "Invalid",
        "Duplicate Records": invalid_duplicate_count,
        "Percentage of Dataset (%)": percentage(invalid_duplicate_count, total_rows),
    })

    duplicates_by_class_df = pd.DataFrame(duplicates_by_class)
    duplicates_by_class_text = duplicates_by_class_df.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    )
    display("\nDuplicate records by transaction class:")
    display(duplicates_by_class_text)
    duplicates_by_class_df.to_csv(
        OUTPUT_DIR / "02_duplicates_by_class.csv", index=False
    )
    save_png(
        "02_duplicates_by_class.png",
        "Duplicate Records by Transaction Class",
        "All records belonging to duplicate groups",
        duplicates_by_class_df,
    )

    # --------------------------------------------------------
    # 9. IDENTICAL PREDICTORS WITH CONFLICTING TARGET LABELS
    # --------------------------------------------------------

    print_section("IDENTICAL PREDICTORS WITH CONFLICTING TARGETS")
    predictor_columns = [column for column in df.columns if column != TARGET]
    conflict_count = 0
    conflict_rows = []
    if predictor_columns:
        predictors = df[predictor_columns]
        labels_by_predictors = df.assign(_Predictor_Group=0).groupby(
            predictor_columns, dropna=False
        )[TARGET].nunique(dropna=False)
        conflicting_groups = labels_by_predictors[labels_by_predictors > 1]
        conflict_count = int(conflicting_groups.shape[0])
        display(f"Conflicting predictor groups: {conflict_count:,}")
        if conflict_count:
            for key in conflicting_groups.index[:100]:
                if len(predictor_columns) == 1:
                    mask = df[predictor_columns[0]].eq(key)
                else:
                    mask = pd.Series(True, index=df.index)
                    for column, value in zip(predictor_columns, key):
                        mask &= df[column].eq(value)
                records = df.loc[mask, [TARGET]].copy()
                record_summary = {
                    "Conflict Group": len(conflict_rows) + 1,
                    "Matching Records": int(mask.sum()),
                    "Distinct Target Labels": int(records[TARGET].nunique(dropna=False)),
                }
                conflict_rows.append(record_summary)
    if conflict_count == 0:
        display("No predictor groups with conflicting target labels were found.")
    elif conflict_rows:
        conflict_df = pd.DataFrame(conflict_rows)
        display(conflict_df.to_string(index=False))

    # --------------------------------------------------------
    # 10. INVALID AND MISSING TARGET LABELS
    # --------------------------------------------------------

    print_section("TARGET LABEL VALIDITY")
    missing_target_count = int(df[TARGET].isna().sum())
    valid_mask = df[TARGET].isin([0, 1])
    invalid_target_mask = df[TARGET].notna() & ~valid_mask
    invalid_target_count = int(invalid_target_mask.sum())
    display(f"Missing target labels: {missing_target_count:,}")
    display(f"Invalid target labels: {invalid_target_count:,}")
    if invalid_target_count:
        invalid_values = df.loc[invalid_target_mask, TARGET].value_counts(dropna=False)
        display("Invalid target value counts:")
        display(invalid_values.to_string())

    # --------------------------------------------------------
    # 11. NEGATIVE AND ZERO AMOUNT ASSESSMENT
    # --------------------------------------------------------

    print_section("TRANSACTION AMOUNT QUALITY")
    if "Amount" not in df.columns:
        raise KeyError("Amount column was not found.")
    if "Time" not in df.columns:
        raise KeyError("Time column was not found.")

    amount_numeric = pd.to_numeric(df["Amount"], errors="coerce")
    negative_amount_count = int((amount_numeric < 0).sum())
    zero_amount_mask = amount_numeric.eq(0)
    zero_amount_count = int(zero_amount_mask.sum())
    display(f"Negative transaction amounts: {negative_amount_count:,}")
    display(f"Zero-value transactions: {zero_amount_count:,}")

    zero_by_class = []
    for label, name in [(0, "Legitimate"), (1, "Fraudulent")]:
        count = int((zero_amount_mask & df[TARGET].eq(label)).sum())
        zero_by_class.append({
            "Class": label,
            "Transaction Type": name,
            "Zero Amount Count": count,
            "Percentage of Zero-Amount Transactions (%)": percentage(
                count, zero_amount_count
            ),
        })
    zero_by_class.append({
        "Class": "Other/Missing",
        "Transaction Type": "Other/Missing",
        "Zero Amount Count": int(
            (zero_amount_mask & ~df[TARGET].isin([0, 1])).sum()
        ),
        "Percentage of Zero-Amount Transactions (%)": percentage(
            int((zero_amount_mask & ~df[TARGET].isin([0, 1])).sum()),
            zero_amount_count,
        ),
    })
    zero_by_class_df = pd.DataFrame(zero_by_class)
    display("\nZero-value transactions by class:")
    display(zero_by_class_df.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    zero_by_class_df.to_csv(
        OUTPUT_DIR / "02_zero_amount_by_class.csv", index=False
    )
    save_png(
        "02_zero_amount_by_class.png",
        "Zero-Value Transactions by Class",
        "All zero Amount values",
        zero_by_class_df,
    )

    # --------------------------------------------------------
    # 12. NEGATIVE TIME VALUES
    # --------------------------------------------------------

    print_section("NEGATIVE TIME VALUES")
    time_numeric = pd.to_numeric(df["Time"], errors="coerce")
    negative_time_count = int((time_numeric < 0).sum())
    display(f"Negative Time values: {negative_time_count:,}")

    # --------------------------------------------------------
    # 13. INFINITE NUMERICAL VALUES
    # --------------------------------------------------------

    print_section("INFINITE NUMERICAL VALUES")
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    infinite_rows = []
    for column in numeric_columns:
        values = pd.to_numeric(df[column], errors="coerce")
        count = int(np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).sum())
        infinite_rows.append({
            "Column": column,
            "Infinite Value Count": count,
            "Percentage (%)": percentage(count, total_rows),
        })
    infinite_df = pd.DataFrame(infinite_rows)
    display(infinite_df.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    infinite_df.to_csv(
        OUTPUT_DIR / "02_infinite_values.csv", index=False
    )
    save_png(
        "02_infinite_values.png",
        "Infinite Numerical Values",
        "Positive and negative infinity are counted",
        infinite_df,
    )

    # --------------------------------------------------------
    # 14. CONSTANT COLUMNS
    # --------------------------------------------------------

    print_section("CONSTANT COLUMNS")
    constant_columns = []
    for column in df.columns:
        non_null_count = int(df[column].count())
        unique_count = int(df[column].nunique(dropna=True))
        if non_null_count > 0 and unique_count == 1:
            constant_columns.append(column)
        elif non_null_count == 0:
            constant_columns.append(column)
    display(f"Constant columns: {len(constant_columns)}")
    if constant_columns:
        display("\n".join(constant_columns))
    else:
        display("No constant columns found.")

    # --------------------------------------------------------
    # 15. AMOUNT DESCRIPTIVE STATISTICS BY CLASS
    # --------------------------------------------------------

    print_section("TRANSACTION AMOUNT STATISTICS BY CLASS")
    amount_statistics = []
    for label, name in [(0, "Legitimate"), (1, "Fraudulent"), ("Other", "Other/Missing")]:
        if label == "Other":
            values = amount_numeric[df[TARGET].isna() | ~df[TARGET].isin([0, 1])].dropna()
        else:
            values = amount_numeric[df[TARGET].eq(label)].dropna()
        if len(values):
            amount_statistics.append({
                "Class": label,
                "Transaction Type": name,
                "Count": int(len(values)),
                "Mean": float(values.mean()),
                "Standard Deviation": float(values.std()),
                "Minimum": float(values.min()),
                "25th Percentile": float(values.quantile(0.25)),
                "Median": float(values.median()),
                "75th Percentile": float(values.quantile(0.75)),
                "Maximum": float(values.max()),
            })
        else:
            amount_statistics.append({
                "Class": label,
                "Transaction Type": name,
                "Count": 0,
                "Mean": np.nan,
                "Standard Deviation": np.nan,
                "Minimum": np.nan,
                "25th Percentile": np.nan,
                "Median": np.nan,
                "75th Percentile": np.nan,
                "Maximum": np.nan,
            })

    amount_statistics_df = pd.DataFrame(amount_statistics)
    display(amount_statistics_df.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    amount_statistics_df.to_csv(
        OUTPUT_DIR / "02_amount_statistics_by_class.csv", index=False
    )
    save_png(
        "02_amount_statistics_by_class.png",
        "Transaction Amount Statistics by Class",
        "Descriptive statistics for Amount",
        amount_statistics_df,
    )

    # --------------------------------------------------------
    # 16. POTENTIAL AMOUNT OUTLIERS USING IQR
    # --------------------------------------------------------

    print_section("POTENTIAL AMOUNT OUTLIERS USING IQR")
    valid_amount = amount_numeric.dropna()
    q1 = float(valid_amount.quantile(0.25))
    q3 = float(valid_amount.quantile(0.75))
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    display(f"Q1: {q1:.6f}")
    display(f"Q3: {q3:.6f}")
    display(f"IQR: {iqr:.6f}")
    display(f"Lower bound: {lower_bound:.6f}")
    display(f"Upper bound: {upper_bound:.6f}")

    outlier_mask = amount_numeric.lt(lower_bound) | amount_numeric.gt(upper_bound)
    outliers_by_class = []
    for label, name in [(0, "Legitimate"), (1, "Fraudulent"), ("Other", "Other/Missing")]:
        if label == "Other":
            class_mask = df[TARGET].isna() | ~df[TARGET].isin([0, 1])
        else:
            class_mask = df[TARGET].eq(label)
        class_count = int(class_mask.sum())
        outlier_count = int((outlier_mask & class_mask).sum())
        outliers_by_class.append({
            "Class": label,
            "Transaction Type": name,
            "Transaction Count": class_count,
            "Outlier Count": outlier_count,
            "Outlier Percentage (%)": percentage(outlier_count, class_count),
        })

    outliers_by_class_df = pd.DataFrame(outliers_by_class)
    display(outliers_by_class_df.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    outliers_by_class_df.to_csv(
        OUTPUT_DIR / "02_outliers_by_class.csv", index=False
    )
    save_png(
        "02_outliers_by_class.png",
        "Potential Amount Outliers by Class",
        f"IQR bounds: {lower_bound:.6f} to {upper_bound:.6f}",
        outliers_by_class_df,
    )

    # --------------------------------------------------------
    # 17. OVERALL DATA QUALITY SUMMARY
    # --------------------------------------------------------

    print_section("OVERALL DATA QUALITY SUMMARY")
    quality_summary = pd.DataFrame({
        "Metric": [
            "Total Records",
            "Total Columns",
            "Predictor Columns",
            "Total Missing Values",
            "Duplicate-Group Records",
            "Duplicate-Group Percentage",
            "Conflicting-Predictor Groups",
            "Missing Target Labels",
            "Invalid Target Labels",
            "Negative Transaction Amounts",
            "Zero-Value Transactions",
            "Negative Time Values",
            "Columns Containing Infinite Values",
            "Constant Columns",
            "Potential Amount Outliers",
            "IQR Lower Bound",
            "IQR Upper Bound",
        ],
        "Value": [
            f"{total_rows:,}",
            f"{total_columns}",
            f"{total_columns - 1}",
            f"{int(missing_counts.sum()):,}",
            f"{duplicate_count:,}",
            f"{percentage(duplicate_count, total_rows):.6f}%",
            f"{conflict_count:,}",
            f"{missing_target_count:,}",
            f"{invalid_target_count:,}",
            f"{negative_amount_count:,}",
            f"{zero_amount_count:,}",
            f"{negative_time_count:,}",
            f"{int((infinite_df['Infinite Value Count'] > 0).sum())}",
            f"{len(constant_columns):,}",
            f"{int(outlier_mask.sum()):,}",
            f"{lower_bound:.6f}",
            f"{upper_bound:.6f}",
        ],
    })
    display(quality_summary.to_string(index=False))
    quality_summary.to_csv(
        OUTPUT_DIR / "02_data_quality_summary.csv", index=False
    )
    save_png(
        "02_data_quality_summary.png",
        "Overall Data Quality Summary",
        "LD7187 - University Data Quality Assessment",
        quality_summary,
    )

    # --------------------------------------------------------
    # 18. GENERATED OUTPUT FILES
    # --------------------------------------------------------

    print_section("GENERATED OUTPUT FILES")
    for file in sorted(OUTPUT_DIR.iterdir()):
        if file.is_file():
            display(file.name)

    print_section("DATA QUALITY ASSESSMENT COMPLETED SUCCESSFULLY")
    display("No records were removed, replaced or modified.")
    display(f"Output location: {OUTPUT_DIR}")

    if os.name == "nt":
        os.startfile(str(OUTPUT_DIR))


# ============================================================
# 19. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except Exception:
        display("\nERROR DURING EXECUTION")
        display(traceback.format_exc())
        raise
