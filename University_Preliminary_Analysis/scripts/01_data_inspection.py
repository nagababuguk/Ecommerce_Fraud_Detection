# ============================================================
# LD7187 - MACHINE LEARNING ON CLOUD
# UNIVERSITY PRELIMINARY ANALYSIS
# SCRIPT 01 - DATASET INSPECTION
# ============================================================

import pandas as pd
import os
import traceback

from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont


# ============================================================
# 1. CONFIGURE PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

FILE_PATH = DATA_DIR / "creditcard.xlsx"

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / f"01_dataset_inspection_{TIMESTAMP}"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = OUTPUT_DIR / "01_terminal_output.txt"


# ============================================================
# 2. AUTOMATIC TERMINAL OUTPUT SAVING
# ============================================================

def display(text=""):

    print(text, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as file:

        file.write(str(text) + "\n")


# ============================================================
# 3. AUTOMATIC PNG IMAGE GENERATION
# ============================================================

def get_font(size):

    for font_name in [
        "consola.ttf",
        "cour.ttf",
        "DejaVuSansMono.ttf"
    ]:

        try:
            return ImageFont.truetype(font_name, size)

        except OSError:
            continue

    return ImageFont.load_default(size=size)


def save_png(filename, title, content):

    title_font = get_font(38)

    body_font = get_font(26)

    subtitle_font = get_font(22)

    lines = str(content).splitlines()

    if not lines:
        lines = ["No data available"]

    maximum_width = max(
        body_font.getlength(line)
        for line in lines
    )

    image_width = max(
        1600,
        int(maximum_width) + 150,
        int(title_font.getlength(title)) + 150
    )

    image_height = 220 + len(lines) * 42

    image = Image.new(
        "RGB",
        (image_width, image_height),
        "white"
    )

    draw = ImageDraw.Draw(image)

    draw.text(
        (50, 30),
        title,
        fill="black",
        font=title_font
    )

    draw.text(
        (50, 95),
        "LD7187 - University Dataset | Formatted Results",
        fill="black",
        font=subtitle_font
    )

    draw.line(
        (50, 145, image_width - 50, 145),
        fill="black",
        width=3
    )

    y_position = 170

    for line in lines:

        draw.text(
            (50, y_position),
            line,
            fill="black",
            font=body_font
        )

        y_position += 42

    image.save(
        OUTPUT_DIR / filename,
        dpi=(300, 300)
    )

    display(f"PNG saved successfully: {filename}")


# ============================================================
# 4. MAIN DATASET INSPECTION FUNCTION
# ============================================================

def main():

    display("=" * 70)
    display("UNIVERSITY DATASET - INITIAL INSPECTION")
    display("=" * 70)

    display(f"Execution date: {datetime.now()}")
    display(f"Output folder: {OUTPUT_DIR}")

    # --------------------------------------------------------
    # CHECK DATASET AVAILABILITY
    # --------------------------------------------------------

    if not FILE_PATH.is_file():

        raise FileNotFoundError(
            f"Dataset not found: {FILE_PATH}"
        )

    display("\nDataset found successfully.")

    display(f"Dataset name: {FILE_PATH.name}")

    display(
        f"File size: "
        f"{FILE_PATH.stat().st_size / (1024 ** 2):.2f} MiB"
    )

    # --------------------------------------------------------
    # 5. LOAD EXCEL DATASET
    # --------------------------------------------------------

    display("\nLoading dataset... Please wait.")

    df = pd.read_excel(
        FILE_PATH,
        sheet_name="in",
        engine="openpyxl"
    )

    display("Dataset loaded successfully.")

    if df.empty:

        raise ValueError("The dataset is empty.")

    TARGET = "Class"

    if TARGET not in df.columns:

        raise KeyError("Class column was not found.")

    # --------------------------------------------------------
    # 6. DISPLAY FIRST FIVE RECORDS
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("FIRST FIVE RECORDS")
    display("=" * 70)

    display(df.head().to_string())

    # --------------------------------------------------------
    # 7. DISPLAY LAST FIVE RECORDS
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("LAST FIVE RECORDS")
    display("=" * 70)

    display(df.tail().to_string())

    # --------------------------------------------------------
    # 8. DATASET DIMENSIONS
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("DATASET DIMENSIONS")
    display("=" * 70)

    total_rows = df.shape[0]

    total_columns = df.shape[1]

    predictor_columns = total_columns - 1

    display(f"Total rows: {total_rows:,}")

    display(f"Total columns: {total_columns}")

    display(f"Predictor columns: {predictor_columns}")

    display(f"Total data cells: {df.size:,}")

    # --------------------------------------------------------
    # 9. COLUMN NAMES
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("COLUMN NAMES")
    display("=" * 70)

    for number, column in enumerate(
        df.columns,
        start=1
    ):

        display(f"{number:02d}. {column}")

    # --------------------------------------------------------
    # 10. DATA TYPES
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("COLUMN DATA TYPES")
    display("=" * 70)

    display(df.dtypes.to_string())

    display("\nData type summary:")

    display(df.dtypes.value_counts().to_string())

    # --------------------------------------------------------
    # 11. DATASET INFORMATION
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("DATASET INFORMATION")
    display("=" * 70)

    from io import StringIO

    buffer = StringIO()

    df.info(
        buf=buffer,
        memory_usage="deep",
        show_counts=True
    )

    display(buffer.getvalue())

    memory_usage = (
        df.memory_usage(deep=True).sum()
        / (1024 ** 2)
    )

    display(
        f"Total memory usage: {memory_usage:.2f} MiB"
    )

    # --------------------------------------------------------
    # 12. COLUMN INFORMATION
    # --------------------------------------------------------

    column_information = pd.DataFrame({

        "Column Name": df.columns,

        "Data Type": df.dtypes.astype(str).values,

        "Non-Null Count": df.count().values,

        "Missing Values": df.isna().sum().values,

        "Unique Values": df.nunique().values

    })

    display("\n" + "=" * 70)
    display("COLUMN INFORMATION SUMMARY")
    display("=" * 70)

    display(
        column_information.to_string(index=False)
    )

    # Save CSV

    column_information.to_csv(
        OUTPUT_DIR / "01_column_information.csv",
        index=False
    )

    # Save PNG

    save_png(
        "01_column_information.png",
        "Column Information Summary",
        column_information.to_string(index=False)
    )

    # --------------------------------------------------------
    # 13. DESCRIPTIVE STATISTICS
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("DESCRIPTIVE STATISTICS")
    display("=" * 70)

    descriptive_statistics = df.describe().T

    descriptive_statistics.index.name = "Variable"

    statistics_text = descriptive_statistics.to_string(
        float_format=lambda x: f"{x:.4f}"
    )

    display(statistics_text)

    # Save CSV

    descriptive_statistics.to_csv(
        OUTPUT_DIR / "01_descriptive_statistics.csv"
    )

    # Save PNG

    save_png(
        "01_descriptive_statistics.png",
        "Descriptive Statistics",
        statistics_text
    )

    # --------------------------------------------------------
    # 14. TARGET VARIABLE INFORMATION
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("TARGET VARIABLE INFORMATION")
    display("=" * 70)

    display(f"Target variable: {TARGET}")

    display(
        f"Unique target values: "
        f"{df[TARGET].unique()}"
    )

    display(
        f"Number of classes: "
        f"{df[TARGET].nunique()}"
    )

    display(
        f"Missing target values: "
        f"{df[TARGET].isna().sum()}"
    )

    # --------------------------------------------------------
    # 15. CLASS DISTRIBUTION
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("TRANSACTION CLASS DISTRIBUTION")
    display("=" * 70)

    legitimate_transactions = int(
        (df[TARGET] == 0).sum()
    )

    fraudulent_transactions = int(
        (df[TARGET] == 1).sum()
    )

    unknown_transactions = (
        total_rows
        - legitimate_transactions
        - fraudulent_transactions
    )

    legitimate_percentage = (
        legitimate_transactions / total_rows
    ) * 100

    fraud_percentage = (
        fraudulent_transactions / total_rows
    ) * 100

    unknown_percentage = (
        unknown_transactions / total_rows
    ) * 100

    class_distribution = pd.DataFrame({

        "Class": [
            "0",
            "1",
            "Other"
        ],

        "Transaction Type": [
            "Legitimate",
            "Fraudulent",
            "Unknown or Missing"
        ],

        "Transaction Count": [
            legitimate_transactions,
            fraudulent_transactions,
            unknown_transactions
        ],

        "Percentage (%)": [
            legitimate_percentage,
            fraud_percentage,
            unknown_percentage
        ]

    })

    class_text = class_distribution.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )

    display(class_text)

    # Save CSV

    class_distribution.to_csv(
        OUTPUT_DIR / "01_class_distribution.csv",
        index=False
    )

    # Save PNG

    save_png(
        "01_class_distribution.png",
        "Transaction Class Distribution",
        class_text
    )

    # --------------------------------------------------------
    # 16. CLASS IMBALANCE RATIO
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("CLASS IMBALANCE RATIO")
    display("=" * 70)

    if fraudulent_transactions > 0:

        imbalance_ratio = (
            legitimate_transactions
            / fraudulent_transactions
        )

        ratio_text = f"{imbalance_ratio:.2f}:1"

    else:

        ratio_text = "Undefined"

    display(
        f"Legitimate to fraudulent ratio: "
        f"{ratio_text}"
    )

    # --------------------------------------------------------
    # 17. MISSING VALUE SUMMARY
    # --------------------------------------------------------

    total_missing = int(
        df.isna().sum().sum()
    )

    display("\n" + "=" * 70)
    display("MISSING VALUE SUMMARY")
    display("=" * 70)

    display(
        f"Total missing values: {total_missing:,}"
    )

    # --------------------------------------------------------
    # 18. FINAL DATASET SUMMARY
    # --------------------------------------------------------

    dataset_summary = pd.DataFrame({

        "Metric": [

            "Dataset Name",
            "Total Transactions",
            "Total Columns",
            "Predictor Columns",
            "Target Variable",
            "Legitimate Transactions",
            "Fraudulent Transactions",
            "Unknown or Missing Labels",
            "Legitimate Percentage",
            "Fraud Percentage",
            "Class Imbalance Ratio",
            "Total Missing Values",
            "Memory Usage (MiB)"

        ],

        "Value": [

            FILE_PATH.name,
            f"{total_rows:,}",
            total_columns,
            predictor_columns,
            TARGET,
            f"{legitimate_transactions:,}",
            f"{fraudulent_transactions:,}",
            unknown_transactions,
            f"{legitimate_percentage:.6f}%",
            f"{fraud_percentage:.6f}%",
            ratio_text,
            total_missing,
            f"{memory_usage:.2f}"

        ]

    })

    display("\n" + "=" * 70)
    display("FINAL DATASET INSPECTION SUMMARY")
    display("=" * 70)

    summary_text = dataset_summary.to_string(
        index=False
    )

    display(summary_text)

    # Save CSV

    dataset_summary.to_csv(
        OUTPUT_DIR / "01_dataset_summary.csv",
        index=False
    )

    # Save PNG

    save_png(
        "01_dataset_summary.png",
        "University Dataset Inspection Summary",
        summary_text
    )

    # --------------------------------------------------------
    # 19. DISPLAY GENERATED OUTPUT FILES
    # --------------------------------------------------------

    display("\n" + "=" * 70)
    display("GENERATED OUTPUT FILES")
    display("=" * 70)

    for file in sorted(OUTPUT_DIR.iterdir()):

        if file.is_file():

            display(file.name)

    display("\n" + "=" * 70)
    display("DATASET INSPECTION COMPLETED SUCCESSFULLY")
    display("=" * 70)

    display("\nAll outputs saved automatically.")

    display(f"Output location: {OUTPUT_DIR}")

    # --------------------------------------------------------
    # 20. AUTOMATICALLY OPEN OUTPUT FOLDER
    # --------------------------------------------------------

    if os.name == "nt":

        os.startfile(str(OUTPUT_DIR))


# ============================================================
# 21. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception:

        display("\nERROR DURING EXECUTION")

        display(traceback.format_exc())

        raise