from pathlib import Path
import json
import zipfile
import re

import pandas as pd

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = BASE_DIR / "figures"
SCRIPTS_DIR = BASE_DIR / "scripts"
CLOUD_DIR = OUTPUTS_DIR / "cloud_comparison"

print("=" * 65)
print("FINAL EXPERIMENTAL EVIDENCE CONSOLIDATION")
print("=" * 65)

# ============================================================
# VERIFY PYTHON SCRIPTS
# ============================================================

python_scripts = sorted(
    path for path in SCRIPTS_DIR.glob("*.py")
    if re.match(r"^\d{2}_", path.name)
)

script_numbers = {
    int(path.name.split("_")[0])
    for path in python_scripts
}

missing_scripts = sorted(
    set(range(1, 29)) - script_numbers
)

print("\nPython scripts found:", len(python_scripts))

if missing_scripts:

    raise ValueError(
        f"Missing script numbers: {missing_scripts}"
    )

print("All 28 numbered Python scripts verified.")

# ============================================================
# VERIFY EXPERIMENTAL FIGURES
# ============================================================

figure_files = []

for path in FIGURES_DIR.glob("Figure_*.png"):

    match = re.match(r"Figure_(\d+)_", path.name)

    if match:

        figure_files.append(
            (int(match.group(1)), path)
        )

figure_files.sort(key=lambda item: item[0])

figure_numbers = {
    number for number, path in figure_files
}

missing_figures = sorted(
    set(range(1, 38)) - figure_numbers
)

if missing_figures:

    raise ValueError(
        f"Missing figure numbers: {missing_figures}"
    )

if len(figure_files) != len(figure_numbers):

    raise ValueError(
        "Duplicated figure numbers detected."
    )

print("Experimental figures:", len(figure_files))
print("Figures 1-37 verified.")

# ============================================================
# FIGURE INV​ENTORY
# ============================================================

figure_inventory = []

for number, path in figure_files:

    description = re.sub(
        r"^Figure_\d+_",
        "",
        path.stem
    ).replace("_", " ")

    figure_inventory.append({
        "Figure Number": number,
        "Description": description,
        "Filename": path.name,
        "Relative Path": path.relative_to(BASE_DIR).as_posix(),
        "File Size (Bytes)": path.stat().st_size
    })

figure_index = pd.DataFrame(figure_inventory)

figure_index_path = OUTPUTS_DIR / "Final_Figure_Inventory.csv"

figure_index.to_csv(
    figure_index_path,
    index=False
)

print("Figure inventory saved.")

# ============================================================
# IDENTIFY EXPERIMENTAL RESULT TABLES
# ============================================================

required_tables = [
    "Spearman_Correlation_Matrix.csv",
    "Transaction_Amount_By_Fraud_Status.csv",
    "Fraud_Rate_By_Transaction_Hour.csv",
    "Fraud_Rate_By_Account_Age.csv",
    "Fraud_Rate_By_Payment_Method.csv",
    "Fraud_Rate_By_Device.csv",
    "Fraud_Rate_By_Product_Category.csv",
    "Class_Imbalance_Comparison.csv",
    "Cross_Validation_Fold_Results.csv",
    "Cross_Validation_Summary.csv",
    "Feature_Ablation_Results.csv"
]

required_paths = [
    OUTPUTS_DIR / name
    for name in required_tables
]

required_cloud_files = [
    "Local_Environment.json",
    "Cloud_Environment.json",
    "Local_Benchmark_Runs.csv",
    "Cloud_Benchmark_Runs.csv",
    "Local_Inference_Runs.csv",
    "Cloud_Inference_Runs.csv",
    "Local_Benchmark_Summary.csv",
    "Cloud_Benchmark_Summary.csv",
    "Local_Cloud_Comparison.csv"
]

required_paths.extend([
    CLOUD_DIR / name
    for name in required_cloud_files
])

missing_files = [
    str(path)
    for path in required_paths
    if not path.exists()
]

if missing_files:

    raise FileNotFoundError(
        f"Required result files missing: {missing_files}"
    )

print("\nRequired additional experimental results verified.")

# ============================================================
# INCLUDE EARLIER EXPERIMENTAL SUMMARY FILES
# ============================================================

# Exclude raw and processed transaction datasets
excluded_keywords = [
    "cleaned_dataset",
    "training_dataset",
    "validation_dataset",
    "testing_dataset",
    "external_test_dataset"
]

included_keywords = [
    "summary",
    "results",
    "evaluation",
    "comparison",
    "importance",
    "optimisation",
    "optimization",
    "threshold",
    "history",
    "benchmark",
    "analysis",
    "distribution",
    "class_weight",
    "data_quality",
    "correlation",
    "transformation",
    "splitting"
]

selected_results = set(required_paths)

for path in OUTPUTS_DIR.glob("*.csv"):

    filename = path.name.lower()

    if any(
        word in filename
        for word in excluded_keywords
    ):

        continue

    if filename.startswith("final_figure_inventory"):
        continue

    if filename.startswith("final_evidence_index"):
        continue

    if filename.startswith("consolidated_experimental_metrics"):
        continue

    # Include compact experimental result tables only
    if (
        path.stat().st_size <= 5 * 1024**2
        and any(
            word in filename
            for word in included_keywords
        )
    ):

        selected_results.add(path)

selected_results = sorted(
    selected_results,
    key=lambda path: str(path)
)

print("Experimental result files selected:",
      len(selected_results))

# ============================================================
# EXPERIMENTAL EVIDENCE INDEX
# ============================================================

evidence_rows = []

for path in selected_results:

    record = {
        "Filename": path.name,
        "Relative Path": path.relative_to(BASE_DIR).as_posix(),
        "File Type": path.suffix,
        "File Size (Bytes)": path.stat().st_size,
        "Rows": "",
        "Columns": ""
    }

    if path.suffix.lower() == ".csv":

        table = pd.read_csv(path)

        record["Rows"] = len(table)
        record["Columns"] = len(table.columns)

    evidence_rows.append(record)

evidence_index = pd.DataFrame(evidence_rows)

evidence_index_path = OUTPUTS_DIR / "Final_Evidence_Index.csv"

evidence_index.to_csv(
    evidence_index_path,
    index=False
)

print("Experimental evidence index saved.")

# ============================================================
# CONSOLIDATED METRICS TABLE
# ============================================================

consolidated = []

for path in selected_results:

    if path.suffix.lower() != ".csv":

        continue

    table = pd.read_csv(path)

    numeric_columns = table.select_dtypes(
        include="number"
    ).columns.tolist()

    text_columns = [
        col for col in table.columns
        if col not in numeric_columns
    ]

    for row_index, row in table.iterrows():

        context = {
            col: str(row[col])
            for col in text_columns
        }

        for metric in numeric_columns:

            consolidated.append({
                "Source File": path.name,
                "Source Row": row_index + 1,
                "Context": json.dumps(
                    context,
                    ensure_ascii=False
                ),
                "Metric": metric,
                "Value": row[metric]
            })

consolidated_path = (
    OUTPUTS_DIR / "Consolidated_Experimental_Metrics.csv"
)

pd.DataFrame(consolidated).to_csv(
    consolidated_path,
    index=False
)

print("Consolidated experimental metrics saved.")

# ============================================================
# VERIFY CLOUD DATASET FINGERPRINT
# ============================================================

with open(
    CLOUD_DIR / "Local_Environment.json"
) as file:

    local_environment = json.load(file)

with open(
    CLOUD_DIR / "Cloud_Environment.json"
) as file:

    cloud_environment = json.load(file)

fingerprints_match = (
    local_environment["Dataset SHA256"]
    == cloud_environment["Dataset SHA256"]
)

if not fingerprints_match:

    raise ValueError(
        "Local and cloud dataset fingerprints differ."
    )

print("Local and cloud dataset fingerprints verified.")

# ============================================================
# GENERATE PROJECT COMPLETION SUMMARY
# ============================================================

completion_summary = {
    "Numbered Python Scripts": len(python_scripts),
    "Experimental Figures": len(figure_files),
    "Experimental Result Files": len(selected_results),
    "Cross Validation Folds": 3,
    "Cross Validation Sample": 200000,
    "Matched Benchmark Training Records": 200000,
    "Matched Benchmark Validation Records": 220943,
    "CPU Workers": 2,
    "Local Training Runs": 12,
    "Cloud Training Runs": 12,
    "Local Inference Runs": 60,
    "Cloud Inference Runs": 60,
    "Matching Dataset Fingerprints": fingerprints_match,
    "Actual Monetary Cloud Costs Measured": False,
    "Group Verification Completed": False
}

summary_path = OUTPUTS_DIR / "Final_Project_Summary.json"

with open(summary_path, "w") as file:

    json.dump(
        completion_summary,
        file,
        indent=4
    )

print("Project summary saved.")

# ============================================================
# CREATE EXPERIMENTAL EVIDENCE ZIP
# ============================================================

archive_path = (
    BASE_DIR / "LD7187_Experimental_Evidence.zip"
)

with zipfile.ZipFile(
    archive_path,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as archive:

    # Add original figures
    for number, path in figure_files:

        archive.write(
            path,
            arcname=path.relative_to(BASE_DIR)
        )

    # Add experimental results
    for path in selected_results:

        archive.write(
            path,
            arcname=path.relative_to(BASE_DIR)
        )

    # Add consolidated documentation
    for path in [
        figure_index_path,
        evidence_index_path,
        consolidated_path,
        summary_path
    ]:

        archive.write(
            path,
            arcname=path.relative_to(BASE_DIR)
        )

print("\n" + "=" * 65)
print("FINAL PROJECT SUMMARY")
print("=" * 65)

for key, value in completion_summary.items():

    print(f"{key}: {value}")

print("\nEvidence archive:", archive_path)

print(
    "Archive size (MiB):",
    round(archive_path.stat().st_size / 1024**2, 2)
)

print("=" * 65)
print("FINAL EXPERIMENTAL CONSOLIDATION COMPLETED")
print("=" * 65)