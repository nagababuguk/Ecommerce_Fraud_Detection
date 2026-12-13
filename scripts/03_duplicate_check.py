import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent.parent / "data"

files = sorted(data_folder.glob("*.csv"))

transaction_ids = {}

for file in files:

    df = pd.read_csv(
        file,
        usecols=["Transaction ID", "Transaction Date"],
        dtype={"Transaction ID": "str"}
    )

    dates = pd.to_datetime(
        df["Transaction Date"],
        format="mixed",
        errors="coerce"
    )

    print("\n" + "=" * 65)
    print("Dataset:", file.name)
    print("Total transactions:", len(df))

    print("\nDuplicate transaction IDs:",
          df["Transaction ID"].duplicated().sum())

    print("Unique transaction IDs:",
          df["Transaction ID"].nunique())

    print("\nEarliest transaction:", dates.min())
    print("Latest transaction:", dates.max())
    print("Invalid transaction dates:", dates.isna().sum())

    transaction_ids[file.name] = set(
        df["Transaction ID"].dropna()
    )

# Check overlap between datasets
if len(files) == 2:

    overlap = (
        transaction_ids[files[0].name]
        & transaction_ids[files[1].name]
    )

    print("\n" + "=" * 65)
    print("CROSS-DATASET OVERLAP ANALYSIS")
    print("Common transaction IDs:", len(overlap))

    if len(overlap) == 0:
        print("No shared transaction IDs detected.")
    else:
        print("Shared transaction IDs detected.")