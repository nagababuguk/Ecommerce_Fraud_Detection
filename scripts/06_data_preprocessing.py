import pandas as pd
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent.parent
data_folder = root / "data"
outputs_folder = root / "outputs"

outputs_folder.mkdir(exist_ok=True)

files = sorted(data_folder.glob("*.csv"))

for index, file in enumerate(files, start=1):

    print("\n" + "=" * 65)
    print("Processing:", file.name)

    df = pd.read_csv(file)

    original_shape = df.shape

    # Identify invalid customer ages
    invalid_ages = df["Customer Age"] < 0

    print("Invalid customer ages:", invalid_ages.sum())

    # Replace invalid ages with missing values
    df.loc[invalid_ages, "Customer Age"] = np.nan

    # Convert transaction date
    df["Transaction Date"] = pd.to_datetime(
        df["Transaction Date"],
        format="mixed",
        errors="raise"
    )

    # Feature engineering
    df["Transaction Day"] = df["Transaction Date"].dt.day
    df["Transaction Month"] = df["Transaction Date"].dt.month
    df["Day of Week"] = df["Transaction Date"].dt.day_of_week
    df["Is Weekend"] = (
        df["Day of Week"] >= 5
    ).astype(int)

    df["Address Mismatch"] = (
        df["Shipping Address"] != df["Billing Address"]
    ).astype(int)

    # Remove raw identifiers and addresses
    df = df.drop(columns=[
        "Transaction ID",
        "Customer ID",
        "IP Address",
        "Shipping Address",
        "Billing Address",
        "Customer Location"
    ])

    print("Original shape:", original_shape)
    print("Processed shape:", df.shape)

    print("\nRemaining missing values:")
    print(df.isnull().sum())

    print("\nProcessed column names:")
    print(df.columns.tolist())

    output_file = outputs_folder / f"Cleaned_Dataset_{index}.csv"

    df.to_csv(output_file, index=False)

    print("\nSaved:", output_file)

print("\nData cleaning completed successfully.")