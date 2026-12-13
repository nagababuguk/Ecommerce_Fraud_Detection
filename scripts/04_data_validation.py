import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent.parent / "data"

files = sorted(data_folder.glob("*.csv"))
customer_ids = {}

columns = [
    "Customer ID",
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour",
    "Is Fraudulent"
]

for file in files:

    df = pd.read_csv(
        file,
        usecols=columns,
        dtype={"Customer ID": "str"}
    )

    print("\n" + "=" * 65)
    print("Dataset:", file.name)

    print("\nNumerical Data Quality Checks")

    print("Non-positive transaction amounts:",
          (df["Transaction Amount"] <= 0).sum())

    print("Non-positive quantities:",
          (df["Quantity"] <= 0).sum())

    print("Negative customer ages:",
          (df["Customer Age"] < 0).sum())

    print("Customer ages above 120:",
          (df["Customer Age"] > 120).sum())

    print("Negative account age:",
          (df["Account Age Days"] < 0).sum())

    print("Invalid transaction hours:",
          (~df["Transaction Hour"].between(0, 23)).sum())

    print("Invalid fraud labels:",
          (~df["Is Fraudulent"].isin([0, 1])).sum())

    print("\nUnique customers:",
          df["Customer ID"].nunique())

    customer_ids[file.name] = set(
        df["Customer ID"].dropna()
    )

    print("\nDescriptive statistics:")
    print(df.select_dtypes(include="number").describe().T)

if len(files) == 2:

    overlap = (
        customer_ids[files[0].name]
        & customer_ids[files[1].name]
    )

    print("\n" + "=" * 65)
    print("CUSTOMER OVERLAP ANALYSIS")
    print("Common customer IDs:", len(overlap))