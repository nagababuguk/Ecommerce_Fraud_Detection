import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent.parent / "data"

for file in sorted(data_folder.glob("*.csv")):

    total_rows = 0
    missing = pd.Series(dtype="int64")
    fraud_counts = pd.Series(dtype="int64")

    # Process the full dataset in manageable batches
    for chunk in pd.read_csv(file, chunksize=100000):

        total_rows += len(chunk)

        missing = missing.add(
            chunk.isnull().sum(), fill_value=0
        )

        fraud_counts = fraud_counts.add(
            chunk["Is Fraudulent"].value_counts(dropna=False),
            fill_value=0
        )

    print("\n" + "=" * 65)
    print("Dataset:", file.name)
    print("Total rows:", total_rows)
    print("Total columns:", len(missing))

    print("\nMissing values per column:")
    print(missing.astype(int))

    print("\nFraud classification counts:")
    print(fraud_counts.astype(int))

    print("\nClass distribution (%):")
    print((fraud_counts / total_rows * 100).round(4))

    print("\nTotal missing values:", int(missing.sum()))