import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent.parent / "data"

files = sorted(data_folder.glob("*.csv"))

if not files:
    print("No CSV files found in the data folder.")

for file in files:
    df = pd.read_csv(file, nrows=1000)

    print("\n" + "=" * 60)
    print("Dataset:", file.name)
    print("Number of columns:", len(df.columns))

    print("\nColumn names and data types:")
    print(df.dtypes)