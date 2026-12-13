import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

root = Path(__file__).resolve().parent.parent
outputs = root / "outputs"

RANDOM_STATE = 42
TARGET = "Is Fraudulent"

# Load cleaned datasets
df = pd.read_csv(outputs / "Cleaned_Dataset_1.csv")
external = pd.read_csv(outputs / "Cleaned_Dataset_2.csv")

# Remove raw transaction date
df = df.drop(columns=["Transaction Date"])
external = external.drop(columns=["Transaction Date"])

# Separate training data from remaining data
train, remaining = train_test_split(
    df,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=df[TARGET]
)

# Divide remaining data into validation and testing
validation, test = train_test_split(
    remaining,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=remaining[TARGET]
)

datasets = {
    "Training": train,
    "Validation": validation,
    "Testing": test,
    "External_Test": external
}

# Display and save dataset information
summary = []

for name, data in datasets.items():

    fraud_count = int(data[TARGET].sum())
    legitimate_count = len(data) - fraud_count
    fraud_rate = data[TARGET].mean() * 100

    print("\n" + "=" * 60)
    print("Dataset:", name)
    print("Shape:", data.shape)
    print("Legitimate transactions:", legitimate_count)
    print("Fraudulent transactions:", fraud_count)
    print(f"Fraud rate: {fraud_rate:.4f}%")
    print("Missing values:", data.isnull().sum().sum())

    summary.append({
        "Dataset": name,
        "Total Transactions": len(data),
        "Legitimate": legitimate_count,
        "Fraudulent": fraud_count,
        "Fraud Rate (%)": fraud_rate
    })

    data.to_csv(
        outputs / f"{name}_Dataset.csv",
        index=False
    )

# Save dataset splitting summary
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    outputs / "Dataset_Split_Summary.csv",
    index=False
)

print("\nDATASET SPLITTING SUMMARY")
print(summary_df.to_string(index=False))

print("\nModel preparation completed successfully.")