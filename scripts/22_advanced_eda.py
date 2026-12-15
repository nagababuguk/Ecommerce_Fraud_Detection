from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"
OUTPUTS_DIR = BASE_DIR / "outputs"

FIGURES_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

columns = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour",
    "Payment Method",
    "Product Category",
    "Device Used",
    "Is Fraudulent"
]

df = pd.read_csv(
    DATA_DIR / "Fraudulent_E-Commerce_Transaction_Data.csv",
    usecols=columns
)

df.loc[df["Customer Age"] < 0, "Customer Age"] = np.nan

print("=" * 65)
print("ADVANCED EXPLORATORY DATA ANALYSIS")
print("=" * 65)

print("Dataset shape:", df.shape)

overall_fraud_rate = df["Is Fraudulent"].mean() * 100

print(f"Overall fraud rate: {overall_fraud_rate:.4f}%")


# ============================================================
# FIGURE 21 - CORRELATION HEATMAP
# ============================================================

numerical_columns = [
    "Transaction Amount",
    "Quantity",
    "Customer Age",
    "Account Age Days",
    "Transaction Hour",
    "Is Fraudulent"
]

correlation = df[numerical_columns].corr(method="spearman")

print("\nCorrelation Matrix:")
print(correlation.round(4))

correlation.to_csv(
    OUTPUTS_DIR / "Spearman_Correlation_Matrix.csv"
)

fig, ax = plt.subplots(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".3f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax
)

ax.set_title("Spearman Correlation Matrix")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_21_Correlation_Heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nFigure 21 saved successfully.")


# ============================================================
# FIGURE 22 - TRANSACTION AMOUNT BOXPLOT
# ============================================================

positive_amounts = df.loc[
    df["Transaction Amount"] > 0,
    ["Transaction Amount", "Is Fraudulent"]
].copy()

positive_amounts["Transaction Type"] = (
    positive_amounts["Is Fraudulent"].map({
        0: "Legitimate",
        1: "Fraudulent"
    })
)

fig, ax = plt.subplots(figsize=(10, 6))

sns.boxplot(
    data=positive_amounts,
    x="Transaction Type",
    y="Transaction Amount",
    hue="Transaction Type",
    order=["Legitimate", "Fraudulent"],
    hue_order=["Legitimate", "Fraudulent"],
    palette=["#2563EB", "#DC2626"],
    legend=False,
    ax=ax
)

ax.set_yscale("log")
ax.set_title("Transaction Amount by Fraud Status")
ax.set_xlabel("Transaction Type")
ax.set_ylabel("Transaction Amount (Log Scale)")

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_22_Transaction_Amount_Boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

amount_summary = (
    df.groupby("Is Fraudulent")["Transaction Amount"]
    .describe()
)

print("\nTransaction Amount Summary:")
print(amount_summary.round(2))

amount_summary.to_csv(
    OUTPUTS_DIR / "Transaction_Amount_By_Fraud_Status.csv"
)

print("\nFigure 22 saved successfully.")


# ============================================================
# FRAUD RATE ANALYSIS FUNCTION
# ============================================================

def fraud_rate_table(column):

    result = (
        df.groupby(column, observed=True)["Is Fraudulent"]
        .agg(
            Total_Transactions="count",
            Fraudulent_Transactions="sum"
        )
        .reset_index()
    )

    result["Fraud_Rate_Percent"] = (
        result["Fraudulent_Transactions"]
        / result["Total_Transactions"] * 100
    )

    return result


# ============================================================
# FIGURE 23 - FRAUD RATE BY TRANSACTION HOUR
# ============================================================

hourly = fraud_rate_table("Transaction Hour")
hourly = hourly.sort_values("Transaction Hour")

print("\nFRAUD RATE BY TRANSACTION HOUR")
print(hourly.round(4).to_string(index=False))

hourly.to_csv(
    OUTPUTS_DIR / "Fraud_Rate_By_Transaction_Hour.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    hourly["Transaction Hour"],
    hourly["Fraud_Rate_Percent"],
    marker="o",
    linewidth=2,
    color="#2563EB"
)

ax.axhline(
    overall_fraud_rate,
    color="red",
    linestyle="--",
    label="Overall fraud rate"
)

ax.set_xticks(range(24))
ax.set_title("Fraud Rate by Transaction Hour")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Fraud Rate (%)")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_23_Fraud_Rate_By_Hour.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nFigure 23 saved successfully.")


# ============================================================
# FIGURE 24 - FRAUD RATE BY ACCOUNT AGE
# ============================================================

df["Account Age Group"] = pd.cut(
    df["Account Age Days"],
    bins=[-1, 30, 90, 180, 270, 365],
    labels=[
        "0-30 days",
        "31-90 days",
        "91-180 days",
        "181-270 days",
        "271-365 days"
    ]
)

account_age = fraud_rate_table("Account Age Group")

print("\nFRAUD RATE BY ACCOUNT AGE")
print(account_age.round(4).to_string(index=False))

account_age.to_csv(
    OUTPUTS_DIR / "Fraud_Rate_By_Account_Age.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    account_age["Account Age Group"].astype(str),
    account_age["Fraud_Rate_Percent"],
    color="#7C3AED"
)

ax.bar_label(bars, fmt="%.2f%%", padding=3)

ax.axhline(
    overall_fraud_rate,
    color="red",
    linestyle="--",
    label="Overall fraud rate"
)

ax.set_ylim(
    0,
    max(account_age["Fraud_Rate_Percent"].max(),
        overall_fraud_rate) * 1.2
)

ax.set_title("Fraud Rate by Account Age")
ax.set_xlabel("Account Age Group")
ax.set_ylabel("Fraud Rate (%)")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "Figure_24_Fraud_Rate_By_Account_Age.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nFigure 24 saved successfully.")


# ============================================================
# FIGURES 25-27 - CATEGORICAL FRAUD RATE COMPARISON
# ============================================================

categorical_features = [
    (
        "Payment Method",
        "Figure_25_Fraud_Rate_By_Payment_Method.png",
        "Fraud_Rate_By_Payment_Method.csv",
        "#0D9488"
    ),
    (
        "Device Used",
        "Figure_26_Fraud_Rate_By_Device.png",
        "Fraud_Rate_By_Device.csv",
        "#2563EB"
    ),
    (
        "Product Category",
        "Figure_27_Fraud_Rate_By_Product_Category.png",
        "Fraud_Rate_By_Product_Category.csv",
        "#EA580C"
    )
]

for column, figure_name, csv_name, colour in categorical_features:

    summary = fraud_rate_table(column)

    summary = summary.sort_values(
        "Fraud_Rate_Percent",
        ascending=True
    )

    print("\n" + "=" * 65)
    print(f"FRAUD RATE BY {column.upper()}")
    print(summary.round(4).to_string(index=False))

    summary.to_csv(
        OUTPUTS_DIR / csv_name,
        index=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        summary[column].astype(str),
        summary["Fraud_Rate_Percent"],
        color=colour
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4
    )

    ax.axvline(
        overall_fraud_rate,
        color="red",
        linestyle="--",
        label="Overall fraud rate"
    )

    ax.set_xlim(
        0,
        max(summary["Fraud_Rate_Percent"].max(),
            overall_fraud_rate) * 1.25
    )

    ax.set_title(f"Fraud Rate by {column}")
    ax.set_xlabel("Fraud Rate (%)")
    ax.set_ylabel(column)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / figure_name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nSaved: {figure_name}")


# ============================================================
# COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 65)
print("ADVANCED EDA COMPLETED SUCCESSFULLY")
print("=" * 65)

print("7 figures generated.")
print("7 numerical result tables saved.")
print("All figures saved at 300 DPI.")
print("Figures directory:", FIGURES_DIR)
print("Outputs directory:", OUTPUTS_DIR)