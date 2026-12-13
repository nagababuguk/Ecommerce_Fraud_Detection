import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project folders
root = Path(__file__).resolve().parent.parent
data_folder = root / "data"
figures_folder = root / "figures"

figures_folder.mkdir(exist_ok=True)

# Load relevant columns from the main dataset
df = pd.read_csv(
    data_folder / "Fraudulent_E-Commerce_Transaction_Data.csv",
    usecols=[
        "Is Fraudulent",
        "Payment Method",
        "Transaction Amount"
    ]
)

plt.style.use("seaborn-v0_8-whitegrid")

# ==============================================
# Figure 1: Class distribution
# ==============================================

counts = df["Is Fraudulent"].value_counts().reindex(
    [0, 1], fill_value=0
)

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    ["Legitimate", "Fraudulent"],
    counts,
    color=["#2563EB", "#DC2626"],
    width=0.5
)

for bar, count in zip(bars, counts):
    percentage = count / len(df) * 100

    ax.annotate(
        f"{count:,}\n({percentage:.2f}%)",
        (bar.get_x() + bar.get_width() / 2,
         bar.get_height()),
        ha="center",
        va="bottom"
    )

ax.set_title("Distribution of E-commerce Transactions")
ax.set_ylabel("Number of transactions")
ax.set_ylim(0, counts.max() * 1.2)

fig.tight_layout()

fig.savefig(
    figures_folder / "Figure_1_Class_Distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==============================================
# Figure 2: Payment method distribution
# ==============================================

payment_counts = df["Payment Method"].value_counts()

fig, ax = plt.subplots(figsize=(9, 5))

payment_counts.sort_values().plot(
    kind="barh",
    color="#0D9488",
    ax=ax
)

ax.set_title("Distribution of Payment Methods")
ax.set_xlabel("Number of transactions")
ax.set_ylabel("Payment method")

fig.tight_layout()

fig.savefig(
    figures_folder / "Figure_2_Payment_Method.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==============================================
# Figure 3: Transaction amount distribution
# ==============================================

amounts = df["Transaction Amount"]

amounts = amounts[
    np.isfinite(amounts) & (amounts > 0)
]

bins = np.geomspace(
    amounts.min(),
    amounts.max(),
    40
)

fig, ax = plt.subplots(figsize=(9, 5))

ax.hist(
    amounts,
    bins=bins,
    color="#2563EB",
    edgecolor="white"
)

ax.set_xscale("log")
ax.set_title("Distribution of Transaction Amounts")
ax.set_xlabel("Transaction amount (logarithmic scale)")
ax.set_ylabel("Frequency")

fig.tight_layout()

fig.savefig(
    figures_folder / "Figure_3_Transaction_Amount.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nEDA completed successfully.")
print("Three figures saved in:", figures_folder)