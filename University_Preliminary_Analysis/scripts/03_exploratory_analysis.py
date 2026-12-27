# ============================================================
# LD7187 - MACHINE LEARNING ON CLOUD
# UNIVERSITY PRELIMINARY ANALYSIS
# SCRIPT 03 - EXPLORATORY DATA ANALYSIS
# ============================================================

import os
import time
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


# ============================================================
# 1. CONFIGURE PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FILE_PATH = DATA_DIR / "creditcard.xlsx"
WORKSHEET = "in"
TARGET = "Class"

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = BASE_DIR / "outputs" / f"03_exploratory_analysis_{TIMESTAMP}"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUTPUT_DIR / "03_terminal_output.txt"


# ============================================================
# 2. GLOBAL GRAPH AND LOGGING SETTINGS
# ============================================================

LEGITIMATE_COLOR = "#1f77b4"
FRAUD_COLOR = "#d95f02"
OVERALL_COLOR = "#4d4d4d"
LOW_SAMPLE_THRESHOLD = 100

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def display(text=""):
    print(text, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(str(text) + "\n")


def print_section(title):
    display("\n" + "=" * 70)
    display(title)
    display("=" * 70)


def percentage(count, total):
    return float(count / total * 100.0) if total else 0.0


def save_figure(filename, figure):
    figure.tight_layout()
    figure.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        edgecolor="white",
        metadata={"Title": filename[:-4], "Author": "LD7187 University Analysis"},
    )
    plt.close(figure)
    display(f"Graph saved successfully: {filename}")


def validate_target(df):
    valid_mask = df[TARGET].isin([0, 1])
    missing_mask = df[TARGET].isna()
    unknown_mask = df[TARGET].notna() & ~valid_mask
    return valid_mask, missing_mask, unknown_mask


# ============================================================
# 3. MAIN EXPLORATORY DATA ANALYSIS
# ============================================================

def main():
    start_time = time.perf_counter()
    print_section("LD7187 - EXPLORATORY DATA ANALYSIS")
    display(f"Execution date: {datetime.now()}")
    display(f"Dataset: {FILE_PATH}")
    display(f"Worksheet: {WORKSHEET}")
    display(f"Output folder: {OUTPUT_DIR}")

    if not FILE_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {FILE_PATH}")

    df = pd.read_excel(FILE_PATH, sheet_name=WORKSHEET, engine="openpyxl")
    if df.empty:
        raise ValueError("The dataset is empty.")
    if TARGET not in df.columns:
        raise KeyError(f"Target variable '{TARGET}' was not found.")

    print_section("DATASET LOADING CONFIRMATION")
    display("Dataset loaded successfully.")
    display(f"Dataset rows: {len(df):,}")
    display(f"Dataset columns: {len(df.columns)}")
    display(f"Dataset dimensions: {df.shape[0]:,} rows x {df.shape[1]} columns")

    for required in ["Time", "Amount", "Class"]:
        if required not in df.columns:
            raise KeyError(f"Required column '{required}' was not found.")

    valid_mask, missing_target_mask, unknown_target_mask = validate_target(df)
    legitimate_count = int(df[TARGET].eq(0).sum())
    fraud_count = int(df[TARGET].eq(1).sum())
    missing_target_count = int(missing_target_mask.sum())
    unknown_target_count = int(unknown_target_mask.sum())
    overall_fraud_rate = percentage(fraud_count, len(df))

    print_section("TARGET DISTRIBUTION")
    target_distribution = pd.DataFrame({
        "Class": [0, 1, "Missing", "Unknown"],
        "Transaction Type": [
            "Legitimate", "Fraudulent", "Missing", "Unknown or Invalid"
        ],
        "Transaction Count": [
            legitimate_count, fraud_count, missing_target_count, unknown_target_count
        ],
        "Percentage (%)": [
            percentage(legitimate_count, len(df)),
            percentage(fraud_count, len(df)),
            percentage(missing_target_count, len(df)),
            percentage(unknown_target_count, len(df)),
        ],
    })
    display(target_distribution.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    numeric_columns = list(numeric_df.columns)

    print_section("DESCRIPTIVE STATISTICS")
    descriptive_statistics = df.describe(include="all").T
    display(descriptive_statistics.to_string(
        float_format=lambda value: f"{value:.6f}"
    ))

    amount_numeric = pd.to_numeric(df["Amount"], errors="coerce")
    time_numeric = pd.to_numeric(df["Time"], errors="coerce")

    print_section("TRANSACTION AMOUNT STATISTICS BY CLASS")
    amount_statistics_rows = []
    for label, name in [(0, "Legitimate"), (1, "Fraudulent"), ("Unknown/Missing", "Unknown/Missing")]:
        if label == "Unknown/Missing":
            values = amount_numeric[~valid_mask].dropna()
        else:
            values = amount_numeric[df[TARGET].eq(label)].dropna()
        amount_statistics_rows.append({
            "Class": label,
            "Transaction Type": name,
            "Transaction Count": int(len(values)),
            "Mean": float(values.mean()) if len(values) else np.nan,
            "Standard Deviation": float(values.std()) if len(values) else np.nan,
            "Minimum": float(values.min()) if len(values) else np.nan,
            "25th Percentile": float(values.quantile(0.25)) if len(values) else np.nan,
            "Median": float(values.median()) if len(values) else np.nan,
            "75th Percentile": float(values.quantile(0.75)) if len(values) else np.nan,
            "Maximum": float(values.max()) if len(values) else np.nan,
        })
    amount_statistics_df = pd.DataFrame(amount_statistics_rows)
    display(amount_statistics_df.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    amount_statistics_df.to_csv(
        TABLES_DIR / "03_amount_statistics_by_class.csv", index=False
    )

    # --------------------------------------------------------
    # 4. U01 - CLASS DISTRIBUTION
    # --------------------------------------------------------

    print_section("U01 - CLASS DISTRIBUTION")
    class_distribution_df = target_distribution[
        target_distribution["Class"].isin([0, 1])
    ].copy()
    class_distribution_df.to_csv(
        TABLES_DIR / "03_class_distribution.csv", index=False
    )

    figure, axis = plt.subplots(figsize=(10, 6))
    labels = ["Legitimate", "Fraudulent"]
    counts = [legitimate_count, fraud_count]
    bars = axis.bar(
        labels,
        counts,
        color=[LEGITIMATE_COLOR, FRAUD_COLOR],
        width=0.55,
    )
    axis.set_ylabel("Number of transactions")
    axis.set_xlabel("Transaction class")
    axis.set_title("U01 - Distribution of Legitimate and Fraudulent Transactions")
    for bar, count in zip(bars, counts):
        pct = percentage(count, len(df))
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n({pct:.4f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
        )
    axis.margins(y=0.12)

    inset = inset_axes(axis, width="38%", height="35%", loc="upper right", borderpad=2)
    inset.bar(
        ["Fraudulent"],
        [fraud_count],
        color=[FRAUD_COLOR],
        width=0.45,
    )
    inset.set_title("Fraud scale", fontsize=9)
    inset.set_ylabel("Count", fontsize=8)
    inset.tick_params(axis="both", labelsize=8)
    inset.text(
        0,
        fraud_count,
        f"{fraud_count:,}",
        ha="center",
        va="bottom",
        fontsize=9,
    )
    inset.margins(y=0.15)
    save_figure("U01_Class_Distribution.png", figure)

    # --------------------------------------------------------
    # 5. U02 - TRANSACTION AMOUNT HISTOGRAM
    # --------------------------------------------------------

    print_section("U02 - TRANSACTION AMOUNT HISTOGRAM")
    amount_valid = amount_numeric.dropna()
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(amount_valid, bins=60, color=LEGITIMATE_COLOR, alpha=0.85)
    axes[0].set_title("Original transaction amount")
    axes[0].set_xlabel("Transaction amount")
    axes[0].set_ylabel("Frequency")
    axes[1].hist(np.log1p(amount_valid), bins=60, color=LEGITIMATE_COLOR, alpha=0.85)
    axes[1].set_title("Log1p-transformed transaction amount")
    axes[1].set_xlabel("log1p(Transaction amount)")
    axes[1].set_ylabel("Frequency")
    figure.suptitle("U02 - Distribution of Transaction Amount", fontweight="bold")
    save_figure("U02_Transaction_Amount_Histogram.png", figure)

    # --------------------------------------------------------
    # 6. U03 - AMOUNT BOXPLOT BY CLASS
    # --------------------------------------------------------

    print_section("U03 - TRANSACTION AMOUNT BOXPLOT")
    boxplot_df = pd.DataFrame({
        "Amount": amount_numeric,
        "Class": df[TARGET].map({0: "Legitimate", 1: "Fraudulent"}),
        "Log1p Amount": np.log1p(amount_numeric.clip(lower=0)),
    }).dropna(subset=["Class"])

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(
        data=boxplot_df,
        x="Class",
        y="Amount",
        hue="Class",
        palette={"Legitimate": LEGITIMATE_COLOR, "Fraudulent": FRAUD_COLOR},
        legend=False,
        ax=axes[0],
        fliersize=2,
    )
    axes[0].set_title("Original Amount")
    axes[0].set_xlabel("Transaction class")
    axes[0].set_ylabel("Transaction amount")
    sns.boxplot(
        data=boxplot_df,
        x="Class",
        y="Log1p Amount",
        hue="Class",
        palette={"Legitimate": LEGITIMATE_COLOR, "Fraudulent": FRAUD_COLOR},
        legend=False,
        ax=axes[1],
        fliersize=2,
    )
    axes[1].set_title("Log1p-transformed Amount")
    axes[1].set_xlabel("Transaction class")
    axes[1].set_ylabel("log1p(Transaction amount)")
    figure.suptitle("U03 - Transaction Amount by Class", fontweight="bold")
    save_figure("U03_Transaction_Amount_Boxplot.png", figure)

    # --------------------------------------------------------
    # 7. U04 - SPEARMAN CORRELATION HEATMAP
    # --------------------------------------------------------

    print_section("U04 - SPEARMAN CORRELATION HEATMAP")
    for column in numeric_columns:
        if df[column].dtype.kind not in "biufc":
            continue
    correlation_df = numeric_df.corr(method="spearman")
    correlation_df.to_csv(
        TABLES_DIR / "03_spearman_correlation_matrix.csv"
    )

    figure, axis = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        correlation_df,
        cmap="vlag",
        vmin=-1,
        vmax=1,
        center=0,
        annot=False,
        square=True,
        linewidths=0.15,
        linecolor="white",
        cbar_kws={"label": "Spearman correlation coefficient"},
        ax=axis,
    )
    axis.set_title(
        "U04 - Spearman Correlation Matrix of Numerical Variables",
        fontsize=16,
        pad=16,
    )
    axis.tick_params(axis="x", rotation=90, labelsize=8)
    axis.tick_params(axis="y", rotation=0, labelsize=8)
    save_figure("U04_Correlation_Heatmap.png", figure)

    # --------------------------------------------------------
    # 8. U05 - TRANSACTION TIME DISTRIBUTION
    # --------------------------------------------------------

    print_section("U05 - TRANSACTION TIME DISTRIBUTION")
    time_valid = time_numeric.dropna()
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.hist(time_valid, bins=60, color=LEGITIMATE_COLOR, alpha=0.85)
    axis.set_xlabel("Elapsed Time (dataset units)")
    axis.set_ylabel("Transaction frequency")
    axis.set_title("U05 - Distribution of Transaction Time")
    axis.text(
        0.99,
        0.97,
        "Time is shown as elapsed dataset units; no local-time or time-zone interpretation is applied.",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        wrap=True,
    )
    save_figure("U05_Transaction_Time_Distribution.png", figure)

    # --------------------------------------------------------
    # 9. U06 - AMOUNT DISTRIBUTION BY CLASS
    # --------------------------------------------------------

    print_section("U06 - AMOUNT DISTRIBUTION BY CLASS")
    amount_by_class = boxplot_df.copy()
    amount_by_class["Amount Log1p"] = np.log1p(
        amount_by_class["Amount"].clip(lower=0)
    )
    log_amount_valid = amount_by_class["Amount Log1p"].dropna()
    bin_edges = np.histogram_bin_edges(log_amount_valid, bins=50)

    figure, axis = plt.subplots(figsize=(11, 6))
    for class_name, color in [
        ("Legitimate", LEGITIMATE_COLOR),
        ("Fraudulent", FRAUD_COLOR),
    ]:
        values = amount_by_class.loc[
            amount_by_class["Class"].eq(class_name),
            "Amount Log1p",
        ].dropna()
        axis.hist(
            values,
            bins=bin_edges,
            density=True,
            histtype="step",
            linewidth=2.2,
            color=color,
            label=class_name,
        )
    axis.set_xlabel("log1p(Transaction amount)")
    axis.set_ylabel("Normalised density")
    axis.set_title("U06 - Normalised Amount Distribution by Transaction Class")
    axis.legend(title="Transaction class")
    save_figure("U06_Amount_Distribution_By_Class.png", figure)

    # --------------------------------------------------------
    # 10. U07 - FEATURE CORRELATION WITH TARGET
    # --------------------------------------------------------

    print_section("U07 - SPEARMAN FEATURE CORRELATIONS WITH TARGET")
    predictor_columns = [column for column in df.columns if column != TARGET]
    predictor_correlations = {}
    for column in predictor_columns:
        if pd.api.types.is_numeric_dtype(df[column]):
            predictor_correlations[column] = df[[column, TARGET]].corr(
                method="spearman"
            ).iloc[0, 1]
    feature_target_df = pd.DataFrame({
        "Feature": list(predictor_correlations.keys()),
        "Spearman Correlation": list(predictor_correlations.values()),
    })
    feature_target_df["Absolute Correlation"] = (
        feature_target_df["Spearman Correlation"].abs()
    )
    feature_target_df = feature_target_df.sort_values(
        "Absolute Correlation", ascending=False
    )
    feature_target_df.to_csv(
        TABLES_DIR / "03_feature_target_correlations.csv", index=False
    )
    top_features = feature_target_df.head(15).sort_values(
        "Spearman Correlation"
    )
    display(top_features.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))

    figure, axis = plt.subplots(figsize=(12, 7))
    bar_colors = [
        LEGITIMATE_COLOR if value >= 0 else FRAUD_COLOR
        for value in top_features["Spearman Correlation"]
    ]
    axis.barh(
        top_features["Feature"],
        top_features["Spearman Correlation"],
        color=bar_colors,
    )
    axis.axvline(0, color="black", linewidth=1)
    axis.set_xlabel("Spearman correlation coefficient")
    axis.set_ylabel("Feature")
    axis.set_title(
        "U07 - Top 15 Predictors by Absolute Spearman Correlation with Class"
    )
    for index, value in enumerate(top_features["Spearman Correlation"]):
        axis.text(
            value,
            index,
            f"{value:.4f}",
            ha="left" if value >= 0 else "right",
            va="center",
            fontsize=9,
        )
    save_figure("U07_Feature_Correlation_With_Target.png", figure)

    # --------------------------------------------------------
    # 11. U08 - FRAUD RATE BY AMOUNT BAND
    # --------------------------------------------------------

    print_section("U08 - FRAUD RATE BY AMOUNT BAND")
    amount_bands = [
        "Amount = 0",
        "0 < Amount <= 10",
        "10 < Amount <= 50",
        "50 < Amount <= 100",
        "100 < Amount <= 250",
        "250 < Amount <= 500",
        "500 < Amount <= 1000",
        "Amount > 1000",
    ]
    amount_band_masks = [
        amount_numeric.eq(0),
        amount_numeric.gt(0) & amount_numeric.le(10),
        amount_numeric.gt(10) & amount_numeric.le(50),
        amount_numeric.gt(50) & amount_numeric.le(100),
        amount_numeric.gt(100) & amount_numeric.le(250),
        amount_numeric.gt(250) & amount_numeric.le(500),
        amount_numeric.gt(500) & amount_numeric.le(1000),
        amount_numeric.gt(1000),
    ]
    amount_band_rows = []
    for band, mask in zip(amount_bands, amount_band_masks):
        total = int(mask.sum())
        legitimate = int((mask & df[TARGET].eq(0)).sum())
        fraudulent = int((mask & df[TARGET].eq(1)).sum())
        unknown = int((mask & ~valid_mask).sum())
        amount_band_rows.append({
            "Amount Band": band,
            "Transaction Count": total,
            "Legitimate Count": legitimate,
            "Fraudulent Count": fraudulent,
            "Unknown or Missing Count": unknown,
            "Fraud Percentage (%)": percentage(fraudulent, total),
            "Low Sample": "Yes" if total < LOW_SAMPLE_THRESHOLD else "No",
        })
    amount_band_df = pd.DataFrame(amount_band_rows)
    display(amount_band_df.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    amount_band_df.to_csv(
        TABLES_DIR / "03_fraud_rate_by_amount_band.csv", index=False
    )

    figure, axis = plt.subplots(figsize=(13, 7))
    positions = np.arange(len(amount_band_df))
    bars = axis.bar(
        positions,
        amount_band_df["Fraud Percentage (%)"],
        color=[
            FRAUD_COLOR if value == "Yes" else LEGITIMATE_COLOR
            for value in amount_band_df["Low Sample"]
        ],
        alpha=0.85,
    )
    axis.axhline(
        overall_fraud_rate,
        color=OVERALL_COLOR,
        linestyle="--",
        linewidth=2,
        label=f"Overall fraud rate ({overall_fraud_rate:.4f}%)",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(
        amount_band_df["Amount Band"],
        rotation=30,
        ha="right",
    )
    axis.set_ylabel("Fraud percentage (%)")
    axis.set_xlabel("Transaction amount band")
    axis.set_title("U08 - Fraud Rate by Transaction Amount Band")
    axis.legend()
    for index, bar in enumerate(bars):
        label = (
            f"{amount_band_df.iloc[index]['Fraud Percentage (%)']:.4f}%\n"
            f"N={int(amount_band_df.iloc[index]['Transaction Count']):,}"
        )
        if amount_band_df.iloc[index]["Low Sample"] == "Yes":
            label += "\nLow sample"
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    save_figure("U08_Fraud_Rate_By_Amount_Band.png", figure)

    # --------------------------------------------------------
    # 12. U09 - FRAUD RATE BY ELAPSED TIME INTERVAL
    # --------------------------------------------------------

    print_section("U09 - FRAUD RATE BY ELAPSED TIME INTERVAL")
    time_valid_mask = time_numeric.notna()
    time_intervals = pd.cut(
        time_numeric[time_valid_mask],
        bins=12,
        include_lowest=True,
    )
    time_interval_rows = []
    time_interval_counts = time_intervals.value_counts(sort=False)
    time_fraud_counts = df.loc[time_valid_mask].assign(
        _TimeInterval=time_intervals
    ).groupby("_TimeInterval", observed=True)[TARGET].apply(
        lambda values: int(values.eq(1).sum())
    )
    time_legitimate_counts = df.loc[time_valid_mask].assign(
        _TimeInterval=time_intervals
    ).groupby("_TimeInterval", observed=True)[TARGET].apply(
        lambda values: int(values.eq(0).sum())
    )
    for interval in time_interval_counts.index:
        total = int(time_interval_counts.loc[interval])
        fraudulent = int(time_fraud_counts.get(interval, 0))
        legitimate = int(time_legitimate_counts.get(interval, 0))
        time_interval_rows.append({
            "Elapsed Time Interval": str(interval),
            "Transaction Count": total,
            "Legitimate Count": legitimate,
            "Fraudulent Count": fraudulent,
            "Unknown or Missing Count": int(total - legitimate - fraudulent),
            "Fraud Percentage (%)": percentage(fraudulent, total),
            "Low Sample": "Yes" if total < LOW_SAMPLE_THRESHOLD else "No",
        })
    time_interval_df = pd.DataFrame(time_interval_rows)
    display(time_interval_df.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    time_interval_df.to_csv(
        TABLES_DIR / "03_fraud_rate_by_time_interval.csv", index=False
    )

    figure, axis = plt.subplots(figsize=(13, 7))
    positions = np.arange(len(time_interval_df))
    bars = axis.bar(
        positions,
        time_interval_df["Fraud Percentage (%)"],
        color=[
            FRAUD_COLOR if value == "Yes" else LEGITIMATE_COLOR
            for value in time_interval_df["Low Sample"]
        ],
        alpha=0.85,
    )
    axis.axhline(
        overall_fraud_rate,
        color=OVERALL_COLOR,
        linestyle="--",
        linewidth=2,
        label=f"Overall fraud rate ({overall_fraud_rate:.4f}%)",
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(
        time_interval_df["Elapsed Time Interval"],
        rotation=35,
        ha="right",
    )
    axis.set_xlabel("Equal-width elapsed Time intervals")
    axis.set_ylabel("Fraud percentage (%)")
    axis.set_title("U09 - Fraud Rate by Elapsed Time Interval")
    axis.legend()
    for index, bar in enumerate(bars):
        label = (
            f"{time_interval_df.iloc[index]['Fraud Percentage (%)']:.4f}%\n"
            f"N={int(time_interval_df.iloc[index]['Transaction Count']):,}"
        )
        if time_interval_df.iloc[index]["Low Sample"] == "Yes":
            label += "\nLow sample"
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    save_figure("U09_Fraud_Rate_By_Time_Interval.png", figure)

    # --------------------------------------------------------
    # 13. U10 - FRAUD RATE BY AMOUNT QUANTILE
    # --------------------------------------------------------

    print_section("U10 - FRAUD RATE BY AMOUNT QUANTILE")
    quantile_series, quantile_boundaries = pd.qcut(
        amount_numeric,
        q=10,
        duplicates="drop",
        retbins=True,
    )
    quantile_df = pd.DataFrame({
        "Amount Quantile": quantile_series,
        "Class": df[TARGET],
    })
    quantile_groups = sorted(
        quantile_df["Amount Quantile"].dropna().unique(),
        key=lambda interval: interval.left,
    )
    quantile_rows = []
    for interval in quantile_groups:
        mask = quantile_df["Amount Quantile"].eq(interval)
        total = int(mask.sum())
        legitimate = int((mask & quantile_df["Class"].eq(0)).sum())
        fraudulent = int((mask & quantile_df["Class"].eq(1)).sum())
        unknown = int((mask & ~quantile_df["Class"].isin([0, 1])).sum())
        quantile_rows.append({
            "Amount Quantile": str(interval),
            "Transaction Count": total,
            "Legitimate Count": legitimate,
            "Fraudulent Count": fraudulent,
            "Unknown or Missing Count": unknown,
            "Fraud Percentage (%)": percentage(fraudulent, total),
        })
    quantile_summary_df = pd.DataFrame(quantile_rows)
    quantile_summary_df.insert(
        0,
        "Quantile Group Number",
        range(1, len(quantile_summary_df) + 1),
    )
    display(
        f"Number of quantile groups created: {len(quantile_summary_df)}"
    )
    display(quantile_summary_df.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    quantile_summary_df.to_csv(
        TABLES_DIR / "03_fraud_rate_by_amount_quantile.csv", index=False
    )

    figure, axis = plt.subplots(figsize=(13, 7))
    positions = np.arange(len(quantile_summary_df))
    bars = axis.bar(
        positions,
        quantile_summary_df["Fraud Percentage (%)"],
        color=LEGITIMATE_COLOR,
        alpha=0.85,
    )
    axis.axhline(
        overall_fraud_rate,
        color=OVERALL_COLOR,
        linestyle="--",
        linewidth=2,
        label=f"Overall fraud rate ({overall_fraud_rate:.4f}%)",
    )
    labels = [
        f"Q{int(row['Quantile Group Number'])}\n"
        f"N={int(row['Transaction Count']):,}"
        for _, row in quantile_summary_df.iterrows()
    ]
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_xlabel("Transaction amount quantile group")
    axis.set_ylabel("Fraud percentage (%)")
    axis.set_title(
        f"U10 - Fraud Rate by Amount Quantile "
        f"({len(quantile_summary_df)} groups created)"
    )
    axis.legend()
    for index, bar in enumerate(bars):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{quantile_summary_df.iloc[index]['Fraud Percentage (%)']:.4f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    save_figure("U10_Fraud_Rate_By_Amount_Quantile.png", figure)

    # --------------------------------------------------------
    # 14. EDA SUMMARY TABLE
    # --------------------------------------------------------

    print_section("EDA SUMMARY")
    eda_summary = pd.DataFrame({
        "Metric": [
            "Total Transactions",
            "Legitimate Transactions",
            "Fraudulent Transactions",
            "Missing Target Labels",
            "Unknown or Invalid Target Labels",
            "Overall Fraud Percentage",
            "Predictor Count",
            "Numerical Column Count",
            "Top Absolute Target Correlation",
            "Amount Quantile Groups Created",
            "Elapsed Time Interval Count",
        ],
        "Value": [
            len(df),
            legitimate_count,
            fraud_count,
            missing_target_count,
            unknown_target_count,
            overall_fraud_rate,
            len(predictor_columns),
            len(numeric_columns),
            (
                float(feature_target_df["Absolute Correlation"].max())
                if not feature_target_df.empty else np.nan
            ),
            len(quantile_summary_df),
            len(time_interval_df),
        ],
    })
    display(eda_summary.to_string(
        index=False, float_format=lambda value: f"{value:.6f}"
    ))
    eda_summary.to_csv(
        TABLES_DIR / "03_eda_summary.csv", index=False
    )

    # --------------------------------------------------------
    # 15. VALIDATION AND OUTPUT INVENTORY
    # --------------------------------------------------------

    print_section("OUTPUT VALIDATION")
    band_total = int(amount_band_df["Transaction Count"].sum())
    band_fraud_total = int(amount_band_df["Fraudulent Count"].sum())
    time_total = int(time_interval_df["Transaction Count"].sum())
    quantile_total = int(quantile_summary_df["Transaction Count"].sum())
    quantile_fraud_total = int(quantile_summary_df["Fraudulent Count"].sum())

    display(f"Original transaction total: {len(df):,}")
    display(f"Amount-band transaction total: {band_total:,}")
    display(f"Elapsed-time transaction total: {time_total:,}")
    display(f"Quantile transaction total: {quantile_total:,}")
    display(f"Original fraudulent total: {fraud_count:,}")
    display(f"Amount-band fraudulent total: {band_fraud_total:,}")
    display(f"Quantile fraudulent total: {quantile_fraud_total:,}")
    display(f"Missing target labels: {missing_target_count:,}")
    display(f"Unknown or invalid target labels: {unknown_target_count:,}")

    if band_total != len(df):
        raise AssertionError("Amount-band totals do not reconcile with the original data.")
    if quantile_total != int(amount_numeric.notna().sum()):
        raise AssertionError("Quantile totals do not reconcile with non-missing Amount values.")
    if band_fraud_total != fraud_count:
        raise AssertionError("Amount-band fraudulent totals do not reconcile.")
    if quantile_fraud_total != fraud_count:
        raise AssertionError("Quantile fraudulent totals do not reconcile.")
    if time_total != int(time_numeric.notna().sum()):
        raise AssertionError("Elapsed-time interval totals exclude missing Time values.")

    expected_graphs = [
        "U01_Class_Distribution.png",
        "U02_Transaction_Amount_Histogram.png",
        "U03_Transaction_Amount_Boxplot.png",
        "U04_Correlation_Heatmap.png",
        "U05_Transaction_Time_Distribution.png",
        "U06_Amount_Distribution_By_Class.png",
        "U07_Feature_Correlation_With_Target.png",
        "U08_Fraud_Rate_By_Amount_Band.png",
        "U09_Fraud_Rate_By_Time_Interval.png",
        "U10_Fraud_Rate_By_Amount_Quantile.png",
    ]
    expected_tables = [
        "03_class_distribution.csv",
        "03_amount_statistics_by_class.csv",
        "03_spearman_correlation_matrix.csv",
        "03_feature_target_correlations.csv",
        "03_fraud_rate_by_amount_band.csv",
        "03_fraud_rate_by_time_interval.csv",
        "03_fraud_rate_by_amount_quantile.csv",
        "03_eda_summary.csv",
    ]
    for filename in expected_graphs:
        path = FIGURES_DIR / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty graph: {filename}")
    for filename in expected_tables:
        path = TABLES_DIR / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty table: {filename}")

    print_section("GENERATED GRAPH FILENAMES")
    for filename in expected_graphs:
        display(filename)

    print_section("GENERATED CSV FILENAMES")
    for filename in expected_tables:
        display(filename)

    elapsed_seconds = time.perf_counter() - start_time
    print_section("EXECUTION SUMMARY")
    display(f"Total execution time: {elapsed_seconds:.2f} seconds")
    display(f"Output location: {OUTPUT_DIR}")
    display("All figures saved in: " + str(FIGURES_DIR))
    display("All tables saved in: " + str(TABLES_DIR))
    display("Validation completed successfully.")
    display("No records were removed, transformed or modified.")

    if os.name == "nt":
        os.startfile(str(OUTPUT_DIR))


# ============================================================
# 16. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    try:
        main()
    except Exception:
        display("\nERROR DURING EXECUTION")
        display(traceback.format_exc())
        raise
