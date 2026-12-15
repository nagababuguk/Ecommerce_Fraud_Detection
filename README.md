# E-Commerce Fraud Detection

## Project Overview

Benchmarking tree-based ensemble algorithms against a
Deep Neural Network for fraudulent e-commerce transaction
classification under class imbalance.

## Academic Information

- University: Northumbria University London
- Programme: MSc Big Data and Data Science Technology
  with Advanced Practice
- Module: LD7187 - Machine Learning on Cloud

## Machine Learning Models

- Random Forest
- XGBoost
- LightGBM
- Deep Neural Network (PyTorch)

## Dataset

- Primary dataset: 1,472,952 transactions
- Additional dataset: 23,634 transactions
- Total transactions: 1,496,586
- Original variables: 16
- Transformed predictive features: 22
- Target variable: Is Fraudulent

Dataset source: [Fraudulent E-Commerce Transactions](https://www.kaggle.com/datasets/shriyashjagtap/fraudulent-e-commerce-transactions)
by Shriyash Jagtap.

The dataset is listed under the MIT License on Kaggle.
The datasets are not included in this repository. Review
the source page for current licensing terms before use.

Place the following files inside the data directory:

- Fraudulent_E-Commerce_Transaction_Data.csv
- Fraudulent_E-Commerce_Transaction_Data_2.csv

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- PyTorch
- Matplotlib
- Seaborn
- Joblib
- Psutil
- Git and GitHub

## Experimental Methodology

1. Dataset inspection
2. Data quality assessment
3. Duplicate and overlap analysis
4. Exploratory data analysis
5. Data cleaning and feature engineering
6. Stratified dataset splitting (70/15/15)
7. Training-only preprocessing
8. Class-weighted learning
9. Baseline model development
10. Hyperparameter optimisation
11. Validation-based threshold optimisation
12. Held-out model evaluation
13. Computational benchmarking
14. Comparative visualisation
15. Advanced exploratory analysis
16. Class-imbalance strategy comparison
17. Stratified three-fold cross-validation
18. Feature ablation
19. Matched local-cloud benchmarking
20. Consolidated result and evidence indexing

## Repository Structure

- scripts/ - 28 numbered Python experiments
- figures/ - 37 generated analytical visualisations
- outputs/ - Aggregate evaluation results and benchmark summaries
- outputs/cloud_comparison/ - Matched local and cloud benchmark evidence
- requirements.txt - Python dependencies

Original datasets, model checkpoints and individual
prediction arrays, ZIP archives and credentials are excluded
from version control.

## Installation

Tested environment: Windows 11, Python 3.13.14.

Create a virtual environment:

    python -m venv .venv

Activate the environment in PowerShell:

    .\.venv\Scripts\Activate.ps1

Install the CPU version of PyTorch:

    python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu

Install the remaining dependencies:

    python -m pip install -r requirements.txt

Check dependency compatibility:

    python -m pip check

## Reproducing the Experiments

Create the required directories if they do not exist:

    data, models, outputs, figures

Place the original datasets in the data directory.

Execute the numbered Python scripts sequentially from
01 through 28. Scripts 22-28 add advanced EDA, imbalance
comparisons, cross-validation, feature ablation, matched
local/cloud benchmarking and consolidated evidence.

Run all scripts individually and check the output
before proceeding to the next stage.

The matched benchmark uses scripts 26 and 27. Run script 26
once per environment with `--environment Local` or
`--environment Cloud`, using the corresponding matched data
and output directories, then run script 27 to validate and
compare the environment summaries. Script 28 checks the
result files and creates the final evidence index.

## Evaluation Metrics

- Accuracy
- Balanced accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average precision
- Matthews correlation coefficient
- Training time
- Median inference time
- Peak sampled memory
- Model storage size
- Batch inference throughput

## Experimental Results

Detailed aggregate measurements are available in:

- outputs/Final_Model_Evaluation.csv
- outputs/Computational_Benchmark_Summary.csv
- outputs/Threshold_Optimisation_Results.csv
- outputs/Consolidated_Academic_Results.csv
- outputs/Class_Imbalance_Comparison.csv
- outputs/Cross_Validation_Fold_Results.csv
- outputs/Cross_Validation_Summary.csv
- outputs/Feature_Ablation_Results.csv
- outputs/cloud_comparison/Local_Benchmark_Summary.csv
- outputs/cloud_comparison/Cloud_Benchmark_Summary.csv
- outputs/cloud_comparison/Local_Cloud_Comparison.csv

The unweighted baseline had 15.3% fraud recall and an F1 score
of 0.256. Class weighting raised recall to 69.8% (F1 0.246);
random under- and oversampling produced F1 scores of 0.402
and average precision of 0.385. These results illustrate the
precision/recall trade-off under the approximately 5.0% fraud
rate in the training data.

Three-fold stratified cross-validation on a 200,000-record
sample produced mean F1 / average precision of 0.352 / 0.348
for Random Forest, 0.256 / 0.378 for XGBoost, 0.259 / 0.376
for LightGBM, and 0.238 / 0.360 for the Deep Neural Network.
In feature ablation, the tested configurations had ROC-AUC
values from 0.8161 to 0.8163 and average precision from
0.3832 to 0.3834.

### Matched local-cloud benchmark

The local and cloud runs used the same dataset fingerprint,
200,000 training records, 220,943 validation records, two CPU
workers, three training repetitions per model and five
inference repetitions (12 training runs and 60 inference runs
per environment). The environments were not identical: local
hardware was a 6-core AMD CPU with 15.36 GiB RAM; cloud
hardware was a 1-core Intel Xeon CPU with 12.67 GiB RAM.
Software package versions also differed, so timing differences
should be interpreted in that context. Monetary cloud costs
were not measured.

| Model | Local mean training (s) | Cloud mean training (s) | Local / cloud median inference (s) | Local / cloud average precision |
|---|---:|---:|---:|---:|
| Random Forest | 14.00 | 29.20 | 2.166 / 2.943 | 0.348 / 0.351 |
| XGBoost | 2.47 | 3.86 | 0.200 / 0.483 | 0.380 / 0.380 |
| LightGBM | 1.48 | 3.61 | 1.242 / 1.839 | 0.380 / 0.380 |
| Deep Neural Network | 50.12 | 88.35 | 0.072 / 0.142 | 0.368 / 0.368 |

## Visualisations

The figures directory contains 37 generated figures,
including ROC and precision-recall curves, confusion matrices,
neural network learning curves, advanced EDA, class-imbalance
and feature-ablation comparisons, and local-cloud training,
inference, predictive-performance, memory and throughput
comparisons.

## Computational Environment

- Operating system: Windows 11
- Processor: AMD 64-bit
- Physical CPU cores: 6
- System RAM: 15.36 GiB
- Model workers: 4
- Computing device: CPU
- Random seed: 42
- Repeated inference measurements: 5

## Limitations

- The main model experiments used local CPU hardware; a
  matched subset was benchmarked in local and cloud CPU
  environments.
- Main-experiment training times are based on single runs;
  matched benchmark times use three repetitions per model
  and environment.
- Hyperparameter searches were limited.
- Additional test data overlaps the primary dataset
  in transaction dates.
- Peak memory measurements refer to baseline models.
- Monetary cloud computing costs were not measured.
- Local and cloud hardware and software versions differ.
- Results may vary across hardware and software environments.