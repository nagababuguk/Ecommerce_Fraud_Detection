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

## Repository Structure

- scripts/ - Python implementation
- figures/ - Generated analytical visualisations
- outputs/ - Aggregate evaluation results
- requirements.txt - Python dependencies

Original datasets, model checkpoints and individual
prediction arrays are excluded from version control.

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
01 through 21.

Run all scripts individually and check the output
before proceeding to the next stage.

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

## Visualisations

The figures directory contains 20 generated figures,
including ROC curves, precision-recall curves,
confusion matrices, neural network learning curves
and computational benchmarking comparisons.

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

- Experiments were performed on local CPU hardware.
- Training times are based on single runs.
- Hyperparameter searches were limited.
- Additional test data overlaps the primary dataset
  in transaction dates.
- Peak memory measurements refer to baseline models.
- Monetary cloud computing costs were not measured.
- Results may vary across hardware and software environments.