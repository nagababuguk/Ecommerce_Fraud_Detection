# Benchmarking Tree-Based Ensembles and Deep Neural Networks for Transaction Fraud Detection

## LD7187 • FRAUD_DETECTORS_ML

[Reproduction guide](docs/reproduction.md) · [University test results](evidence/university/09_university_test_metrics.csv) · [Colab benchmark](notebooks/LD7187_Cloud_Fraud_Detection_Benchmark.ipynb)

This repository covers two fraud detection workflows. The University preliminary analysis uses 32 card-transaction predictors. The extended Kaggle comparison uses 22 transformed e-commerce predictors. Each workflow has its own splits, class weights and validation cutoffs. See the guide for the CPU environment, input locations, execution order and benchmark procedure. The existing Kaggle documentation follows.


**Module:** LD7187 – Machine Learning on Cloud
**University:** Northumbria University London
**Programme:** MSc Big Data and Data Science Technology with Advanced Practice
**Group:** FRAUD_DETECTORS_ML
**Tutor:** Bakkiam Deebak
**Academic year:** 2026/27

## 1. Project overview

This project compares Random Forest, XGBoost, LightGBM, and a PyTorch deep
neural network for highly imbalanced transaction-fraud classification. It
contains two separate analyses:

1. A University preliminary analysis of the 284,807-row credit-card fraud
   dataset.
2. An extended Kaggle analysis of fraudulent e-commerce transactions,
   including a primary internal test set, a separate external test set, and
   a matched local/cloud CPU benchmark.

Results from these datasets are reported separately; they are not pooled.

## 2. Research objectives

- Compare the predictive performance of three tree-based ensembles and a
  deep neural network.
- Study training-only preprocessing, engineered features, and approaches to
  class imbalance.
- Select classification thresholds on validation data and evaluate with
  held-out data.
- Compare local and hosted CPU performance under a matched benchmark setup.
- Report the limits of the measurements and the trade-offs between fraud
  detection and false positives.

## 3. Datasets and data access

### Kaggle e-commerce analysis

Download the two CSV files from the
[Fraudulent E-Commerce Transactions dataset](https://www.kaggle.com/datasets/shriyashjagtap/fraudulent-e-commerce-transactions)
and place them in the root `data` directory:

```text
data\Fraudulent_E-Commerce_Transaction_Data.csv
data\Fraudulent_E-Commerce_Transaction_Data_2.csv
```

The first dataset contains 1,472,952 transactions. It is split into training
(1,031,066), validation (220,943), and internal testing (220,943). The second
dataset contains 23,634 transactions and is kept as a separate external test
set. The target column is `Is Fraudulent`.

### University preliminary analysis

Obtain the University input workbook from its authorized source and place it
at:

```text
University_Preliminary_Analysis\data\creditcard.xlsx
```

The scripts expect worksheet `in`, 284,807 rows, and the fields `Time`,
`V1`–`V28`, `Amount`, and `Class`. The raw workbook is not included in Git.
The similarly shaped public
[Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
is provided as a dataset reference; confirm that the workbook you use is the
authorized project input and review the source's current terms.

Both raw datasets are excluded by [.gitignore](.gitignore). Users must obtain
them separately and provide the files at the paths above. Do not upload
personal, restricted, or assessment-only material.

## 4. Repository structure

```text
README.md
requirements.txt
data/                                # excluded source CSVs
scripts/                             # Kaggle workflow, scripts 01–28
outputs/                             # selected result tables plus generated data
figures/                             # 37 Kaggle-analysis figures
docs/reproduction.md                 # detailed execution and evidence guide
evidence/                            # curated aggregate result tables
notebooks/                           # Colab-compatible benchmark notebook
tools/verify_release.py              # read-only release checks
University_Preliminary_Analysis/
  data/                              # excluded creditcard.xlsx
  scripts/                           # University workflow, steps 01–09
    pipeline_paths.py                # run discovery and compatibility checks
  processed_data/                    # timestamped, excluded intermediates
  models/                            # timestamped, excluded models and scalers
  outputs/                           # generated run outputs, excluded from Git
```

The [Colab benchmark notebook](notebooks/LD7187_Cloud_Fraud_Detection_Benchmark.ipynb)
is included. It has no saved cell outputs. The separate HTML export and other
private or generated archives are excluded.

## 5. Technologies and Python dependencies

The workflows use Python, pandas, NumPy, scikit-learn, imbalanced-learn,
XGBoost, LightGBM, PyTorch, Matplotlib, Seaborn, Pillow, Joblib, and Psutil.
Pinned direct dependencies are listed in
[requirements.txt](requirements.txt); Python standard-library modules are
not listed there.

## 6. Installation instructions

Use Python 3.13.14 (the version recorded for the current Windows environment).
Run the following commands from the repository root in Windows PowerShell.
Create and activate a virtual environment as described in Section 7, then
install CPU PyTorch and the remaining project dependencies as described in
Section 8.

## 7. Virtual environment setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, allow it for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 8. PyTorch CPU installation and dependency check

The pinned `torch==2.15.0+cpu` wheel is available from the official PyTorch
CPU package index. Install it separately, then install the remaining pinned
requirements and check the environment:

```powershell
python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

For a fresh Google Colab runtime, use the same CPU index before installing
`requirements.txt`:

```text
%pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
%pip install -r requirements.txt
```

Restart the runtime if Colab asks for it after package changes.

## 9. University preliminary analysis

Run the University pipeline from the repository root in this order:

```powershell
python .\University_Preliminary_Analysis\scripts\01_data_inspection.py
python .\University_Preliminary_Analysis\scripts\02_data_quality.py
python .\University_Preliminary_Analysis\scripts\03_exploratory_analysis.py
python .\University_Preliminary_Analysis\scripts\04_data_preprocessing.py
python .\University_Preliminary_Analysis\scripts\05_dataset_splitting.py
python .\University_Preliminary_Analysis\scripts\06_feature_scaling.py
python .\University_Preliminary_Analysis\scripts\07_class_imbalance.py
python .\University_Preliminary_Analysis\scripts\08_feature_engineering.py
python .\University_Preliminary_Analysis\scripts\09_model_evaluation.py
```

The split is 199,407 training rows (346 fraud), 42,712 validation rows
(74 fraud), and 42,688 test rows (72 fraud). Duplicate groups are kept in a
single partition. Step 08 produces 32 modelling predictors; scaling and class
weights are fitted from training data only. Step 09 selects thresholds from
validation data and evaluates the frozen thresholds on the held-out test set.

The curated Step 09 test table is
[09_university_test_metrics.csv](evidence/university/09_university_test_metrics.csv),
with supporting
[confusion-matrix counts](evidence/university/09_confusion_matrix_counts.csv).
The original timestamped output folders remain local and are excluded from
Git; a new run will use a different timestamp.

### Run selection

[pipeline_paths.py](University_Preliminary_Analysis/scripts/pipeline_paths.py)
selects the latest successfully completed compatible upstream run when no run
ID is supplied. It checks completion evidence, required artifacts, feature
names, expected partitions and class counts, and run provenance. Incomplete or
incompatible runs are rejected rather than combined. Timestamped output
folders are preserved.

To select a specific upstream run, pass its timestamp suffix (format
`YYYYMMDD_HHMMSS`):

```powershell
python .\University_Preliminary_Analysis\scripts\04_data_preprocessing.py --quality-run <quality-run-id>
python .\University_Preliminary_Analysis\scripts\05_dataset_splitting.py --preprocessing-run <preprocessing-run-id>
python .\University_Preliminary_Analysis\scripts\06_feature_scaling.py --split-run <split-run-id>
python .\University_Preliminary_Analysis\scripts\07_class_imbalance.py --split-run <split-run-id>
python .\University_Preliminary_Analysis\scripts\08_feature_engineering.py --split-run <split-run-id>
python .\University_Preliminary_Analysis\scripts\09_model_evaluation.py --split-run <split-run-id> --imbalance-run <imbalance-run-id> --feature-run <feature-run-id>
```

Omit an option to use automatic discovery. A requested run must be complete
and compatible. These commands document the pipeline; the complete University
analysis was not rerun as part of this documentation update.

## 10. Kaggle extended analysis

The root `scripts` directory contains the separate 28-script Kaggle workflow.
It evaluates the primary dataset's internal test split and the 23,634-row
external dataset independently. The final model metrics are saved in
[Final_Model_Evaluation.csv](outputs/Final_Model_Evaluation.csv), with
dataset-specific tables in
[Internal_Test_Results.csv](outputs/Internal_Test_Results.csv) and
[External_Test_Results.csv](outputs/External_Test_Results.csv).

## 11. Data preprocessing and feature engineering

The Kaggle workflow inspects and validates the input CSVs, checks duplicates,
explores the data, cleans and prepares the splits, then fits numerical and
categorical transformations on the training data. The saved transformation
summary records 13 original model inputs and 22 transformed features, with
zero missing or infinite transformed values in each saved partition. See
[Feature_Transformation_Summary.csv](outputs/Feature_Transformation_Summary.csv).

The University workflow is a separate preprocessing path for the `Class`
target and the `Time`, `V1`–`V28`, and `Amount` variables. Its engineered
predictor set must not be confused with the Kaggle workflow's 22 transformed
features.

## 12. Class imbalance handling

The Kaggle comparison uses an unweighted baseline, training-only class
weighting, random undersampling, and random oversampling. The saved metrics
show the expected precision/recall trade-off:

| Strategy | Recall | F1 | Average precision |
|---|---:|---:|---:|
| Unweighted baseline | 0.1529 | 0.2562 | 0.3834 |
| Class weighting | 0.6979 | 0.2461 | 0.3832 |
| Random undersampling | 0.3984 | 0.4016 | 0.3850 |
| Random oversampling | 0.3980 | 0.4015 | 0.3853 |

These are the values in
[Class_Imbalance_Comparison.csv](outputs/Class_Imbalance_Comparison.csv);
they are not University-dataset results.

## 13. Model training and hyperparameter tuning

The Kaggle scripts train Random Forest, XGBoost, LightGBM, and a PyTorch deep
neural network. Separate optimization scripts are provided for each model.
The University Step 09 run also records the fitted model parameters in its
timestamped output folder. Model checkpoints, scalers, and prediction arrays
are excluded from Git; rerun the preceding preparation and training stages to
recreate them.

## 14. Validation and threshold optimisation

The Kaggle threshold-optimization script selects each model's F1-maximizing
cutoff using validation predictions. The saved cutoffs are then frozen for
both Kaggle test evaluations. The University workflow independently selects
thresholds using its validation partition. Test labels are not used to select
thresholds. See the saved
[threshold optimization results](outputs/Threshold_Optimisation_Results.csv).

## 15. Model evaluation metrics

The project reports accuracy, balanced accuracy, precision, recall,
specificity, F1, ROC-AUC, average precision (area under the precision-recall
curve), Matthews correlation coefficient, confusion-matrix counts, and
inference measurements. With rare fraud, accuracy alone can be misleading;
interpret recall, precision, F1, and average precision together.

## 16. Local versus Google Colab CPU benchmarking

Script `26_cloud_benchmark.py` accepts `--environment`, `--data-dir`, and
`--output-dir`. It uses the same SHA-256-checked input arrays, samples 200,000
training rows with seed 42, uses 220,943 validation rows, and runs three
training repetitions and five inference repetitions per model. Script
`27_local_cloud_comparison.py` verifies the environment metadata and result
counts before comparing them. The saved measurements are:

| Model | Local mean training (s) | Cloud mean training (s) | Local median inference (s) | Cloud median inference (s) | Local AP | Cloud AP |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 14.00 | 29.20 | 2.166 | 2.943 | 0.3477 | 0.3511 |
| XGBoost | 2.47 | 3.86 | 0.200 | 0.483 | 0.3801 | 0.3803 |
| LightGBM | 1.48 | 3.61 | 1.242 | 1.839 | 0.3796 | 0.3796 |
| Deep Neural Network | 50.12 | 88.35 | 0.072 | 0.142 | 0.3681 | 0.3681 |

Training times are means over three runs. The local environment was Windows
with a six-physical-core AMD CPU and 15.36 GiB RAM; the recorded cloud
environment was Linux with a one-physical-core Intel Xeon CPU and 12.67 GiB
RAM. Both used two configured workers. Their Python package versions also
differed, so these timings are not a hardware-only comparison. The stored
cloud metadata identifies Linux/Xeon but does not itself record whether the
historical Cloud run used Colab. The included
[Colab benchmark notebook](notebooks/LD7187_Cloud_Fraud_Detection_Benchmark.ipynb)
provides a runnable hosted workflow and contains no saved cell outputs.
The source comparison table is
[Local_Cloud_Comparison.csv](outputs/cloud_comparison/Local_Cloud_Comparison.csv).

From a clean local working copy, run the local benchmark:

```powershell
python .\scripts\26_cloud_benchmark.py --environment Local --data-dir .\outputs --output-dir .\outputs\cloud_comparison
```

In Colab, first make the four generated arrays
`X_Training.npy`, `y_Training.npy`, `X_Validation.npy`, and
`y_Validation.npy` available in the chosen data directory. They are produced
by Kaggle step 08 and are not committed. Then run:

```text
!python scripts/26_cloud_benchmark.py --environment Cloud --data-dir /content/Ecommerce_Fraud_Detection/outputs --output-dir /content/Ecommerce_Fraud_Detection/outputs/cloud_comparison
```

Copy the four `Cloud_*` benchmark and environment files into the local
`outputs\cloud_comparison` folder, preserving the corresponding `Local_*`
files, then run:

```powershell
python .\scripts\27_local_cloud_comparison.py
python .\scripts\28_final_results.py
```

The benchmark writes named files into the selected output directory; back up
existing evidence or use a clean working copy before rerunning it.

## 17. Experimental results

### University dataset — held-out test results

The following table is from the separate 42,688-row University test
partition (72 fraud cases). Cutoffs were selected on the University
validation partition.

| Model | Validation-selected cutoff | Test recall | Test F1 | Test ROC-AUC | Test AP |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.6671 | 0.7361 | 0.8154 | 0.9437 | 0.7895 |
| XGBoost | 0.9577 | 0.7361 | 0.8281 | 0.9634 | 0.7772 |
| LightGBM | 1.0000 | 0.8056 | 0.1138 | 0.8835 | 0.0500 |
| Deep Neural Network | 0.9999 | 0.6944 | 0.7692 | 0.9376 | 0.6697 |

The curated
[University test metrics](evidence/university/09_university_test_metrics.csv)
and [confusion-matrix counts](evidence/university/09_confusion_matrix_counts.csv)
are separate from all Kaggle results.

| Model | Training time (s) | Test inference median (s) |
|---|---:|---:|
| Random Forest | 17.770 | 0.1974 |
| XGBoost | 2.664 | 0.0422 |
| LightGBM | 2.330 | 0.2116 |
| Deep Neural Network | 62.170 | 0.0363 |

The full-precision values are in the curated
[University timing table](evidence/university/09_training_inference_times.csv).

### Kaggle datasets — held-out test results

`Internal_Test` is the 220,943-row hold-out from the primary dataset.
`External_Test` is the separate 23,634-row dataset. Values below are from
[Final_Model_Evaluation.csv](outputs/Final_Model_Evaluation.csv); each
dataset is evaluated independently with the validation-selected model
threshold.

| Dataset | Model | Recall | F1 | ROC-AUC | AP |
|---|---|---:|---:|---:|---:|
| Internal test | Random Forest | 0.3830 | 0.3961 | 0.8123 | 0.3606 |
| Internal test | XGBoost | 0.3847 | 0.4009 | 0.8189 | 0.3831 |
| Internal test | LightGBM | 0.3860 | 0.4012 | 0.8190 | 0.3832 |
| Internal test | Deep Neural Network | 0.3839 | 0.3956 | 0.8162 | 0.3788 |
| External test | Random Forest | 0.4034 | 0.4136 | 0.8227 | 0.3807 |
| External test | XGBoost | 0.4018 | 0.4133 | 0.8268 | 0.3991 |
| External test | LightGBM | 0.4051 | 0.4161 | 0.8261 | 0.3971 |
| External test | Deep Neural Network | 0.3961 | 0.4008 | 0.8238 | 0.3877 |

Three-fold stratified cross-validation used a 200,000-record sample. Mean
F1/AP were 0.3524/0.3475 for Random Forest, 0.2555/0.3784 for XGBoost,
0.2593/0.3757 for LightGBM, and 0.2382/0.3604 for the neural network.
Feature-ablation results report ROC-AUC between 0.8161 and 0.8163 and AP
between 0.3832 and 0.3834. See
[cross-validation results](outputs/Cross_Validation_Summary.csv) and
[feature-ablation results](outputs/Feature_Ablation_Results.csv).

Available figures include the
[Kaggle ROC curves](figures/Figure_14_Comparative_ROC_Curves.png),
[precision-recall curves](figures/Figure_15_Comparative_PR_Curves.png),
[internal-test confusion matrices](figures/Figure_16_Internal_Test_Confusion_Matrices.png),
[external-test confusion matrices](figures/Figure_17_External_Test_Confusion_Matrices.png),
[local/cloud training-time comparison](figures/Figure_33_Local_Cloud_Training_Time.png),
[local/cloud inference-time comparison](figures/Figure_34_Local_Cloud_Inference_Time.png),
and the
other figures in the
[root figures directory](figures/).

## 18. Reproducibility and execution order

Run commands from the repository root after installing dependencies and
placing the required datasets:

1. Run University scripts `01_data_inspection.py` through
   `09_model_evaluation.py` in numeric order, as shown in Section 9.
2. Run Kaggle scripts `01`–`25` in numeric order. Their execution stages are:
   - `01_data_inspection.py`–`08_feature_transformation.py`: data checks,
     cleaning, splitting, and feature transformation.
   - `09_class_imbalance.py`–`17_dnn_optimisation.py`: imbalance analysis,
     four models, and model-specific optimization.
   - `18_threshold_optimisation.py`–`21_comparative_visualisations.py`:
     validation thresholds, held-out evaluation, timing, and plots.
   - `22_advanced_eda.py`–`25_feature_ablation.py`: additional EDA,
     imbalance comparison, cross-validation, and ablation.
3. Run `26_cloud_benchmark.py` once for `Local` and once for `Cloud`, with
   matched input arrays and the corresponding environment output.
4. Put the local and cloud result files together in
   `outputs\cloud_comparison`, then run
   `27_local_cloud_comparison.py` and `28_final_results.py`.

See the [detailed reproduction guide](docs/reproduction.md). The University
scripts use project-relative paths and dynamically discover
completed upstream runs, or accept explicit run IDs. Kaggle and University
outputs are timestamped or generated under their respective project
directories. Only lightweight run-selection and compatibility checks have
been performed for the path resolver; this README does not claim that a
complete end-to-end rerun has been verified.

## 19. Generated outputs

The repository includes selected aggregate CSV results, curated University
tables in `evidence/university/`, and 37 Kaggle figures.
The scripts also generate intermediate datasets, NumPy arrays, model
checkpoints, scalers, logs, and timestamped University results. Raw data,
processed dataset files, model artifacts, prediction arrays, archives, and
private assessment materials are excluded by [.gitignore](.gitignore).
Regenerate excluded artifacts by running the relevant workflow stages; do
not expect them to be present in a fresh clone.

## 20. Limitations

- The fraud class is rare; accuracy can conceal poor fraud detection.
- The University LightGBM test result at its validation-selected cutoff
  illustrates that a high recall does not guarantee a useful F1 or AP.
- The Kaggle external dataset is separate, but the project notes overlap in
  transaction dates with the primary data; it should not be interpreted as
  fully independent temporal validation.
- Cross-validation and matched cloud benchmarking use a 200,000-record
  training sample rather than the full primary training partition.
- Local and cloud hardware and package versions differed. The benchmark
  measures CPU execution and does not measure monetary cloud charges.
- Results can vary with data versions, dependency versions, hardware, and
  runtime conditions. A full fresh reproduction has not been performed as
  part of this documentation update.

## 21. Data privacy and responsible AI

Do not commit raw or processed transaction records, credentials, personal
identifiers, signatures, signed peer-assessment forms, private reports, or
confidential University materials. Review the dataset publisher's license
and institutional requirements before sharing any source data.

These models are experimental and are not validated for production fraud
decisions. False positives can affect legitimate customers, while false
negatives can allow fraudulent transactions. Any operational use would
require appropriate human oversight, privacy review, bias and robustness
testing, monitoring, and an appeal process.

## 22. Group contributors

- Srikari Kompalli
- Akshara Nadukuta
- Naga Babu Goudaperu
- Rahul Belide

No student IDs, personal email addresses, or signatures are published here.

## 23. Dataset and software references

- Shriyash Jagtap,
  [Fraudulent E-Commerce Transactions](https://www.kaggle.com/datasets/shriyashjagtap/fraudulent-e-commerce-transactions),
  Kaggle. Consult the current dataset page for licensing and attribution.
- MLG-ULB,
  [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
  Kaggle. Consult the current dataset page for licensing and attribution.
- [Python documentation](https://docs.python.org/3/),
  [pandas](https://pandas.pydata.org/docs/),
  [NumPy](https://numpy.org/doc/),
  [scikit-learn](https://scikit-learn.org/stable/),
  [imbalanced-learn](https://imbalanced-learn.org/stable/),
  [XGBoost](https://xgboost.readthedocs.io/),
  [LightGBM](https://lightgbm.readthedocs.io/),
  and [PyTorch](https://pytorch.org/docs/).
- [Google Colab](https://colab.research.google.com/) is a hosted runtime for
  the included
  [benchmark notebook](notebooks/LD7187_Cloud_Fraud_Detection_Benchmark.ipynb).
