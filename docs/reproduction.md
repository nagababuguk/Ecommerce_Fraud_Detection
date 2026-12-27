# LD7187 • Reproduction guide

FRAUD_DETECTORS_ML · Machine Learning on Cloud · Northumbria University London · 2026/27

Run from the repository root in a fresh private copy. Generated paths in the main analysis can be reused on later runs. Keep original evidence separately. The code and dependencies have received static checks. A complete clean installation and retraining have not been verified.

## Windows CPU setup

Use Python 3.13 (reported local version 3.13.14). These commands are for a new environment.

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python tools/verify_release.py
```

Keep the original platform pins for comparison. If a wheel is unavailable, document any change and check compatibility before interpreting fresh outputs. The checker does not execute project modules.

## University • 284,807 card transactions

Obtain the authorised university workbook separately. Put it at `University_Preliminary_Analysis/data/creditcard.xlsx` with worksheet `in`. Target: Class. Keep all rows, with duplicate groups confined to a single partition. Run numbered scripts 01–09 in order under `University_Preliminary_Analysis/scripts`. The following loop starts the full experiment, including training. Run only for an intentional reproduction.

```powershell
foreach ($i in 1..9) {
    $pattern = "University_Preliminary_Analysis/scripts/{0:D2}_*.py" -f $i
    $script = @(Get-ChildItem -Path $pattern -File)
    if ($script.Count -ne 1) { throw "Check $pattern" }
    & $python $script[0].FullName
    if ($LASTEXITCODE -ne 0) { throw "Stopped at $pattern" }
}
```

Steps 01–04 inspect and validate. Step 05 splits with seed 42. Steps 06–08 check scaling, derive training weights and add log1p(Amount) and the zero-amount flag. Step 09 evaluates the four models. The three tree models use unscaled inputs. The neural network uses training-fitted standardisation. Both branches have 32 predictors. The shared pipeline_paths.py resolves completed compatible upstream folders. For a specific run, consult the relevant script's argument definitions before selecting an explicit input. Keep manifests with their outputs. Never mix different splits.

Training / validation / test rows: 199,407 / 42,712 / 42,688. Fraud counts: 346 / 74 / 72. Select each cutoff by validation F1 and apply it at full precision to test scores. The table rounds for display.

| Model | Cutoff | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.6671 | 0.9138 | 0.7361 | 0.8154 | 0.9437 | 0.7895 |
| XGBoost | 0.9577 | 0.9464 | 0.7361 | 0.8281 | 0.9634 | 0.7772 |
| LightGBM | 1.0000 | 0.0612 | 0.8056 | 0.1138 | 0.8835 | 0.0500 |
| DNN | 0.9999 | 0.8621 | 0.6944 | 0.7692 | 0.9376 | 0.6697 |

[Full precision](../evidence/university/09_university_test_metrics.csv) · [Confusion counts](../evidence/university/09_confusion_matrix_counts.csv). LightGBM's threshold is exactly one. The inclusive rule flagged 947 transactions. Raw scores are unavailable for calibration analysis.

## Kaggle • two separate e-commerce files

Obtain the [source files](https://www.kaggle.com/datasets/shriyashjagtap/fraudulent-e-commerce-transactions) under their applicable terms. Put only Fraudulent_E-Commerce_Transaction_Data.csv and Fraudulent_E-Commerce_Transaction_Data_2.csv in the root data folder. Create models, outputs and figures if absent. Target: Is Fraudulent. The first file has 1,472,952 rows and the second has 23,634. Use the 22 transformed predictors and the original training-fitted transformations on both test samples.

Run scripts/01 through 09 in numerical order for inspection, preprocessing and weights, 10–17 for model fitting and candidate selection, 18–21 for cutoff selection, testing, timing and plots, and 22–25 for EDA and comparative experiments. Check each stage before continuing. File 2 is an additional test sample with overlapping dates. Keep University weights, thresholds and scores separate.

### Matched CPU benchmark

Script 08 writes the four arrays used by script 26. The notebook expects their full sizes. Script 26 samples 200,000 training records internally. Use the same four files in both environments. The following commands train models and should only be run for a new experiment.

```powershell
& $python scripts/26_cloud_benchmark.py --environment Local --data-dir outputs --output-dir outputs/cloud_comparison
Compress-Archive -Path outputs/X_Training.npy,outputs/y_Training.npy,outputs/X_Validation.npy,outputs/y_Validation.npy -DestinationPath cloud_benchmark_inputs.zip
```

Use the [cleaned Colab notebook](../notebooks/LD7187_Cloud_Fraud_Detection_Benchmark.ipynb) only with permission to use the data in Colab. Upload the ZIP first, then the trusted script from scripts/26_cloud_benchmark.py. Keep the archive private. Unpack Cloud results alongside Local results under outputs/cloud_comparison. Check the dataset fingerprints and settings before running scripts/27_local_cloud_comparison.py and scripts/28_final_results.py.

[Recorded Colab summary](../evidence/colab-summary.csv) comes from the original notebook display at its printed precision. Software and hardware differed between environments. The hosted benchmark used three training runs and five inference passes per run. University timings use one fit and median inference across five passes on a different test set.

## Publication

Keep transaction records, trained artefacts, unredacted logs, identifiers, reports and consent forms private. The example evidence consists of aggregate measurements only. Review any extra outputs manually, including image text and metadata. No installation, model run or publication occurs when checking the package.
