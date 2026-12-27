"""Path and run-selection helpers for the University analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from typing import Any, Callable, Iterable

import pandas as pd


EXPECTED_PARTITIONS = {
    "Training": (199407, 346),
    "Validation": (42712, 74),
    "Testing": (42688, 72),
}
EXPECTED_COLUMNS = [
    "Time",
    *(f"V{index}" for index in range(1, 29)),
    "Amount",
    "Class",
]
RUN_ID_PATTERN = re.compile(r"^\d{8}_\d{6}$")
SPLIT_RUN_PATTERN = re.compile(r"05_dataset_splitting_(\d{8}_\d{6})")


class RunSelectionError(FileNotFoundError):
    """Raised when no complete, compatible upstream run can be selected."""


@dataclass(frozen=True)
class CompletedRun:
    stage: str
    run_id: str
    output_dir: Path
    artifact_dir: Path


@dataclass(frozen=True)
class EvaluationRuns:
    split: CompletedRun
    imbalance: CompletedRun
    features: CompletedRun


def new_run_timestamp(
    project_root: Path,
    stage: str,
    artifact_roots: Iterable[str] = (),
    *,
    nested_output: bool = False,
) -> str:
    """Choose a timestamp suffix unused by this stage's output/artifact paths."""
    now = datetime.now()
    roots = tuple(artifact_roots)
    for offset in range(3600):
        run_id = (now + timedelta(seconds=offset)).strftime("%Y%m%d_%H%M%S")
        output_dir = (
            project_root / "outputs" / stage / run_id
            if nested_output
            else project_root / "outputs" / f"{stage}_{run_id}"
        )
        artifact_dirs = [
            project_root / root / f"{stage}_{run_id}" for root in roots
        ]
        if not output_dir.exists() and not any(
            path.exists() for path in artifact_dirs
        ):
            return run_id
    raise FileExistsError(
        f"Could not allocate a new timestamped run directory for {stage}."
    )


def write_completion_manifest(
    project_root: Path,
    output_dir: Path,
    stage: str,
    run_id: str,
    input_runs: dict[str, str | None],
) -> Path:
    """Write provenance only after a stage has verified its outputs."""
    manifest_path = output_dir / "pipeline_run.json"
    payload = {
        "stage": stage,
        "run_id": run_id,
        "status": "complete",
        "input_runs": input_runs,
        "output_directory": output_dir.relative_to(project_root).as_posix(),
    }
    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    return manifest_path


def _validate_run_id(run_id: str, stage: str) -> None:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise RunSelectionError(
            f"Invalid {stage} run ID {run_id!r}; expected YYYYMMDD_HHMMSS."
        )


def _validate_completion_manifest(run: CompletedRun) -> None:
    path = run.output_dir / "pipeline_run.json"
    if not path.is_file():
        return
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid completion manifest: {path}: {error}") from error
    if (
        manifest.get("stage") != run.stage
        or manifest.get("run_id") != run.run_id
        or manifest.get("status") != "complete"
    ):
        raise ValueError(f"Completion manifest does not match run: {path}")


def find_completed_runs(
    project_root: Path,
    stage: str,
    artifact_root: str,
    required_artifacts: Iterable[str],
    success_marker: str,
    *,
    run_id: str | None = None,
    validator: Callable[[CompletedRun], None] | None = None,
) -> list[CompletedRun]:
    """Return valid runs newest-first, skipping incomplete or incompatible runs."""
    output_root = project_root / "outputs"
    if run_id is not None:
        _validate_run_id(run_id, stage)
        candidate_ids = [run_id]
    elif output_root.is_dir():
        prefix = f"{stage}_"
        candidate_ids = sorted(
            (
                path.name[len(prefix):]
                for path in output_root.glob(f"{prefix}*")
                if path.is_dir()
                and RUN_ID_PATTERN.fullmatch(path.name[len(prefix):])
            ),
            reverse=True,
        )
    else:
        candidate_ids = []

    completed: list[CompletedRun] = []
    failures: list[str] = []
    for candidate_id in candidate_ids:
        output_dir = output_root / f"{stage}_{candidate_id}"
        artifact_dir = (
            output_dir
            if artifact_root == "outputs"
            else project_root / artifact_root / f"{stage}_{candidate_id}"
        )
        run = CompletedRun(stage, candidate_id, output_dir, artifact_dir)
        try:
            log_path = output_dir / f"{stage[:2]}_terminal_output.txt"
            if not log_path.is_file():
                raise FileNotFoundError(f"completion log not found: {log_path}")
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            if success_marker.casefold() not in log_text.casefold():
                raise ValueError(
                    f"completion marker {success_marker!r} is absent from {log_path}"
                )
            for name in required_artifacts:
                path = artifact_dir / name
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(
                        f"required artifact is missing or empty: {path}"
                    )
            _validate_completion_manifest(run)
            if validator is not None:
                validator(run)
            completed.append(run)
        except (OSError, ValueError, KeyError, TypeError, AssertionError) as error:
            failures.append(f"{candidate_id}: {error}")
            if run_id is not None:
                raise RunSelectionError(
                    f"Requested {stage} run {candidate_id} is incomplete or "
                    f"incompatible: {error}"
                ) from error

    if run_id is not None and not completed:
        raise RunSelectionError(
            f"Requested {stage} run {run_id} was not found under {output_root}."
        )
    if not completed and failures:
        detail = "; ".join(failures[:3])
        raise RunSelectionError(
            f"No complete compatible {stage} run was found. "
            f"Checked: {detail}"
        )
    return completed


def _read_table(path: Path, **kwargs: Any) -> pd.DataFrame:
    try:
        return pd.read_csv(path, **kwargs)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        raise ValueError(f"Could not read required run artifact {path}: {error}") from error


def _read_target_counts(path: Path) -> tuple[int, int]:
    header = _read_table(path, compression="gzip", nrows=0)
    if list(header.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected partition feature names or order: {path}")
    target = _read_table(path, compression="gzip", usecols=["Class"])["Class"]
    if target.isna().any() or not target.isin([0, 1]).all():
        raise ValueError(f"Invalid or missing target labels in {path}")
    return len(target), int(target.eq(1).sum())


def _validate_quality_run(run: CompletedRun) -> None:
    summary = _read_table(run.artifact_dir / "02_data_quality_summary.csv")
    if not {"Metric", "Value"}.issubset(summary.columns):
        raise ValueError("quality summary must contain Metric and Value columns")
    values = dict(zip(summary["Metric"], summary["Value"]))
    if values.get("Total Records") != "284,807":
        raise ValueError("quality summary is for an incompatible row count")
    if values.get("Total Columns") != "31":
        raise ValueError("quality summary is for an incompatible column count")
    log = (run.output_dir / "02_terminal_output.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    if "creditcard.xlsx" not in log:
        raise ValueError("quality run does not identify creditcard.xlsx as its input")


def _validate_preprocessing_run(run: CompletedRun) -> None:
    dataset_path = run.artifact_dir / "04_validated_creditcard.csv.gz"
    metadata_path = run.artifact_dir / "04_duplicate_group_metadata.csv.gz"
    expected_header = _read_table(dataset_path, compression="gzip", nrows=0)
    if list(expected_header.columns) != EXPECTED_COLUMNS:
        raise ValueError("preprocessed dataset has unexpected columns")
    target = _read_table(
        dataset_path, compression="gzip", usecols=["Class"]
    )["Class"]
    if len(target) != 284807 or int(target.eq(1).sum()) != 492:
        raise ValueError("preprocessed dataset row or class counts do not match")
    metadata = _read_table(metadata_path, compression="gzip")
    required = {"Dataset_Row_Number", "Duplicate_Group_ID"}
    if not required.issubset(metadata.columns) or len(metadata) != 284807:
        raise ValueError("preprocessing duplicate metadata is incomplete")
    if metadata["Dataset_Row_Number"].duplicated().any():
        raise ValueError("preprocessing metadata contains duplicate row IDs")
    if metadata["Duplicate_Group_ID"].isna().any():
        raise ValueError("preprocessing metadata contains missing group IDs")
    if metadata["Duplicate_Group_ID"].nunique() != 283726:
        raise ValueError("preprocessing duplicate-group count is incompatible")


def _validate_split_run(run: CompletedRun) -> None:
    metadata = _read_table(
        run.artifact_dir / "05_split_metadata.csv.gz",
        compression="gzip",
    )
    required = {"Original_Row_ID", "Duplicate_Group_ID", "Assigned_Split"}
    if not required.issubset(metadata.columns) or len(metadata) != 284807:
        raise ValueError("split metadata is incomplete or has an invalid row count")
    if metadata["Original_Row_ID"].isna().any() or metadata[
        "Original_Row_ID"
    ].duplicated().any():
        raise ValueError("split metadata has missing or duplicate original row IDs")
    if metadata["Duplicate_Group_ID"].isna().any():
        raise ValueError("split metadata has missing duplicate-group IDs")
    if set(metadata["Assigned_Split"]) != set(EXPECTED_PARTITIONS):
        raise ValueError("split metadata has unexpected partition labels")

    for partition, (expected_rows, expected_fraud) in EXPECTED_PARTITIONS.items():
        assigned = metadata.loc[metadata["Assigned_Split"].eq(partition)]
        if len(assigned) != expected_rows:
            raise ValueError(
                f"{partition} metadata row count is {len(assigned)}, "
                f"expected {expected_rows}"
            )
        partition_file = {
            "Training": "05_train.csv.gz",
            "Validation": "05_validation.csv.gz",
            "Testing": "05_test.csv.gz",
        }[partition]
        dataset_path = run.artifact_dir / partition_file
        rows, fraud = _read_target_counts(dataset_path)
        if (rows, fraud) != (expected_rows, expected_fraud):
            raise ValueError(
                f"{partition} partition counts are {(rows, fraud)}, "
                f"expected {(expected_rows, expected_fraud)}"
            )

    groups = {
        partition: set(
            metadata.loc[
                metadata["Assigned_Split"].eq(partition), "Duplicate_Group_ID"
            ].astype(str)
        )
        for partition in EXPECTED_PARTITIONS
    }
    row_ids = {
        partition: set(
            metadata.loc[
                metadata["Assigned_Split"].eq(partition), "Original_Row_ID"
            ].astype(int)
        )
        for partition in EXPECTED_PARTITIONS
    }
    partitions = list(EXPECTED_PARTITIONS)
    for index, left in enumerate(partitions):
        for right in partitions[index + 1:]:
            if groups[left] & groups[right] or row_ids[left] & row_ids[right]:
                raise ValueError(
                    f"row or duplicate-group leakage between {left} and {right}"
                )


def _split_run_from_text(text: str) -> str | None:
    match = SPLIT_RUN_PATTERN.search(text)
    return match.group(1) if match else None


def _run_manifest_inputs(run: CompletedRun) -> dict[str, str | None]:
    path = run.output_dir / "pipeline_run.json"
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    inputs = manifest.get("input_runs", {})
    return inputs if isinstance(inputs, dict) else {}


def _validate_scaling_run(
    run: CompletedRun,
    expected_split_run: str,
) -> None:
    file_stems = {
        "Training": "train",
        "Validation": "validation",
        "Testing": "test",
    }
    for partition, (expected_rows, expected_fraud) in EXPECTED_PARTITIONS.items():
        path = run.artifact_dir / f"06_{file_stems[partition]}_scaled.csv.gz"
        rows, fraud = _read_target_counts(path)
        if (rows, fraud) != (expected_rows, expected_fraud):
            raise ValueError(f"scaled {partition} partition is incompatible")
    scaler = (
        run.output_dir.parent.parent
        / "models"
        / f"06_feature_scaling_{run.run_id}"
        / "06_standard_scaler.joblib"
    )
    if not scaler.is_file() or scaler.stat().st_size == 0:
        raise FileNotFoundError(f"training-fitted scaler not found: {scaler}")
    run_inputs = _run_manifest_inputs(run)
    source_id = run_inputs.get("split_run")
    if source_id is None:
        log = (run.output_dir / "06_terminal_output.txt").read_text(
            encoding="utf-8", errors="replace"
        )
        source_id = _split_run_from_text(log)
    if source_id != expected_split_run:
        raise ValueError(
            f"scaling run used split {source_id!r}, not {expected_split_run!r}"
        )


def _source_split_id(run: CompletedRun, source_path: Path) -> str | None:
    source_id = _run_manifest_inputs(run).get("split_run")
    if source_id is not None:
        return str(source_id)
    if source_path.is_file():
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        source_id = payload.get("source_split_run")
        if source_id is not None:
            return str(source_id)
        source_id = _split_run_from_text(str(payload.get("source_training_dataset", "")))
        if source_id is not None:
            return source_id
    log = (run.output_dir / f"{run.stage[:2]}_terminal_output.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    return _split_run_from_text(log)


def _validate_imbalance_run(
    run: CompletedRun,
    expected_split_run: str,
) -> None:
    parameters_path = run.artifact_dir / "07_model_weight_parameters.json"
    parameters = json.loads(parameters_path.read_text(encoding="utf-8"))
    counts = parameters.get("training_sample_counts")
    if counts != {"total": 199407, "legitimate": 199061, "fraudulent": 346}:
        raise ValueError("class-weight parameters do not match the training partition")
    if _source_split_id(
        run, run.artifact_dir / "07_model_weight_parameters.json"
    ) != expected_split_run:
        raise ValueError(
            "class-weight run was generated from a different split"
        )


def _validate_feature_run(
    run: CompletedRun,
    expected_split_run: str,
) -> None:
    manifest_path = run.artifact_dir / "08_feature_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    features = manifest.get("modelling_features")
    if (
        not isinstance(features, list)
        or len(features) != 32
        or len(set(features)) != 32
        or manifest.get("modelling_feature_count") != 32
        or manifest.get("feature_order") != features
        or manifest.get("target") != "Class"
        or manifest.get("scaler_fitted_on")
        != "Training engineered predictors only"
        or manifest.get("training_rows_used") != EXPECTED_PARTITIONS["Training"][0]
    ):
        raise ValueError("feature manifest is incomplete or incompatible")
    scaler = (
        run.output_dir.parent.parent
        / "models"
        / f"08_feature_engineering_{run.run_id}"
        / "08_engineered_standard_scaler.joblib"
    )
    if not scaler.is_file() or scaler.stat().st_size == 0:
        raise FileNotFoundError(f"engineered scaler not found: {scaler}")
    if _source_split_id(run, manifest_path) != expected_split_run:
        raise ValueError("feature-engineering run used a different split")

    expected_columns = [*features, "Class"]
    file_stems = {
        "Training": "train",
        "Validation": "validation",
        "Testing": "test",
    }
    for partition, expected_counts in EXPECTED_PARTITIONS.items():
        base_name = f"08_{file_stems[partition]}_engineered"
        for suffix in ("", "_scaled"):
            path = run.artifact_dir / f"{base_name}{suffix}.csv.gz"
            header = _read_table(path, compression="gzip", nrows=0)
            if list(header.columns) != expected_columns:
                raise ValueError(
                    f"{partition} engineered feature names/order mismatch: {path}"
                )
            target = _read_table(
                path, compression="gzip", usecols=["Class"]
            )["Class"]
            observed = (len(target), int(target.eq(1).sum()))
            if observed != expected_counts:
                raise ValueError(
                    f"{partition} engineered partition counts are "
                    f"{observed}, expected {expected_counts}"
                )


def resolve_quality_run(
    project_root: Path,
    run_id: str | None = None,
) -> CompletedRun | None:
    runs = find_completed_runs(
        project_root,
        "02_data_quality",
        "outputs",
        ["02_data_quality_summary.csv"],
        "DATA QUALITY ASSESSMENT COMPLETED SUCCESSFULLY",
        run_id=run_id,
        validator=_validate_quality_run,
    )
    return runs[0] if runs else None


def resolve_preprocessing_run(
    project_root: Path,
    run_id: str | None = None,
) -> CompletedRun:
    runs = find_completed_runs(
        project_root,
        "04_data_preprocessing",
        "processed_data",
        [
            "04_validated_creditcard.csv.gz",
            "04_duplicate_group_metadata.csv.gz",
        ],
        "PREPROCESSING COMPLETED SUCCESSFULLY",
        run_id=run_id,
        validator=_validate_preprocessing_run,
    )
    if not runs:
        raise RunSelectionError(
            "No completed step 04 preprocessing run was found. "
            "Run 04_data_preprocessing.py first."
        )
    return runs[0]


def resolve_split_run(
    project_root: Path,
    run_id: str | None = None,
) -> CompletedRun:
    runs = find_completed_runs(
        project_root,
        "05_dataset_splitting",
        "processed_data",
        [
            "05_train.csv.gz",
            "05_validation.csv.gz",
            "05_test.csv.gz",
            "05_split_metadata.csv.gz",
        ],
        "SCRIPT 05 COMPLETED SUCCESSFULLY",
        run_id=run_id,
        validator=_validate_split_run,
    )
    if not runs:
        raise RunSelectionError(
            "No completed compatible step 05 split was found. "
            "Run 05_dataset_splitting.py first."
        )
    return runs[0]


def resolve_scaling_run(
    project_root: Path,
    split_run_id: str,
    run_id: str | None = None,
) -> CompletedRun:
    runs = find_completed_runs(
        project_root,
        "06_feature_scaling",
        "processed_data",
        [
            "06_train_scaled.csv.gz",
            "06_validation_scaled.csv.gz",
            "06_test_scaled.csv.gz",
        ],
        "SCRIPT 06 COMPLETED SUCCESSFULLY",
        run_id=run_id,
        validator=lambda run: _validate_scaling_run(run, split_run_id),
    )
    if not runs:
        raise RunSelectionError(
            f"No completed step 06 scaling run for split {split_run_id} was found."
        )
    return runs[0]


def resolve_modeling_runs(
    project_root: Path,
    *,
    split_run_id: str | None = None,
    imbalance_run_id: str | None = None,
    feature_run_id: str | None = None,
) -> EvaluationRuns:
    split_runs = find_completed_runs(
        project_root,
        "05_dataset_splitting",
        "processed_data",
        [
            "05_train.csv.gz",
            "05_validation.csv.gz",
            "05_test.csv.gz",
            "05_split_metadata.csv.gz",
        ],
        "SCRIPT 05 COMPLETED SUCCESSFULLY",
        run_id=split_run_id,
        validator=_validate_split_run,
    )
    if not split_runs:
        raise RunSelectionError(
            "No completed compatible step 05 split was found. "
            "Run 05_dataset_splitting.py first."
        )

    reasons: list[str] = []
    for split_run in split_runs:
        weights: list[CompletedRun] = []
        features: list[CompletedRun] = []
        try:
            weights = find_completed_runs(
                project_root,
                "07_class_imbalance",
                "models",
                ["07_class_weights.json", "07_model_weight_parameters.json"],
                "SCRIPT 07 COMPLETED SUCCESSFULLY",
                run_id=imbalance_run_id,
                validator=lambda run: _validate_imbalance_run(
                    run, split_run.run_id
                ),
            )
            features = find_completed_runs(
                project_root,
                "08_feature_engineering",
                "processed_data",
                [
                    "08_train_engineered.csv.gz",
                    "08_validation_engineered.csv.gz",
                    "08_test_engineered.csv.gz",
                    "08_train_engineered_scaled.csv.gz",
                    "08_validation_engineered_scaled.csv.gz",
                    "08_test_engineered_scaled.csv.gz",
                    "08_feature_manifest.json",
                ],
                "SCRIPT 08 COMPLETED SUCCESSFULLY",
                run_id=feature_run_id,
                validator=lambda run: _validate_feature_run(
                    run, split_run.run_id
                ),
            )
        except RunSelectionError as error:
            reasons.append(f"split {split_run.run_id}: {error}")
            continue
        if weights and features:
            return EvaluationRuns(split_run, weights[0], features[0])
        reasons.append(
            f"split {split_run.run_id} has no matching completed step 07 "
            "and step 08 runs"
        )

    detail = "; ".join(reasons[:3])
    raise RunSelectionError(
        "No completed compatible step 05/07/08 run combination was found. "
        f"{detail}"
    )
