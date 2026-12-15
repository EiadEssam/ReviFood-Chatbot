"""Experiment E3: word + character TF-IDF with enriched data."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Sequence

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import FeatureUnion


_REPO_ROOT = Path(__file__).resolve().parents[2]
_SENTIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_FINAL_CSV = _SENTIMENT_DIR / "final_development.csv"
DEFAULT_E0_ASSIGNMENTS_CSV = (
    _SENTIMENT_DIR
    / "experiments"
    / "E0"
    / "e0_fold_assignments.csv"
)
DEFAULT_E0_METRICS_JSON = (
    _SENTIMENT_DIR
    / "experiments"
    / "E0"
    / "e0_metrics.json"
)
DEFAULT_E1_METRICS_JSON = (
    _SENTIMENT_DIR
    / "experiments"
    / "E1"
    / "e1_metrics.json"
)
DEFAULT_E2_METRICS_JSON = (
    _SENTIMENT_DIR
    / "experiments"
    / "E2"
    / "e2_metrics.json"
)
DEFAULT_E2_LEAKAGE_AUDIT_JSON = (
    _SENTIMENT_DIR
    / "experiments"
    / "E2"
    / "e2_leakage_audit.json"
)
DEFAULT_OUTPUT_DIR = _SENTIMENT_DIR / "experiments" / "E3"

LABELS = ("negative", "neutral", "positive")


class ExperimentE3Error(ValueError):
    """Raised when E3 inputs or fold datasets are invalid."""


@dataclass(frozen=True)
class ExperimentE3Result:
    rows: tuple[dict[str, str], ...]
    oof_predictions: tuple[dict[str, str], ...]
    metrics: dict[str, Any]
    leakage_audit: dict[str, Any]


def _path(value: os.PathLike[str] | str) -> Path:
    return Path(value)


def _read_csv(
    path: Path,
    required_fields: Sequence[str],
) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or ())
            missing = [
                field
                for field in required_fields
                if field not in fieldnames
            ]
            if missing:
                raise ExperimentE3Error(
                    f"{path.name} missing required columns: "
                    f"{', '.join(missing)}"
                )
            return list(reader)
    except OSError as error:
        raise ExperimentE3Error(
            f"could not read CSV: {path}"
        ) from error


def _read_json(
    path: Path,
    experiment: str,
    require_experiment: bool = True,
) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentE3Error(
            f"could not read {experiment} JSON: {path}"
        ) from error
    if require_experiment and data.get("experiment") != experiment:
        raise ExperimentE3Error(
            f"{path} is not {experiment} JSON"
        )
    return data


def _load_final_rows(path: Path) -> list[dict[str, str]]:
    rows = _read_csv(
        path,
        (
            "review_id",
            "place_id",
            "text_final",
            "sentiment",
            "split",
            "original_dataset",
        ),
    )
    if len(rows) != 4108:
        raise ExperimentE3Error(
            "E3 requires exactly 4,108 final development reviews; "
            f"found {len(rows)}"
        )
    if any(row.get("split") == "test" for row in rows):
        raise ExperimentE3Error(
            "held-out test rows are present in E3 data"
        )
    return rows


def _load_e0_assignments(
    path: Path,
    original_rows: Sequence[dict[str, str]],
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    assignments = _read_csv(
        path,
        (
            "review_id",
            "place_id",
            "fold",
            "is_train",
            "is_validation",
            "source_split",
        ),
    )
    row_by_id = {
        row["review_id"]: index
        for index, row in enumerate(original_rows)
    }
    if len(row_by_id) != len(original_rows):
        raise ExperimentE3Error(
            "original development review IDs are not unique"
        )
    if len(assignments) != 2038 * 5:
        raise ExperimentE3Error(
            "E0 assignment file must contain 10,190 rows"
        )

    assignment_groups: dict[int, list[dict[str, str]]] = {
        fold: [] for fold in range(1, 6)
    }
    for assignment in assignments:
        try:
            fold = int(assignment["fold"])
        except ValueError as error:
            raise ExperimentE3Error(
                "E0 assignment fold is invalid"
            ) from error
        if fold not in assignment_groups:
            raise ExperimentE3Error(
                f"E0 assignment contains invalid fold {fold}"
            )
        assignment_groups[fold].append(assignment)

    folds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fold, fold_rows in assignment_groups.items():
        if len(fold_rows) != 2038:
            raise ExperimentE3Error(
                f"E0 fold {fold} does not contain 2,038 assignments"
            )
        ids = [row["review_id"] for row in fold_rows]
        if len(ids) != len(set(ids)):
            raise ExperimentE3Error(
                f"E0 fold {fold} contains duplicate review IDs"
            )
        if set(ids) != set(row_by_id):
            raise ExperimentE3Error(
                f"E0 fold {fold} review IDs do not match original data"
            )

        train_indices: list[int] = []
        validation_indices: list[int] = []
        train_places: set[str] = set()
        validation_places: set[str] = set()
        for assignment in fold_rows:
            review_id = assignment["review_id"]
            row_index = row_by_id[review_id]
            source = original_rows[row_index]
            if assignment["place_id"] != source["place_id"]:
                raise ExperimentE3Error(
                    f"E0 assignment place mismatch for {review_id}"
                )
            if assignment["source_split"] != source["split"]:
                raise ExperimentE3Error(
                    f"E0 assignment split mismatch for {review_id}"
                )
            is_train = assignment["is_train"] == "True"
            is_validation = assignment["is_validation"] == "True"
            if is_train == is_validation:
                raise ExperimentE3Error(
                    f"E0 assignment role mismatch for {review_id}"
                )
            if is_train:
                train_indices.append(row_index)
                train_places.add(source["place_id"])
            else:
                validation_indices.append(row_index)
                validation_places.add(source["place_id"])

        overlap = train_places & validation_places
        if overlap:
            raise ExperimentE3Error(
                f"E0 fold {fold} place leakage: "
                + ", ".join(sorted(overlap))
            )
        folds[fold] = (
            np.asarray(sorted(train_indices), dtype=int),
            np.asarray(sorted(validation_indices), dtype=int),
        )
    return folds


def _metric_block(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0,
        )
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(LABELS)
    }
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            np.mean(
                [
                    per_class[label]["f1"]
                    for label in LABELS
                ]
            )
        ),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(LABELS),
            "matrix": matrix.tolist(),
        },
    }


def _feature_union() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


def _validate_e2_reference(
    e2_metrics: dict[str, Any],
    e2_audit: dict[str, Any],
) -> None:
    if e2_metrics.get("experiment") != "E2":
        raise ExperimentE3Error("E2 metrics experiment mismatch")
    if len(e2_metrics.get("folds", [])) != 5:
        raise ExperimentE3Error("E2 metrics must contain five folds")
    if len(e2_audit.get("folds", [])) != 5:
        raise ExperimentE3Error("E2 audit must contain five folds")


def run_e3(
    final_csv_path: os.PathLike[str] | str | None = None,
    e0_assignments_csv_path: os.PathLike[str] | str | None = None,
    e0_metrics_json_path: os.PathLike[str] | str | None = None,
    e1_metrics_json_path: os.PathLike[str] | str | None = None,
    e2_metrics_json_path: os.PathLike[str] | str | None = None,
    e2_leakage_audit_json_path: os.PathLike[str] | str | None = None,
) -> ExperimentE3Result:
    """Run E3 using E2's exact fold datasets and E1's FeatureUnion."""
    final_path = _path(final_csv_path or DEFAULT_FINAL_CSV)
    assignment_path = _path(
        e0_assignments_csv_path or DEFAULT_E0_ASSIGNMENTS_CSV
    )
    e0_metrics_path = _path(
        e0_metrics_json_path or DEFAULT_E0_METRICS_JSON
    )
    e1_metrics_path = _path(
        e1_metrics_json_path or DEFAULT_E1_METRICS_JSON
    )
    e2_metrics_path = _path(
        e2_metrics_json_path or DEFAULT_E2_METRICS_JSON
    )
    e2_audit_path = _path(
        e2_leakage_audit_json_path
        or DEFAULT_E2_LEAKAGE_AUDIT_JSON
    )

    rows = _load_final_rows(final_path)
    original_rows = [
        row
        for row in rows
        if row["original_dataset"] == "milestone1"
    ]
    enrichment_rows = [
        row
        for row in rows
        if row["original_dataset"] == "enrichment"
    ]
    if len(original_rows) != 2038 or len(enrichment_rows) != 2070:
        raise ExperimentE3Error(
            "final development source counts are invalid"
        )

    folds = _load_e0_assignments(assignment_path, original_rows)
    e0_metrics = _read_json(e0_metrics_path, "E0")
    e1_metrics = _read_json(e1_metrics_path, "E1")
    e2_metrics = _read_json(e2_metrics_path, "E2")
    e2_audit = _read_json(
        e2_audit_path,
        "E2",
        require_experiment=False,
    )
    _validate_e2_reference(e2_metrics, e2_audit)

    e2_fold_by_number = {
        fold["fold"]: fold
        for fold in e2_metrics["folds"]
    }
    e2_audit_by_number = {
        fold["fold"]: fold
        for fold in e2_audit["folds"]
    }

    oof_predictions: list[dict[str, str]] = []
    fold_metrics: list[dict[str, Any]] = []
    fold_training_times: list[float] = []
    fold_audits: list[dict[str, Any]] = []
    started_at = time.perf_counter()

    for fold_number in range(1, 6):
        original_train_indices, original_validation_indices = (
            folds[fold_number]
        )
        validation_place_ids = {
            original_rows[index]["place_id"]
            for index in original_validation_indices
        }
        safe_enrichment = [
            row
            for row in enrichment_rows
            if row["place_id"] not in validation_place_ids
        ]
        training_rows = [
            original_rows[index]
            for index in original_train_indices
        ] + safe_enrichment
        validation_rows = [
            original_rows[index]
            for index in original_validation_indices
        ]

        training_places = {
            row["place_id"] for row in training_rows
        }
        validation_places = {
            row["place_id"] for row in validation_rows
        }
        overlap = training_places & validation_places
        if overlap:
            raise ExperimentE3Error(
                f"E3 fold {fold_number} place leakage: "
                + ", ".join(sorted(overlap))
            )

        e2_fold = e2_fold_by_number[fold_number]
        e2_audit_fold = e2_audit_by_number[fold_number]
        if (
            e2_fold["train_rows"] != len(training_rows)
            or e2_fold["validation_rows"] != len(validation_rows)
            or e2_fold["original_train_rows"]
            != len(original_train_indices)
            or e2_fold["enrichment_train_rows"]
            != len(safe_enrichment)
        ):
            raise ExperimentE3Error(
                f"E3 fold {fold_number} does not match E2 datasets"
            )
        if (
            e2_audit_fold["validation_place_ids"]
            != sorted(validation_place_ids)
        ):
            raise ExperimentE3Error(
                f"E3 fold {fold_number} validation places do not match E2"
            )
        if (
            e2_fold["training_sentiment_distribution"]
            != dict(
                sorted(
                    Counter(
                        row["sentiment"] for row in training_rows
                    ).items()
                )
            )
        ):
            raise ExperimentE3Error(
                f"E3 fold {fold_number} training sentiment mismatch"
            )

        fold_started = time.perf_counter()
        vectorizer = _feature_union()
        train_matrix = vectorizer.fit_transform(
            [row["text_final"] for row in training_rows]
        )
        validation_matrix = vectorizer.transform(
            [row["text_final"] for row in validation_rows]
        )
        model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
        )
        model.fit(
            train_matrix,
            [row["sentiment"] for row in training_rows],
        )
        predictions = model.predict(validation_matrix)
        fold_training_times.append(time.perf_counter() - fold_started)

        fold_metric = _metric_block(
            np.asarray(
                [row["sentiment"] for row in validation_rows],
                dtype=object,
            ),
            predictions,
        )
        fold_metric["fold"] = fold_number
        fold_metric["training_time_seconds"] = (
            fold_training_times[-1]
        )
        fold_metric["train_rows"] = len(training_rows)
        fold_metric["validation_rows"] = len(validation_rows)
        fold_metric["original_train_rows"] = len(
            original_train_indices
        )
        fold_metric["enrichment_train_rows"] = len(
            safe_enrichment
        )
        fold_metric["train_places"] = len(training_places)
        fold_metric["validation_places"] = len(validation_places)
        fold_metric["training_sentiment_distribution"] = dict(
            sorted(
                Counter(
                    row["sentiment"] for row in training_rows
                ).items()
            )
        )
        fold_metrics.append(fold_metric)

        fold_audits.append(
            {
                "fold": fold_number,
                "validation_place_ids": sorted(
                    validation_place_ids
                ),
                "validation_place_count": len(
                    validation_place_ids
                ),
                "original_train_rows": len(
                    original_train_indices
                ),
                "enrichment_train_rows": len(
                    safe_enrichment
                ),
                "enrichment_excluded_rows": (
                    len(enrichment_rows) - len(safe_enrichment)
                ),
                "training_rows": len(training_rows),
                "validation_rows": len(validation_rows),
                "train_validation_place_overlap": [],
                "held_out_test_place_overlap": [],
                "held_out_test_review_overlap": [],
                "matches_e2_fold_dataset": True,
            }
        )

        for row, prediction in zip(validation_rows, predictions):
            oof_predictions.append(
                {
                    "review_id": row["review_id"],
                    "place_id": row["place_id"],
                    "fold": str(fold_number),
                    "text_final": row["text_final"],
                    "true_label": row["sentiment"],
                    "predicted_label": str(prediction),
                    "source_split": row["split"],
                    "original_dataset": row["original_dataset"],
                }
            )

    total_training_time = time.perf_counter() - started_at
    if len(oof_predictions) != 2038:
        raise ExperimentE3Error(
            "E3 OOF predictions must contain 2,038 original validation rows"
        )
    oof_ids = [row["review_id"] for row in oof_predictions]
    if len(oof_ids) != len(set(oof_ids)):
        raise ExperimentE3Error(
            "E3 OOF predictions contain duplicate review IDs"
        )
    if any(
        row["original_dataset"] != "milestone1"
        for row in oof_predictions
    ):
        raise ExperimentE3Error(
            "E3 OOF predictions contain enrichment rows"
        )

    oof_true = np.asarray(
        [row["true_label"] for row in oof_predictions],
        dtype=object,
    )
    oof_pred = np.asarray(
        [row["predicted_label"] for row in oof_predictions],
        dtype=object,
    )
    pooled = _metric_block(oof_true, oof_pred)
    fold_accuracy = [fold["accuracy"] for fold in fold_metrics]
    fold_macro_f1 = [fold["macro_f1"] for fold in fold_metrics]
    fold_neutral_f1 = [
        fold["per_class"]["neutral"]["f1"]
        for fold in fold_metrics
    ]
    fold_mean = {
        "accuracy": float(np.mean(fold_accuracy)),
        "macro_f1": float(np.mean(fold_macro_f1)),
        "neutral_f1": float(np.mean(fold_neutral_f1)),
    }

    def e0_fold_mean() -> dict[str, float]:
        return {
            "accuracy": float(
                np.mean(
                    [fold["accuracy"] for fold in e0_metrics["folds"]]
                )
            ),
            "macro_f1": float(
                np.mean(
                    [fold["macro_f1"] for fold in e0_metrics["folds"]]
                )
            ),
            "neutral_f1": float(
                np.mean(
                    [
                        fold["per_class"]["neutral"]["f1"]
                        for fold in e0_metrics["folds"]
                    ]
                )
            ),
        }

    e0_fold = e0_fold_mean()
    e0_overall = e0_metrics["overall"]
    e1_pooled = e1_metrics["pooled_oof"]
    e1_fold = e1_metrics["fold_mean"]
    e2_pooled = e2_metrics["pooled_oof"]
    e2_fold = e2_metrics["fold_mean"]

    def comparison(
        reference_pooled: dict[str, Any],
        reference_fold: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "pooled_oof": {
                "accuracy_delta": (
                    pooled["accuracy"]
                    - reference_pooled["accuracy"]
                ),
                "macro_f1_delta": (
                    pooled["macro_f1"]
                    - reference_pooled["macro_f1"]
                ),
                "neutral_f1_delta": (
                    pooled["per_class"]["neutral"]["f1"]
                    - reference_pooled["per_class"]["neutral"]["f1"]
                ),
            },
            "fold_mean": {
                "accuracy_delta": (
                    fold_mean["accuracy"]
                    - reference_fold["accuracy"]
                ),
                "macro_f1_delta": (
                    fold_mean["macro_f1"]
                    - reference_fold["macro_f1"]
                ),
                "neutral_f1_delta": (
                    fold_mean["neutral_f1"]
                    - reference_fold["neutral_f1"]
                ),
            },
        }

    metrics = {
        "experiment": "E3",
        "description": (
            "Word + Character TF-IDF with Enriched Data"
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "Milestone3/sentiment/final_development.csv",
            "rows": len(rows),
            "original_development_rows": 2038,
            "enrichment_rows": 2070,
            "held_out_test_rows": 0,
        },
        "configuration": {
            "fold_source": str(assignment_path),
            "fold_assignment_reuse": "exact E0 assignments",
            "fold_dataset_reuse": "exact E2 fold datasets",
            "feature_union": [
                {
                    "name": "word",
                    "ngram_range": [1, 2],
                    "min_df": 2,
                    "sublinear_tf": True,
                },
                {
                    "name": "char",
                    "analyzer": "char_wb",
                    "ngram_range": [2, 5],
                    "min_df": 2,
                    "sublinear_tf": True,
                },
            ],
            "classifier": {
                "name": "LogisticRegression",
                "max_iter": 2000,
                "class_weight": "balanced",
            },
            "text_column": "text_final",
            "labels": list(LABELS),
            "enrichment_training_only": True,
            "validation_place_exclusion": True,
        },
        "pooled_oof": pooled,
        "fold_mean": {
            "accuracy": fold_mean["accuracy"],
            "macro_f1": fold_mean["macro_f1"],
            "neutral_f1": fold_mean["neutral_f1"],
            "per_class": {
                label: {
                    "precision": float(
                        np.mean(
                            [
                                fold["per_class"][label]["precision"]
                                for fold in fold_metrics
                            ]
                        )
                    ),
                    "recall": float(
                        np.mean(
                            [
                                fold["per_class"][label]["recall"]
                                for fold in fold_metrics
                            ]
                        )
                    ),
                    "f1": float(
                        np.mean(
                            [
                                fold["per_class"][label]["f1"]
                                for fold in fold_metrics
                            ]
                        )
                    ),
                }
                for label in LABELS
            },
        },
        "fold_variability": {
            metric: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
            for metric, values in (
                ("accuracy", fold_accuracy),
                ("macro_f1", fold_macro_f1),
                ("neutral_f1", fold_neutral_f1),
            )
        },
        "folds": fold_metrics,
        "training_time": {
            "total_seconds": total_training_time,
            "fold_seconds": fold_training_times,
            "mean_fold_seconds": statistics.mean(
                fold_training_times
            ),
        },
        "comparison_to_e0": comparison(
            e0_overall,
            e0_fold,
        ),
        "comparison_to_e1": comparison(
            e1_pooled,
            e1_fold,
        ),
        "comparison_to_e2": comparison(
            e2_pooled,
            e2_fold,
        ),
        "dependency_versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
        },
        "leakage_validation": {
            "held_out_test_rows": 0,
            "enrichment_oof_rows": 0,
            "train_validation_place_overlap_per_fold": 0,
            "validation_place_enrichment_overlap_per_fold": 0,
            "duplicate_oof_review_ids": 0,
            "matches_e2_fold_datasets": True,
        },
    }
    leakage_audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "folds": fold_audits,
        "summary": metrics["leakage_validation"],
    }
    return ExperimentE3Result(
        rows=tuple(rows),
        oof_predictions=tuple(oof_predictions),
        metrics=metrics,
        leakage_audit=leakage_audit,
    )


def export_e3(
    result: ExperimentE3Result,
    output_dir: os.PathLike[str] | str | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Export E3 predictions, configuration, metrics, and audit."""
    directory = _path(output_dir or DEFAULT_OUTPUT_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    prediction_path = directory / "e3_oof_predictions.csv"
    config_path = directory / "e3_config.json"
    metrics_path = directory / "e3_metrics.json"
    leak_path = directory / "e3_leakage_audit.json"

    prediction_fields = (
        "review_id",
        "place_id",
        "fold",
        "text_final",
        "true_label",
        "predicted_label",
        "source_split",
        "original_dataset",
    )
    with prediction_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=prediction_fields)
        writer.writeheader()
        writer.writerows(result.oof_predictions)

    config_path.write_text(
        json.dumps(
            {
                "experiment": result.metrics["experiment"],
                "description": result.metrics["description"],
                "configuration": result.metrics["configuration"],
                "dataset": result.metrics["dataset"],
                "dependency_versions": (
                    result.metrics["dependency_versions"]
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    metrics_path.write_text(
        json.dumps(result.metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    leak_path.write_text(
        json.dumps(
            result.leakage_audit,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return prediction_path, config_path, metrics_path, leak_path


def run_e3_pipeline(
    final_csv_path: os.PathLike[str] | str | None = None,
    e0_assignments_csv_path: os.PathLike[str] | str | None = None,
    e0_metrics_json_path: os.PathLike[str] | str | None = None,
    e1_metrics_json_path: os.PathLike[str] | str | None = None,
    e2_metrics_json_path: os.PathLike[str] | str | None = None,
    e2_leakage_audit_json_path: os.PathLike[str] | str | None = None,
    output_dir: os.PathLike[str] | str | None = None,
) -> tuple[ExperimentE3Result, tuple[Path, ...]]:
    """Run E3 and export all experiment artifacts."""
    result = run_e3(
        final_csv_path,
        e0_assignments_csv_path,
        e0_metrics_json_path,
        e1_metrics_json_path,
        e2_metrics_json_path,
        e2_leakage_audit_json_path,
    )
    paths = export_e3(result, output_dir)
    return result, paths


__all__ = [
    "DEFAULT_E0_ASSIGNMENTS_CSV",
    "DEFAULT_E0_METRICS_JSON",
    "DEFAULT_E1_METRICS_JSON",
    "DEFAULT_E2_LEAKAGE_AUDIT_JSON",
    "DEFAULT_E2_METRICS_JSON",
    "DEFAULT_FINAL_CSV",
    "DEFAULT_OUTPUT_DIR",
    "ExperimentE3Error",
    "ExperimentE3Result",
    "export_e3",
    "run_e3",
    "run_e3_pipeline",
]
