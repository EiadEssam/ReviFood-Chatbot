"""Experiment E1: word + character TF-IDF with logistic regression."""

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
DEFAULT_ORIGINAL_CSV = (
    _REPO_ROOT / "Milestone1" / "reviews_clean Yas.csv"
)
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
DEFAULT_OUTPUT_DIR = _SENTIMENT_DIR / "experiments" / "E1"

LABELS = ("negative", "neutral", "positive")


class ExperimentE1Error(ValueError):
    """Raised when E1 inputs or fold assignments are invalid."""


@dataclass(frozen=True)
class ExperimentE1Result:
    rows: tuple[dict[str, str], ...]
    oof_predictions: tuple[dict[str, str], ...]
    metrics: dict[str, Any]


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
                raise ExperimentE1Error(
                    f"{path.name} missing required columns: "
                    f"{', '.join(missing)}"
                )
            return list(reader)
    except OSError as error:
        raise ExperimentE1Error(
            f"could not read CSV: {path}"
        ) from error


def _load_development_rows(path: Path) -> list[dict[str, str]]:
    rows = _read_csv(
        path,
        (
            "reviewId",
            "placeId",
            "text_final",
            "sentiment",
            "usable",
            "split",
        ),
    )
    development = [
        row
        for row in rows
        if row.get("usable") == "True"
        and row.get("split") in {"train", "val"}
    ]
    if len(development) != 2038:
        raise ExperimentE1Error(
            "E1 requires exactly 2,038 original development reviews; "
            f"found {len(development)}"
        )
    return development


def _load_e0_assignments(
    path: Path,
    rows: Sequence[dict[str, str]],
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
        row["reviewId"]: index
        for index, row in enumerate(rows)
    }
    if len(row_by_id) != len(rows):
        raise ExperimentE1Error(
            "original development review IDs are not unique"
        )
    if len(assignments) != 2038 * 5:
        raise ExperimentE1Error(
            "E0 assignment file must contain 10,190 rows"
        )

    assignments_by_fold: dict[int, list[dict[str, str]]] = {
        fold: [] for fold in range(1, 6)
    }
    for assignment in assignments:
        try:
            fold = int(assignment["fold"])
        except ValueError as error:
            raise ExperimentE1Error(
                "E0 assignment fold is invalid"
            ) from error
        if fold not in assignments_by_fold:
            raise ExperimentE1Error(
                f"E0 assignment contains invalid fold {fold}"
            )
        assignments_by_fold[fold].append(assignment)

    folds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fold, fold_rows in assignments_by_fold.items():
        if len(fold_rows) != 2038:
            raise ExperimentE1Error(
                f"E0 fold {fold} does not contain 2,038 assignments"
            )
        fold_ids = [row["review_id"] for row in fold_rows]
        if len(fold_ids) != len(set(fold_ids)):
            raise ExperimentE1Error(
                f"E0 fold {fold} contains duplicate review IDs"
            )
        if set(fold_ids) != set(row_by_id):
            raise ExperimentE1Error(
                f"E0 fold {fold} review IDs do not match development data"
            )

        train_indices: list[int] = []
        validation_indices: list[int] = []
        train_places: set[str] = set()
        validation_places: set[str] = set()
        for assignment in fold_rows:
            review_id = assignment["review_id"]
            row_index = row_by_id[review_id]
            source = rows[row_index]
            if assignment["place_id"] != source["placeId"]:
                raise ExperimentE1Error(
                    f"E0 assignment place mismatch for {review_id}"
                )
            if assignment["source_split"] != source["split"]:
                raise ExperimentE1Error(
                    f"E0 assignment split mismatch for {review_id}"
                )
            is_train = assignment["is_train"] == "True"
            is_validation = assignment["is_validation"] == "True"
            if is_train == is_validation:
                raise ExperimentE1Error(
                    f"E0 assignment role mismatch for {review_id}"
                )
            if is_train:
                train_indices.append(row_index)
                train_places.add(source["placeId"])
            else:
                validation_indices.append(row_index)
                validation_places.add(source["placeId"])

        overlap = train_places & validation_places
        if overlap:
            raise ExperimentE1Error(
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
    word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    character = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        sublinear_tf=True,
    )
    return FeatureUnion(
        [
            ("word", word),
            ("char", character),
        ]
    )


def run_e1(
    original_csv_path: os.PathLike[str] | str | None = None,
    e0_assignments_csv_path: os.PathLike[str] | str | None = None,
    e0_metrics_json_path: os.PathLike[str] | str | None = None,
) -> ExperimentE1Result:
    """Run E1 using exact E0 fold assignments."""
    original_path = _path(original_csv_path or DEFAULT_ORIGINAL_CSV)
    assignment_path = _path(
        e0_assignments_csv_path or DEFAULT_E0_ASSIGNMENTS_CSV
    )
    e0_metrics_path = _path(
        e0_metrics_json_path or DEFAULT_E0_METRICS_JSON
    )

    rows = _load_development_rows(original_path)
    folds = _load_e0_assignments(assignment_path, rows)
    try:
        e0_metrics = json.loads(
            e0_metrics_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ExperimentE1Error(
            f"could not read E0 metrics: {e0_metrics_path}"
        ) from error

    texts = np.asarray([row["text_final"] for row in rows], dtype=object)
    labels = np.asarray([row["sentiment"] for row in rows], dtype=object)
    oof_predictions: list[dict[str, str]] = []
    fold_metrics: list[dict[str, Any]] = []
    fold_training_times: list[float] = []
    started_at = time.perf_counter()

    for fold_number in range(1, 6):
        train_indices, validation_indices = folds[fold_number]
        fold_started = time.perf_counter()
        vectorizer = _feature_union()
        train_matrix = vectorizer.fit_transform(texts[train_indices])
        validation_matrix = vectorizer.transform(texts[validation_indices])
        model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
        )
        model.fit(train_matrix, labels[train_indices])
        predictions = model.predict(validation_matrix)
        fold_training_times.append(time.perf_counter() - fold_started)

        fold_metric = _metric_block(
            labels[validation_indices],
            predictions,
        )
        fold_metric["fold"] = fold_number
        fold_metric["training_time_seconds"] = (
            fold_training_times[-1]
        )
        fold_metric["train_rows"] = len(train_indices)
        fold_metric["validation_rows"] = len(validation_indices)
        fold_metric["train_places"] = len(
            {rows[index]["placeId"] for index in train_indices}
        )
        fold_metric["validation_places"] = len(
            {rows[index]["placeId"] for index in validation_indices}
        )
        fold_metrics.append(fold_metric)

        for row_index, prediction in zip(
            validation_indices, predictions
        ):
            row = rows[int(row_index)]
            oof_predictions.append(
                {
                    "review_id": row["reviewId"],
                    "place_id": row["placeId"],
                    "fold": str(fold_number),
                    "text_final": row["text_final"],
                    "true_label": row["sentiment"],
                    "predicted_label": str(prediction),
                    "source_split": row["split"],
                }
            )

    total_training_time = time.perf_counter() - started_at
    if len(oof_predictions) != len(rows):
        raise ExperimentE1Error(
            "OOF predictions do not cover every development review"
        )
    oof_ids = [row["review_id"] for row in oof_predictions]
    if len(oof_ids) != len(set(oof_ids)):
        raise ExperimentE1Error(
            "OOF predictions contain duplicate review IDs"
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

    e0_overall = e0_metrics["overall"]
    e0_fold_mean = {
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

    metrics = {
        "experiment": "E1",
        "description": (
            "Word + Character TF-IDF with Logistic Regression"
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "Milestone1/reviews_clean Yas.csv",
            "rows": len(rows),
            "original_development_rows": 2038,
            "enrichment_rows": 0,
            "held_out_test_rows": 0,
            "source_split_counts": dict(
                sorted(Counter(row["split"] for row in rows).items())
            ),
        },
        "configuration": {
            "fold_source": str(assignment_path),
            "fold_assignment_reuse": "exact E0 assignments",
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
        "comparison_to_e0": {
            "pooled_oof": {
                "accuracy_delta": (
                    pooled["accuracy"] - e0_overall["accuracy"]
                ),
                "macro_f1_delta": (
                    pooled["macro_f1"] - e0_overall["macro_f1"]
                ),
                "neutral_f1_delta": (
                    pooled["per_class"]["neutral"]["f1"]
                    - e0_overall["per_class"]["neutral"]["f1"]
                ),
            },
            "fold_mean": {
                "accuracy_delta": (
                    fold_mean["accuracy"] - e0_fold_mean["accuracy"]
                ),
                "macro_f1_delta": (
                    fold_mean["macro_f1"] - e0_fold_mean["macro_f1"]
                ),
                "neutral_f1_delta": (
                    fold_mean["neutral_f1"]
                    - e0_fold_mean["neutral_f1"]
                ),
            },
        },
        "dependency_versions": {
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
        },
        "leakage_validation": {
            "e0_assignment_rows": len(folds) * 2038,
            "place_overlap_per_fold": 0,
            "held_out_test_rows": 0,
            "enrichment_rows": 0,
            "duplicate_oof_review_ids": 0,
        },
    }
    return ExperimentE1Result(
        rows=tuple(rows),
        oof_predictions=tuple(oof_predictions),
        metrics=metrics,
    )


def export_e1(
    result: ExperimentE1Result,
    output_dir: os.PathLike[str] | str | None = None,
) -> tuple[Path, Path, Path]:
    """Export E1 predictions, configuration, and metrics."""
    directory = _path(output_dir or DEFAULT_OUTPUT_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    prediction_path = directory / "e1_oof_predictions.csv"
    config_path = directory / "e1_config.json"
    metrics_path = directory / "e1_metrics.json"

    prediction_fields = (
        "review_id",
        "place_id",
        "fold",
        "text_final",
        "true_label",
        "predicted_label",
        "source_split",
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
    return prediction_path, config_path, metrics_path


def run_e1_pipeline(
    original_csv_path: os.PathLike[str] | str | None = None,
    e0_assignments_csv_path: os.PathLike[str] | str | None = None,
    e0_metrics_json_path: os.PathLike[str] | str | None = None,
    output_dir: os.PathLike[str] | str | None = None,
) -> tuple[ExperimentE1Result, tuple[Path, ...]]:
    """Run E1 and export all experiment artifacts."""
    result = run_e1(
        original_csv_path,
        e0_assignments_csv_path,
        e0_metrics_json_path,
    )
    paths = export_e1(result, output_dir)
    return result, paths


__all__ = [
    "DEFAULT_E0_ASSIGNMENTS_CSV",
    "DEFAULT_E0_METRICS_JSON",
    "DEFAULT_ORIGINAL_CSV",
    "DEFAULT_OUTPUT_DIR",
    "ExperimentE1Error",
    "ExperimentE1Result",
    "export_e1",
    "run_e1",
    "run_e1_pipeline",
]
