"""Experiment E0: original classical sentiment baseline."""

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
import sklearn
import scipy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold


_REPO_ROOT = Path(__file__).resolve().parents[2]
_SENTIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_ORIGINAL_CSV = (
    _REPO_ROOT / "Milestone1" / "reviews_clean Yas.csv"
)
DEFAULT_OUTPUT_DIR = _SENTIMENT_DIR / "experiments" / "E0"

LABELS = ("negative", "neutral", "positive")
PREVIOUS_BASELINE = {
    "accuracy": 0.884,
    "macro_f1": 0.656,
    "neutral_f1": 0.191,
}


class ExperimentE0Error(ValueError):
    """Raised when E0 inputs or leakage checks are invalid."""


@dataclass(frozen=True)
class ExperimentE0Result:
    rows: tuple[dict[str, str], ...]
    oof_predictions: tuple[dict[str, str], ...]
    fold_assignments: tuple[dict[str, str], ...]
    metrics: dict[str, Any]


def _path(value: os.PathLike[str] | str) -> Path:
    return Path(value)


def _read_csv(path: Path, required_fields: Sequence[str]) -> list[dict[str, str]]:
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
                raise ExperimentE0Error(
                    f"{path.name} missing required columns: "
                    f"{', '.join(missing)}"
                )
            return list(reader)
    except OSError as error:
        raise ExperimentE0Error(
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
        raise ExperimentE0Error(
            "E0 requires exactly 2,038 original development reviews; "
            f"found {len(development)}"
        )
    if any(row.get("split") == "test" for row in development):
        raise ExperimentE0Error(
            "held-out test rows are present in E0 development data"
        )
    return development


def _validate_no_leakage(
    rows: Sequence[dict[str, str]],
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
) -> None:
    train_places = {
        rows[index]["placeId"] for index in train_indices
    }
    validation_places = {
        rows[index]["placeId"] for index in validation_indices
    }
    overlap = train_places & validation_places
    if overlap:
        raise ExperimentE0Error(
            "place leakage in fold: " + ", ".join(sorted(overlap))
        )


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


def run_e0(
    original_csv_path: os.PathLike[str] | str | None = None,
) -> ExperimentE0Result:
    """Run E0 on original development reviews only."""
    path = _path(original_csv_path or DEFAULT_ORIGINAL_CSV)
    rows = _load_development_rows(path)
    texts = np.asarray([row["text_final"] for row in rows], dtype=object)
    labels = np.asarray([row["sentiment"] for row in rows], dtype=object)
    groups = np.asarray([row["placeId"] for row in rows], dtype=object)

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    folds = list(splitter.split(texts, labels, groups=groups))
    if len(folds) != 5:
        raise ExperimentE0Error("E0 requires exactly five folds")

    oof_predictions: list[dict[str, str]] = []
    fold_assignments: list[dict[str, str]] = []
    fold_metrics: list[dict[str, Any]] = []
    fold_training_times: list[float] = []
    started_at = time.perf_counter()

    for fold_number, (train_indices, validation_indices) in enumerate(
        folds, 1
    ):
        _validate_no_leakage(
            rows,
            train_indices,
            validation_indices,
        )
        fold_started = time.perf_counter()
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True,
        )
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

        train_set = set(train_indices.tolist())
        validation_set = set(validation_indices.tolist())
        for row_index, row in enumerate(rows):
            fold_assignments.append(
                {
                    "review_id": row["reviewId"],
                    "place_id": row["placeId"],
                    "fold": str(fold_number),
                    "is_train": str(row_index in train_set),
                    "is_validation": str(row_index in validation_set),
                    "source_split": row["split"],
                }
            )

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
        raise ExperimentE0Error(
            "OOF predictions do not cover every development review"
        )
    oof_ids = [row["review_id"] for row in oof_predictions]
    if len(oof_ids) != len(set(oof_ids)):
        raise ExperimentE0Error(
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
    overall = _metric_block(oof_true, oof_pred)
    fold_accuracy = [
        fold["accuracy"] for fold in fold_metrics
    ]
    fold_macro_f1 = [
        fold["macro_f1"] for fold in fold_metrics
    ]
    fold_neutral_f1 = [
        fold["per_class"]["neutral"]["f1"]
        for fold in fold_metrics
    ]

    metrics = {
        "experiment": "E0",
        "description": (
            "Original Classical Sentiment Baseline"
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
            "cv": "StratifiedGroupKFold",
            "n_splits": 5,
            "shuffle": True,
            "random_state": 42,
            "group_column": "placeId",
            "text_column": "text_final",
            "vectorizer": {
                "analyzer": "char_wb",
                "ngram_range": [2, 5],
                "min_df": 2,
                "sublinear_tf": True,
            },
            "classifier": {
                "name": "LogisticRegression",
                "max_iter": 2000,
                "class_weight": "balanced",
            },
            "labels": list(LABELS),
        },
        "overall": overall,
        "folds": fold_metrics,
        "fold_variability": {
            "accuracy": {
                "mean": float(np.mean(fold_accuracy)),
                "std": float(np.std(fold_accuracy)),
                "min": float(np.min(fold_accuracy)),
                "max": float(np.max(fold_accuracy)),
            },
            "macro_f1": {
                "mean": float(np.mean(fold_macro_f1)),
                "std": float(np.std(fold_macro_f1)),
                "min": float(np.min(fold_macro_f1)),
                "max": float(np.max(fold_macro_f1)),
            },
            "neutral_f1": {
                "mean": float(np.mean(fold_neutral_f1)),
                "std": float(np.std(fold_neutral_f1)),
                "min": float(np.min(fold_neutral_f1)),
                "max": float(np.max(fold_neutral_f1)),
            },
        },
        "training_time": {
            "total_seconds": total_training_time,
            "fold_seconds": fold_training_times,
            "mean_fold_seconds": statistics.mean(
                fold_training_times
            ),
        },
        "previous_baseline": PREVIOUS_BASELINE,
        "comparison": {
            "fold_mean": {
                "accuracy_delta": (
                    float(np.mean(fold_accuracy))
                    - PREVIOUS_BASELINE["accuracy"]
                ),
                "macro_f1_delta": (
                    float(np.mean(fold_macro_f1))
                    - PREVIOUS_BASELINE["macro_f1"]
                ),
                "neutral_f1_delta": (
                    float(np.mean(fold_neutral_f1))
                    - PREVIOUS_BASELINE["neutral_f1"]
                ),
            },
            "oof": {
                "accuracy_delta": (
                    overall["accuracy"]
                    - PREVIOUS_BASELINE["accuracy"]
                ),
                "macro_f1_delta": (
                    overall["macro_f1"]
                    - PREVIOUS_BASELINE["macro_f1"]
                ),
                "neutral_f1_delta": (
                    overall["per_class"]["neutral"]["f1"]
                    - PREVIOUS_BASELINE["neutral_f1"]
                ),
            },
        },
        "leakage_validation": {
            "place_overlap_per_fold": 0,
            "held_out_test_rows": 0,
            "enrichment_rows": 0,
            "duplicate_oof_review_ids": 0,
        },
    }
    return ExperimentE0Result(
        rows=tuple(rows),
        oof_predictions=tuple(oof_predictions),
        fold_assignments=tuple(fold_assignments),
        metrics=metrics,
    )


def export_e0(
    result: ExperimentE0Result,
    output_dir: os.PathLike[str] | str | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Export E0 predictions, assignments, config, and metrics."""
    directory = _path(output_dir or DEFAULT_OUTPUT_DIR)
    directory.mkdir(parents=True, exist_ok=True)

    prediction_path = directory / "e0_oof_predictions.csv"
    assignment_path = directory / "e0_fold_assignments.csv"
    config_path = directory / "e0_config.json"
    metrics_path = directory / "e0_metrics.json"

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

    assignment_fields = (
        "review_id",
        "place_id",
        "fold",
        "is_train",
        "is_validation",
        "source_split",
    )
    with assignment_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=assignment_fields)
        writer.writeheader()
        writer.writerows(result.fold_assignments)

    config_path.write_text(
        json.dumps(
            {
                "experiment": result.metrics["experiment"],
                "description": result.metrics["description"],
                "configuration": result.metrics["configuration"],
                "dataset": result.metrics["dataset"],
                "previous_baseline": result.metrics["previous_baseline"],
                "dependency_versions": {
                    "numpy": np.__version__,
                    "scikit_learn": sklearn.__version__,
                    "scipy": scipy.__version__,
                },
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
    return (
        prediction_path,
        assignment_path,
        config_path,
        metrics_path,
    )


def run_e0_pipeline(
    original_csv_path: os.PathLike[str] | str | None = None,
    output_dir: os.PathLike[str] | str | None = None,
) -> tuple[ExperimentE0Result, tuple[Path, ...]]:
    """Run E0 and export all experiment artifacts."""
    result = run_e0(original_csv_path)
    paths = export_e0(result, output_dir)
    return result, paths


__all__ = [
    "DEFAULT_ORIGINAL_CSV",
    "DEFAULT_OUTPUT_DIR",
    "ExperimentE0Error",
    "ExperimentE0Result",
    "PREVIOUS_BASELINE",
    "export_e0",
    "run_e0",
    "run_e0_pipeline",
]
