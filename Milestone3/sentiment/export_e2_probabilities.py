"""Standalone E2 OOF probability exporter."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

_SENTIMENT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SENTIMENT_DIR.parents[1]
sys.path.insert(0, str(_REPO_ROOT))

from Milestone3.sentiment.e2_enriched_char import (
    LABELS,
    _load_e0_assignments,
    _load_final_rows,
)


DEFAULT_FINAL_CSV = _SENTIMENT_DIR / "final_development.csv"
DEFAULT_E0_ASSIGNMENTS_CSV = (
    _SENTIMENT_DIR
    / "experiments"
    / "E0"
    / "e0_fold_assignments.csv"
)
DEFAULT_E2_PREDICTIONS_CSV = (
    _SENTIMENT_DIR
    / "experiments"
    / "E2"
    / "e2_oof_predictions.csv"
)
DEFAULT_ORIGINAL_CSV = (
    _SENTIMENT_DIR.parents[1]
    / "Milestone1"
    / "reviews_clean Yas.csv"
)
DEFAULT_OUTPUT_CSV = (
    _SENTIMENT_DIR
    / "experiments"
    / "E2"
    / "e2_oof_probabilities.csv"
)

OUTPUT_FIELDS = (
    "review_id",
    "place_id",
    "fold",
    "true_label",
    "predicted_label",
    "prob_negative",
    "prob_neutral",
    "prob_positive",
    "source_split",
    "original_dataset",
)


class E2ProbabilityExportError(ValueError):
    """Raised when E2 probability export validation fails."""


@dataclass(frozen=True)
class E2ProbabilityExportResult:
    rows: tuple[dict[str, str], ...]
    metrics: dict[str, Any]
    validation: dict[str, Any]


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
                raise E2ProbabilityExportError(
                    f"{path.name} missing required columns: "
                    f"{', '.join(missing)}"
                )
            return list(reader)
    except OSError as error:
        raise E2ProbabilityExportError(
            f"could not read CSV: {path}"
        ) from error


def _test_place_ids(path: Path) -> set[str]:
    rows = _read_csv(path, ("placeId", "split"))
    return {
        row["placeId"]
        for row in rows
        if row.get("split") == "test"
        and row.get("placeId")
    }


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


def _validate_existing_predictions(
    generated: Sequence[dict[str, str]],
    existing: Sequence[dict[str, str]],
) -> dict[str, Any]:
    generated_by_id = {
        row["review_id"]: row for row in generated
    }
    existing_by_id = {
        row["review_id"]: row for row in existing
    }
    if len(generated_by_id) != len(generated):
        raise E2ProbabilityExportError(
            "generated predictions contain duplicate review IDs"
        )
    if len(existing_by_id) != len(existing):
        raise E2ProbabilityExportError(
            "existing E2 predictions contain duplicate review IDs"
        )
    if set(generated_by_id) != set(existing_by_id):
        missing = sorted(set(existing_by_id) - set(generated_by_id))
        extra = sorted(set(generated_by_id) - set(existing_by_id))
        raise E2ProbabilityExportError(
            "review-ID mismatch; missing="
            f"{missing[:5]}, extra={extra[:5]}"
        )

    compare_fields = (
        "place_id",
        "fold",
        "true_label",
        "predicted_label",
        "source_split",
        "original_dataset",
    )
    mismatches: list[str] = []
    for review_id, generated_row in generated_by_id.items():
        existing_row = existing_by_id[review_id]
        if any(
            generated_row[field] != existing_row[field]
            for field in compare_fields
        ):
            mismatches.append(review_id)
    if mismatches:
        raise E2ProbabilityExportError(
            "existing E2 prediction mismatch for review IDs: "
            + ", ".join(mismatches[:10])
        )
    return {
        "review_ids_checked": len(generated_by_id),
        "review_id_mismatches": 0,
        "prediction_mismatches": 0,
    }


def export_e2_probabilities(
    final_csv_path: os.PathLike[str] | str | None = None,
    e0_assignments_csv_path: os.PathLike[str] | str | None = None,
    existing_e2_predictions_csv_path: os.PathLike[str] | str | None = None,
    original_csv_path: os.PathLike[str] | str | None = None,
    output_csv_path: os.PathLike[str] | str | None = None,
) -> E2ProbabilityExportResult:
    """Run exact E2 pipeline and export OOF probabilities."""
    final_path = _path(final_csv_path or DEFAULT_FINAL_CSV)
    assignment_path = _path(
        e0_assignments_csv_path or DEFAULT_E0_ASSIGNMENTS_CSV
    )
    existing_path = _path(
        existing_e2_predictions_csv_path
        or DEFAULT_E2_PREDICTIONS_CSV
    )
    original_path = _path(
        original_csv_path or DEFAULT_ORIGINAL_CSV
    )
    output_path = _path(output_csv_path or DEFAULT_OUTPUT_CSV)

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
        raise E2ProbabilityExportError(
            "final development source counts are invalid"
        )

    test_place_ids = _test_place_ids(original_path)
    test_overlap = sorted(
        {
            row["place_id"]
            for row in rows
            if row["place_id"] in test_place_ids
        }
    )
    if test_overlap:
        raise E2ProbabilityExportError(
            "held-out test place overlap: "
            + ", ".join(test_overlap)
        )

    folds = _load_e0_assignments(assignment_path, original_rows)
    existing_predictions = _read_csv(
        existing_path,
        (
            "review_id",
            "place_id",
            "fold",
            "true_label",
            "predicted_label",
            "source_split",
            "original_dataset",
        ),
    )

    generated_rows: list[dict[str, str]] = []
    fold_metrics: list[dict[str, Any]] = []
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
            raise E2ProbabilityExportError(
                f"train-validation place leakage in fold {fold_number}"
            )
        if any(
            row["place_id"] in validation_place_ids
            for row in safe_enrichment
        ):
            raise E2ProbabilityExportError(
                f"validation-place enrichment leak in fold {fold_number}"
            )

        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True,
        )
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
        predicted = model.predict(validation_matrix)
        probabilities = model.predict_proba(validation_matrix)

        class_to_index = {
            label: index
            for index, label in enumerate(model.classes_)
        }
        if set(class_to_index) != set(LABELS):
            raise E2ProbabilityExportError(
                "model.classes_ does not contain exactly "
                "negative, neutral, positive"
            )

        for row, prediction, probability in zip(
            validation_rows,
            predicted,
            probabilities,
        ):
            generated_rows.append(
                {
                    "review_id": row["review_id"],
                    "place_id": row["place_id"],
                    "fold": str(fold_number),
                    "true_label": row["sentiment"],
                    "predicted_label": str(prediction),
                    "prob_negative": str(
                        probability[class_to_index["negative"]]
                    ),
                    "prob_neutral": str(
                        probability[class_to_index["neutral"]]
                    ),
                    "prob_positive": str(
                        probability[class_to_index["positive"]]
                    ),
                    "source_split": row["split"],
                    "original_dataset": row["original_dataset"],
                }
            )

        fold_metrics.append(
            _metric_block(
                np.asarray(
                    [row["sentiment"] for row in validation_rows],
                    dtype=object,
                ),
                predicted,
            )
        )

    if len(generated_rows) != 2038:
        raise E2ProbabilityExportError(
            "E2 probability export must contain 2,038 rows"
        )
    validation = _validate_existing_predictions(
        generated_rows,
        existing_predictions,
    )

    true_labels = np.asarray(
        [row["true_label"] for row in generated_rows],
        dtype=object,
    )
    predicted_labels = np.asarray(
        [row["predicted_label"] for row in generated_rows],
        dtype=object,
    )
    metrics = _metric_block(true_labels, predicted_labels)
    metrics["fold_mean"] = {
        "accuracy": float(
            np.mean([fold["accuracy"] for fold in fold_metrics])
        ),
        "macro_f1": float(
            np.mean([fold["macro_f1"] for fold in fold_metrics])
        ),
        "neutral_f1": float(
            np.mean(
                [
                    fold["per_class"]["neutral"]["f1"]
                    for fold in fold_metrics
                ]
            )
        ),
    }
    metrics["folds"] = fold_metrics

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(generated_rows)

    return E2ProbabilityExportResult(
        rows=tuple(generated_rows),
        metrics=metrics,
        validation=validation,
    )


def main() -> None:
    result = export_e2_probabilities()
    print(json.dumps(
        {
            "output_rows": len(result.rows),
            "validation": result.validation,
            "metrics": result.metrics,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()


__all__ = [
    "E2ProbabilityExportError",
    "E2ProbabilityExportResult",
    "export_e2_probabilities",
]
