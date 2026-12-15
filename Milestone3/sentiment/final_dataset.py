"""Build the final sentiment development dataset from validated sources."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


_REPO_ROOT = Path(__file__).resolve().parents[2]
_SENTIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_ORIGINAL_CSV = (
    _REPO_ROOT / "Milestone1" / "reviews_clean Yas.csv"
)
DEFAULT_ENRICHMENT_CSV = (
    _SENTIMENT_DIR / "enrichment_cleaned.csv"
)
DEFAULT_HUMAN_ANNOTATION_CSV = (
    _SENTIMENT_DIR / "human_annotation_completed.csv"
)
DEFAULT_NEUTRAL_RECOVERY_CSV = (
    _SENTIMENT_DIR / "neutral_recovery_completed.csv"
)
DEFAULT_FINAL_CSV = _SENTIMENT_DIR / "final_development.csv"
DEFAULT_AUDIT_JSON = (
    _SENTIMENT_DIR / "final_dataset_audit.json"
)

VALID_LABELS = frozenset(
    {"positive", "negative", "neutral", "unclear"}
)
MODEL_LABELS = frozenset(
    {"positive", "negative", "neutral"}
)


class FinalDatasetError(ValueError):
    """Raised when final dataset inputs cannot be safely merged."""


@dataclass(frozen=True)
class AnnotationEntry:
    review_id: str
    place_id: str
    label: str
    annotation_notes: str
    provenance: str
    source_file: str
    source_index: str


@dataclass(frozen=True)
class FinalDatasetResult:
    rows: tuple[dict[str, str], ...]
    audit: dict[str, Any]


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
                raise FinalDatasetError(
                    f"{path.name} missing required columns: "
                    f"{', '.join(missing)}"
                )
            return list(reader)
    except OSError as error:
        raise FinalDatasetError(
            f"could not read CSV: {path}"
        ) from error


def _validate_annotation_map(
    rows: Sequence[dict[str, str]],
    source_name: str,
) -> dict[str, AnnotationEntry]:
    entries: dict[str, AnnotationEntry] = {}
    for row in rows:
        review_id = row.get("review_id", "")
        place_id = row.get("place_id", "")
        label = row.get("human_label", "")
        if not review_id:
            raise FinalDatasetError(
                f"{source_name} contains an empty review_id"
            )
        if review_id in entries:
            raise FinalDatasetError(
                f"{source_name} contains duplicate review_id {review_id}"
            )
        if not place_id:
            raise FinalDatasetError(
                f"{source_name} review {review_id} has empty place_id"
            )
        if label not in VALID_LABELS:
            raise FinalDatasetError(
                f"{source_name} review {review_id} has invalid label "
                f"{label!r}"
            )
        entries[review_id] = AnnotationEntry(
            review_id=review_id,
            place_id=place_id,
            label=label,
            annotation_notes=row.get("annotation_notes", ""),
            provenance="ai_assisted",
            source_file=source_name,
            source_index=row.get("source_index", ""),
        )
    return entries


def _merge_annotation_maps(
    human_entries: Mapping[str, AnnotationEntry],
    recovery_entries: Mapping[str, AnnotationEntry],
) -> dict[str, AnnotationEntry]:
    overlap = set(human_entries) & set(recovery_entries)
    if overlap:
        conflicts = [
            review_id
            for review_id in overlap
            if human_entries[review_id].label
            != recovery_entries[review_id].label
        ]
        if conflicts:
            raise FinalDatasetError(
                "annotation label conflicts: "
                + ", ".join(sorted(conflicts))
            )
        raise FinalDatasetError(
            "duplicate annotation review IDs across sources: "
            + ", ".join(sorted(overlap))
        )
    merged = dict(human_entries)
    merged.update(recovery_entries)
    return merged


def _validate_annotation_ids(
    annotations: Mapping[str, AnnotationEntry],
    enrichment_rows: Sequence[dict[str, str]],
) -> None:
    enrichment_by_id = {
        row["review_id"]: row for row in enrichment_rows
    }
    if len(enrichment_by_id) != len(enrichment_rows):
        raise FinalDatasetError(
            "enrichment dataset contains duplicate review IDs"
        )

    unknown = sorted(set(annotations) - set(enrichment_by_id))
    if unknown:
        raise FinalDatasetError(
            "annotation IDs absent from enrichment: "
            + ", ".join(unknown)
        )

    mismatched_places = sorted(
        review_id
        for review_id, entry in annotations.items()
        if entry.place_id
        != enrichment_by_id[review_id].get("place_id", "")
    )
    if mismatched_places:
        raise FinalDatasetError(
            "annotation place_id mismatches: "
            + ", ".join(mismatched_places)
        )


def _original_dataset_state(
    rows: Sequence[dict[str, str]],
) -> tuple[set[str], set[str], set[str]]:
    review_ids = {
        row["reviewId"] for row in rows if row.get("reviewId")
    }
    test_place_ids = {
        row["placeId"]
        for row in rows
        if row.get("split") == "test" and row.get("placeId")
    }
    test_review_ids = {
        row["reviewId"]
        for row in rows
        if row.get("split") == "test" and row.get("reviewId")
    }
    return review_ids, test_place_ids, test_review_ids


def _final_row(
    *,
    review_id: str,
    place_id: str,
    title: str,
    source_area: str,
    text_raw: str,
    text_clean: str,
    text_emoji_text: str,
    text_model: str,
    text_final: str,
    text_tfidf: str,
    detected_language: str,
    original_language: str,
    source_language: str,
    published_at: str,
    original_sentiment: str,
    weak_label: str,
    human_label: str,
    final_label: str,
    label_source: str,
    annotation_provenance: str,
    annotation_notes: str,
    split: str,
    source_file: str,
    source_path: str,
    source_index: str,
    original_dataset: str,
) -> dict[str, str]:
    return {
        "review_id": review_id,
        "place_id": place_id,
        "title": title,
        "source_area": source_area,
        "text_raw": text_raw,
        "text_clean": text_clean,
        "text_emoji_text": text_emoji_text,
        "text_model": text_model,
        "text_final": text_final,
        "text_tfidf": text_tfidf,
        "published_at": published_at,
        "detected_language": detected_language,
        "original_language": original_language,
        "source_language": source_language,
        "original_sentiment": original_sentiment,
        "weak_label": weak_label,
        "human_label": human_label,
        "sentiment": final_label,
        "label_source": label_source,
        "annotation_provenance": annotation_provenance,
        "annotation_notes": annotation_notes,
        "split": split,
        "source_file": source_file,
        "source_path": source_path,
        "source_index": source_index,
        "original_dataset": original_dataset,
    }


def build_final_dataset(
    original_rows: Sequence[dict[str, str]],
    enrichment_rows: Sequence[dict[str, str]],
    human_annotation_rows: Sequence[dict[str, str]],
    neutral_recovery_rows: Sequence[dict[str, str]],
    expected_development_total: int = 4108,
    expected_neutral_total: int = 231,
) -> FinalDatasetResult:
    """Merge original development and enrichment rows with annotations."""
    original_review_ids, test_place_ids, test_review_ids = (
        _original_dataset_state(original_rows)
    )
    enrichment_by_id = {
        row["review_id"]: row for row in enrichment_rows
    }
    if len(enrichment_by_id) != len(enrichment_rows):
        raise FinalDatasetError(
            "enrichment dataset contains duplicate review IDs"
        )

    overlap = set(original_review_ids) & set(enrichment_by_id)
    if overlap:
        raise FinalDatasetError(
            "duplicate review IDs across original and enrichment: "
            + ", ".join(sorted(overlap))
        )

    human_entries = _validate_annotation_map(
        human_annotation_rows,
        "human_annotation_completed.csv",
    )
    recovery_entries = _validate_annotation_map(
        neutral_recovery_rows,
        "neutral_recovery_completed.csv",
    )
    annotations = _merge_annotation_maps(
        human_entries,
        recovery_entries,
    )
    _validate_annotation_ids(annotations, enrichment_rows)

    test_place_overlap = sorted(
        {
            row["place_id"]
            for row in enrichment_rows
            if row.get("place_id") in test_place_ids
        }
    )
    if test_place_overlap:
        raise FinalDatasetError(
            "held-out test place overlap: "
            + ", ".join(test_place_overlap)
        )

    final_rows: list[dict[str, str]] = []
    original_dev_rows = [
        row
        for row in original_rows
        if row.get("usable") == "True"
        and row.get("split") in {"train", "val"}
    ]
    original_test_rows = [
        row for row in original_rows if row.get("split") == "test"
    ]

    for row in original_dev_rows:
        original_sentiment = row["sentiment"]
        final_rows.append(
            _final_row(
                review_id=row["reviewId"],
                place_id=row["placeId"],
                title=row.get("title", ""),
                source_area=row.get("area", ""),
                text_raw=row.get("text_raw", ""),
                text_clean=row.get("text_clean", ""),
                text_emoji_text=row.get("text_emoji_text", ""),
                text_model=row.get("text_model", ""),
                text_final=row.get("text_final", ""),
                text_tfidf=row.get("text_tfidf", ""),
                detected_language=row.get("language", ""),
                original_language=row.get("language", ""),
                source_language=row.get("language", ""),
                published_at=row.get("publishedAtDate", ""),
                original_sentiment=original_sentiment,
                weak_label=original_sentiment,
                human_label="",
                final_label=original_sentiment,
                label_source="original_milestone1",
                annotation_provenance="",
                annotation_notes="",
                split=row["split"],
                source_file="reviews_clean Yas.csv",
                source_path="Milestone1/reviews_clean Yas.csv",
                source_index="",
                original_dataset="milestone1",
            )
        )

    unclear_ids: list[str] = []
    annotated_ids: list[str] = []
    changed_label_ids: list[str] = []
    label_source_counts: Counter[str] = Counter()
    for row in enrichment_rows:
        review_id = row["review_id"]
        weak_label = row["weak_label"]
        annotation = annotations.get(review_id)
        if annotation is not None:
            annotated_ids.append(review_id)
            if annotation.label == "unclear":
                unclear_ids.append(review_id)
                continue
            human_label = annotation.label
            final_label = human_label
            label_source = annotation.source_file
            annotation_provenance = annotation.provenance
            annotation_notes = annotation.annotation_notes
        else:
            human_label = ""
            final_label = weak_label
            label_source = "enrichment_weak_label"
            annotation_provenance = ""
            annotation_notes = ""

        if final_label != weak_label:
            changed_label_ids.append(review_id)
        label_source_counts[label_source] += 1
        final_rows.append(
            _final_row(
                review_id=review_id,
                place_id=row["place_id"],
                title=row.get("title", ""),
                source_area=row.get("source_area", ""),
                text_raw=row.get("text_raw", ""),
                text_clean=row.get("text_clean", ""),
                text_emoji_text=row.get("text_emoji_text", ""),
                text_model=row.get("text_model", ""),
                text_final=row.get("text_final", ""),
                text_tfidf=row.get("text_tfidf", ""),
                detected_language=row.get("detected_language", ""),
                original_language=row.get("original_language", ""),
                source_language=row.get("source_language", ""),
                published_at=row.get("published_at", ""),
                original_sentiment=weak_label,
                weak_label=weak_label,
                human_label=human_label,
                final_label=final_label,
                label_source=label_source,
                annotation_provenance=annotation_provenance,
                annotation_notes=annotation_notes,
                split="train",
                source_file=row.get("source_file", ""),
                source_path=row.get("source_path", ""),
                source_index=row.get("source_index", ""),
                original_dataset="enrichment",
            )
        )

    final_ids = [row["review_id"] for row in final_rows]
    if len(final_ids) != len(set(final_ids)):
        raise FinalDatasetError(
            "final dataset contains duplicate review IDs"
        )

    final_sentiment_counts = Counter(
        row["sentiment"] for row in final_rows
    )
    final_language_counts = Counter(
        row["detected_language"] for row in final_rows
    )
    final_split_counts = Counter(row["split"] for row in final_rows)
    label_source_counts["original_milestone1"] = len(
        original_dev_rows
    )

    discrepancy = {
        "development_total": (
            len(final_rows) - expected_development_total
        ),
        "neutral_total": (
            final_sentiment_counts["neutral"] - expected_neutral_total
        ),
    }
    validation_place_ids = sorted(
        {
            row["placeId"]
            for row in original_rows
            if row.get("split") == "val"
            and row.get("placeId")
        }
    )
    validation_place_overlap = [
        row
        for row in final_rows
        if row.get("original_dataset") == "enrichment"
        and row.get("place_id") in validation_place_ids
    ]
    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "expected_totals": {
            "development_reviews": expected_development_total,
            "neutral_reviews": expected_neutral_total,
        },
        "actual_totals": {
            "development_reviews": len(final_rows),
            "neutral_reviews": final_sentiment_counts["neutral"],
        },
        "discrepancies": discrepancy,
        "original_dataset": {
            "all_rows": len(original_rows),
            "development_rows": len(original_dev_rows),
            "test_rows": len(original_test_rows),
            "test_review_ids": len(test_review_ids),
            "test_place_ids": len(test_place_ids),
            "split_counts": dict(
                sorted(Counter(row["split"] for row in original_rows).items())
            ),
            "development_split_counts": dict(
                sorted(
                    Counter(row["split"] for row in original_dev_rows).items()
                )
            ),
        },
        "enrichment": {
            "input_rows": len(enrichment_rows),
            "excluded_unclear_rows": len(unclear_ids),
            "excluded_unclear_review_ids": unclear_ids,
            "final_rows": len(final_rows) - len(original_dev_rows),
            "split_counts": {"train": len(final_rows) - len(original_dev_rows)},
        },
        "annotation_validation": {
            "human_annotation_rows": len(human_annotation_rows),
            "neutral_recovery_rows": len(neutral_recovery_rows),
            "merged_annotation_rows": len(annotations),
            "annotated_enrichment_rows": len(annotated_ids),
            "annotation_provenance": "ai_assisted",
            "conflicts": [],
        },
        "held_out_test_restaurants": {
            "excluded_place_count": len(test_place_ids),
            "enrichment_overlap_place_ids": test_place_overlap,
            "remaining_place_ids": [],
        },
        "final_sentiment_distribution": dict(
            sorted(final_sentiment_counts.items())
        ),
        "final_language_distribution": dict(
            sorted(final_language_counts.items())
        ),
        "final_split_counts": dict(
            sorted(final_split_counts.items())
        ),
        "label_sources": dict(
            sorted(label_source_counts.items())
        ),
        "changed_labels": {
            "count": len(changed_label_ids),
            "review_ids": changed_label_ids,
        },
        "cv_fold_safety": {
            "enrichment_split": "train",
            "validation_place_filter_required": True,
            "validation_place_ids": validation_place_ids,
            "validation_place_overlap_review_count": len(
                validation_place_overlap
            ),
            "validation_place_overlap_place_count": len(
                {
                    row["place_id"]
                    for row in validation_place_overlap
                }
            ),
            "fold_filter_helper": (
                "filter_enrichment_for_validation_places"
            ),
        },
    }
    return FinalDatasetResult(
        rows=tuple(final_rows),
        audit=audit,
    )


def filter_enrichment_for_validation_places(
    rows: Sequence[dict[str, str]],
    validation_place_ids: set[str],
) -> tuple[dict[str, str], ...]:
    """Exclude enrichment rows for a fold's validation place groups."""
    return tuple(
        row
        for row in rows
        if not (
            row.get("original_dataset") == "enrichment"
            and row.get("place_id") in validation_place_ids
        )
    )


def export_final_dataset(
    result: FinalDatasetResult,
    final_csv_path: os.PathLike[str] | str | None = None,
    audit_json_path: os.PathLike[str] | str | None = None,
) -> tuple[Path, Path]:
    """Export the final development CSV and audit JSON."""
    csv_path = _path(final_csv_path or DEFAULT_FINAL_CSV)
    json_path = _path(audit_json_path or DEFAULT_AUDIT_JSON)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = (
        "review_id",
        "place_id",
        "title",
        "source_area",
        "text_raw",
        "text_clean",
        "text_emoji_text",
        "text_model",
        "text_final",
        "text_tfidf",
        "published_at",
        "detected_language",
        "original_language",
        "source_language",
        "original_sentiment",
        "weak_label",
        "human_label",
        "sentiment",
        "label_source",
        "annotation_provenance",
        "annotation_notes",
        "split",
        "source_file",
        "source_path",
        "source_index",
        "original_dataset",
    )
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(result.rows)

    json_path.write_text(
        json.dumps(result.audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return csv_path, json_path


def run_final_dataset(
    original_csv_path: os.PathLike[str] | str | None = None,
    enrichment_csv_path: os.PathLike[str] | str | None = None,
    human_annotation_csv_path: os.PathLike[str] | str | None = None,
    neutral_recovery_csv_path: os.PathLike[str] | str | None = None,
    final_csv_path: os.PathLike[str] | str | None = None,
    audit_json_path: os.PathLike[str] | str | None = None,
) -> tuple[FinalDatasetResult, Path, Path]:
    """Load, validate, merge, and export the final development dataset."""
    original_rows = _read_csv(
        _path(original_csv_path or DEFAULT_ORIGINAL_CSV),
        (
            "reviewId",
            "placeId",
            "text_raw",
            "text_clean",
            "text_emoji_text",
            "text_model",
            "text_final",
            "text_tfidf",
            "language",
            "sentiment",
            "usable",
            "split",
        ),
    )
    enrichment_rows = _read_csv(
        _path(enrichment_csv_path or DEFAULT_ENRICHMENT_CSV),
        (
            "review_id",
            "place_id",
            "text_raw",
            "text_clean",
            "text_emoji_text",
            "text_model",
            "text_final",
            "text_tfidf",
            "detected_language",
            "weak_label",
        ),
    )
    human_rows = _read_csv(
        _path(
            human_annotation_csv_path
            or DEFAULT_HUMAN_ANNOTATION_CSV
        ),
        ("review_id", "place_id", "human_label"),
    )
    recovery_rows = _read_csv(
        _path(
            neutral_recovery_csv_path
            or DEFAULT_NEUTRAL_RECOVERY_CSV
        ),
        ("review_id", "place_id", "human_label"),
    )
    result = build_final_dataset(
        original_rows,
        enrichment_rows,
        human_rows,
        recovery_rows,
    )
    csv_path, json_path = export_final_dataset(
        result,
        final_csv_path=final_csv_path,
        audit_json_path=audit_json_path,
    )
    return result, csv_path, json_path


__all__ = [
    "DEFAULT_AUDIT_JSON",
    "DEFAULT_ENRICHMENT_CSV",
    "DEFAULT_FINAL_CSV",
    "DEFAULT_HUMAN_ANNOTATION_CSV",
    "DEFAULT_NEUTRAL_RECOVERY_CSV",
    "DEFAULT_ORIGINAL_CSV",
    "FinalDatasetError",
    "FinalDatasetResult",
    "build_final_dataset",
    "export_final_dataset",
    "filter_enrichment_for_validation_places",
    "run_final_dataset",
]
