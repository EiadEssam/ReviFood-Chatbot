"""Build a human annotation dataset without assigning human labels."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import random
from typing import Any, Sequence


_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENRICHMENT_CSV = (
    Path(__file__).resolve().parent / "enrichment_cleaned.csv"
)
DEFAULT_ORIGINAL_CSV = (
    _REPO_ROOT / "Milestone1" / "reviews_clean Yas.csv"
)
DEFAULT_ANNOTATION_CSV = (
    Path(__file__).resolve().parent / "human_annotation.csv"
)
DEFAULT_WEAK_LABEL_CSV = (
    Path(__file__).resolve().parent / "weak_label_reference.csv"
)
DEFAULT_AUDIT_JSON = (
    Path(__file__).resolve().parent / "annotation_audit.json"
)

HUMAN_LABEL_OPTIONS = ("positive", "negative", "neutral", "unclear")
HEURISTIC_LANGUAGE_TARGETS = {
    "ar": 10,
    "en": 20,
    "mixed": 2,
}

POSITIVE_TERMS = frozenset(
    {
        "amazing",
        "awesome",
        "best",
        "clean",
        "delicious",
        "excellent",
        "fantastic",
        "fast",
        "fresh",
        "friendly",
        "good",
        "great",
        "happy",
        "highly recommend",
        "love",
        "loved",
        "nice",
        "perfect",
        "recommend",
        "recommended",
        "satisfied",
        "tasty",
        "wonderful",
        "worth it",
        "احب",
        "أحب",
        "تحفه",
        "تحفة",
        "جيد",
        "جميل",
        "جميله",
        "حلو",
        "حلوة",
        "حلوه",
        "خرافي",
        "خرافية",
        "ذوق",
        "رائع",
        "رائعه",
        "رائعة",
        "سريع",
        "لذيذ",
        "لذيذه",
        "محترم",
        "مذهل",
        "مذهلة",
        "مميز",
        "ممتاز",
        "ممتازة",
        "ممتازه",
        "نظيف",
        "نظيفة",
        "كويس",
        "كويسة",
        "انصح",
        "أنصح",
    }
)

NEGATIVE_TERMS = frozenset(
    {
        "average",
        "bad",
        "bland",
        "burned",
        "burnt",
        "cold",
        "complaint",
        "delay",
        "delayed",
        "dirty",
        "disappointing",
        "disappointed",
        "disgusting",
        "do not recommend",
        "expensive",
        "greasy",
        "hate",
        "hated",
        "horrible",
        "issue",
        "late",
        "mediocre",
        "missing",
        "never again",
        "not available",
        "not clean",
        "not fresh",
        "not friendly",
        "not good",
        "not recommend",
        "not tasty",
        "not worth",
        "overcooked",
        "overpriced",
        "poor",
        "problem",
        "raw",
        "rude",
        "salty",
        "slow",
        "small portion",
        "soggy",
        "stale",
        "terrible",
        "undercooked",
        "unfriendly",
        "wait",
        "waiting",
        "waste",
        "worst",
        "wrong",
        "اسوأ",
        "اسوء",
        "اخر مره",
        "آخر مره",
        "اخر مرة",
        "آخر مرة",
        "بطيء",
        "بطيئ",
        "بطيئة",
        "رديء",
        "رديئ",
        "رديئة",
        "رديئه",
        "سوء",
        "سيء",
        "سئ",
        "ضعيف",
        "ضعيفة",
        "علي قد",
        "غير جيد",
        "غير كويس",
        "غير لذيذ",
        "غير نظيف",
        "غير طازج",
        "فاشل",
        "فاشلة",
        "فشل",
        "فشلانه",
        "قذر",
        "قرف",
        "كارثة",
        "كارثي",
        "كارثية",
        "لا انصح",
        "لا أنصح",
        "لا يستحق",
        "لا يستاهل",
        "لن اكرر",
        "لن اتكرر",
        "مقرف",
        "مقرفة",
        "مقرفه",
        "مقزز",
        "مقززة",
        "مكروه",
        "مكروهة",
        "ممل",
        "مملة",
        "مستاهلش",
        "مستهلش",
        "متأخر",
        "تأخير",
        "مش حلو",
        "مش حلوة",
        "مش كويس",
        "مش كويسة",
        "مش ممتاز",
        "مش عاجبني",
        "مش طيب",
        "مش طيبة",
        "مش نظيف",
        "مش نظيفة",
        "مش هكرر",
        "مش هتكرر",
        "مفيش",
        "نظافة صفر",
        "وحش",
        "وحشة",
        "وحشه",
        "غالي",
        "غاليه",
    }
)


class AnnotationDatasetError(ValueError):
    """Raised when annotation inputs cannot be safely adapted."""


@dataclass(frozen=True)
class AnnotationSelection:
    rows: tuple[dict[str, str], ...]
    weak_label_reference: tuple[dict[str, str], ...]
    audit: dict[str, Any]


def _path(value: os.PathLike[str] | str) -> Path:
    return Path(value)


def _read_csv(path: Path, required_fields: Sequence[str]) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or ())
            missing = [
                field for field in required_fields if field not in fieldnames
            ]
            if missing:
                raise AnnotationDatasetError(
                    f"{path.name} missing required columns: "
                    f"{', '.join(missing)}"
                )
            return list(reader)
    except OSError as error:
        raise AnnotationDatasetError(
            f"could not read CSV: {path}"
        ) from error


def _held_out_test_place_ids(path: Path) -> set[str]:
    rows = _read_csv(path, ("placeId", "split"))
    return {
        row["placeId"]
        for row in rows
        if row.get("split") == "test" and row.get("placeId")
    }


def _term_matches(text: str, terms: frozenset[str]) -> tuple[str, ...]:
    normalized = f" {text.casefold()} "
    matches = [
        term
        for term in terms
        if f" {term.casefold()} " in normalized
    ]
    return tuple(sorted(matches))


def _opposite_polarity_matches(
    row: dict[str, str],
) -> tuple[str, ...]:
    text = row.get("text_final", "")
    weak_label = row.get("weak_label", "")
    if weak_label == "positive":
        return _term_matches(text, NEGATIVE_TERMS)
    if weak_label == "negative":
        return _term_matches(text, POSITIVE_TERMS)
    return ()


def _selection_rank(row: dict[str, str]) -> tuple[int, int, str]:
    matches = _opposite_polarity_matches(row)
    return (
        -len(matches),
        -int(row.get("n_words", "0") or "0"),
        row["review_id"],
    )


def _balanced_heuristic_rows(
    rows: Sequence[dict[str, str]],
    sample_per_weak_label: int,
    seed: int,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    by_weak_label: dict[str, list[dict[str, str]]] = {
        "positive": [],
        "negative": [],
    }
    for row in rows:
        if row.get("weak_label") not in by_weak_label:
            continue
        if _opposite_polarity_matches(row):
            by_weak_label[row["weak_label"]].append(row)

    selected: list[dict[str, str]] = []
    candidate_counts: dict[str, Any] = {}
    selected_counts: dict[str, Any] = {}
    rng = random.Random(seed)

    for weak_label in ("positive", "negative"):
        pool = by_weak_label[weak_label]
        language_counts = Counter(
            row.get("detected_language", "none") for row in pool
        )
        candidate_counts[weak_label] = {
            language: count
            for language, count in sorted(language_counts.items())
        }

        language_pools: dict[str, list[dict[str, str]]] = {}
        for row in pool:
            language_pools.setdefault(
                row.get("detected_language", "none"), []
            ).append(row)

        chosen: list[dict[str, str]] = []
        for language in ("ar", "en", "mixed"):
            language_rows = language_pools.get(language, [])
            if not language_rows:
                continue
            target = HEURISTIC_LANGUAGE_TARGETS[language]
            ranked = sorted(language_rows, key=_selection_rank)
            if len(ranked) < target:
                raise AnnotationDatasetError(
                    f"not enough {language} candidates for "
                    f"{weak_label} weak-label sample"
                )
            # Randomize only within equal heuristic-rank ties.
            tied_groups: list[list[dict[str, str]]] = []
            for row in ranked:
                rank = _selection_rank(row)
                if tied_groups and _selection_rank(tied_groups[-1][0]) == rank:
                    tied_groups[-1].append(row)
                else:
                    tied_groups.append([row])
            for group in tied_groups:
                rng.shuffle(group)
            shuffled_ranked = [
                row for group in tied_groups for row in group
            ]
            chosen.extend(shuffled_ranked[:target])

        if len(chosen) != sample_per_weak_label:
            raise AnnotationDatasetError(
                f"could not select {sample_per_weak_label} "
                f"{weak_label} weak-label candidates"
            )
        selected.extend(chosen)
        selected_counts[weak_label] = {
            language: sum(
                row.get("detected_language", "none") == language
                for row in chosen
            )
            for language in ("ar", "en", "mixed")
        }

    return selected, {
        "candidate_counts_by_weak_label": candidate_counts,
        "selected_counts_by_weak_label": selected_counts,
    }


def build_annotation_dataset(
    enrichment_rows: Sequence[dict[str, str]],
    held_out_test_place_ids: set[str],
    sample_per_weak_label: int = 32,
    seed: int = 20261215,
) -> AnnotationSelection:
    """Select three-star rows plus a balanced opposite-polarity sample."""
    if sample_per_weak_label < 1:
        raise AnnotationDatasetError(
            "sample_per_weak_label must be positive"
        )

    test_overlap = [
        row["review_id"]
        for row in enrichment_rows
        if row.get("place_id") in held_out_test_place_ids
    ]
    if test_overlap:
        raise AnnotationDatasetError(
            "held-out test restaurant overlap detected"
        )

    three_star_rows = [
        row for row in enrichment_rows if row.get("stars") == "3"
    ]
    heuristic_rows, heuristic_audit = _balanced_heuristic_rows(
        enrichment_rows,
        sample_per_weak_label,
        seed,
    )

    selected = list(three_star_rows) + heuristic_rows
    selected_ids = [row["review_id"] for row in selected]
    if len(selected_ids) != len(set(selected_ids)):
        raise AnnotationDatasetError(
            "annotation selection contains duplicate review IDs"
        )

    annotation_rows: list[dict[str, str]] = []
    weak_reference_rows: list[dict[str, str]] = []
    for row in selected:
        is_three_star = row.get("stars") == "3"
        matches = _opposite_polarity_matches(row)
        reason = (
            "three_star_all"
            if is_three_star
            else "opposite_polarity_text"
        )
        annotation_rows.append(
            {
                "review_id": row["review_id"],
                "place_id": row["place_id"],
                "title": row.get("title", ""),
                "source_area": row.get("source_area", ""),
                "text_raw": row.get("text_raw", ""),
                "detected_language": row.get("detected_language", ""),
                "original_language": row.get("original_language", ""),
                "source_language": row.get("source_language", ""),
                "published_at": row.get("published_at", ""),
                "source_file": row.get("source_file", ""),
                "source_path": row.get("source_path", ""),
                "source_index": row.get("source_index", ""),
                "selection_reason": reason,
                "heuristic_matches": "|".join(matches),
                "human_label": "",
                "annotation_notes": "",
            }
        )
        weak_reference_rows.append(
            {
                "review_id": row["review_id"],
                "place_id": row["place_id"],
                "stars": row.get("stars", ""),
                "weak_label": row.get("weak_label", ""),
                "source_file": row.get("source_file", ""),
                "source_index": row.get("source_index", ""),
            }
        )

    reason_counts = Counter(
        row["selection_reason"] for row in annotation_rows
    )
    reason_language_counts: dict[str, Any] = {}
    for reason in ("three_star_all", "opposite_polarity_text"):
        reason_language_counts[reason] = {
            language: sum(
                row["selection_reason"] == reason
                and row["detected_language"] == language
                for row in annotation_rows
            )
            for language in sorted(
                {
                    row["detected_language"]
                    for row in annotation_rows
                    if row["selection_reason"] == reason
                }
            )
        }

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selected_total": len(annotation_rows),
        "selection_reason_counts": dict(
            sorted(reason_counts.items())
        ),
        "selection_reason_language_counts": reason_language_counts,
        "selected_language_counts": {
            language: sum(
                row["detected_language"] == language
                for row in annotation_rows
            )
            for language in sorted(
                {row["detected_language"] for row in annotation_rows}
            )
        },
        "weak_label_reference_counts": {
            label: sum(
                row["weak_label"] == label
                for row in weak_reference_rows
            )
            for label in ("negative", "neutral", "positive")
        },
        "heuristic": heuristic_audit,
        "heuristic_language_targets": HEURISTIC_LANGUAGE_TARGETS,
        "held_out_test_restaurants": {
            "excluded_place_count": len(held_out_test_place_ids),
            "remaining_place_ids": [],
        },
        "human_label_options": list(HUMAN_LABEL_OPTIONS),
    }
    return AnnotationSelection(
        rows=tuple(annotation_rows),
        weak_label_reference=tuple(weak_reference_rows),
        audit=audit,
    )


def _write_csv(
    path: Path,
    rows: Sequence[dict[str, str]],
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_annotation_dataset(
    selection: AnnotationSelection,
    annotation_csv_path: os.PathLike[str] | str | None = None,
    weak_label_csv_path: os.PathLike[str] | str | None = None,
    audit_json_path: os.PathLike[str] | str | None = None,
) -> tuple[Path, Path, Path]:
    """Export annotation, weak-label reference, and audit files."""
    annotation_path = _path(
        annotation_csv_path or DEFAULT_ANNOTATION_CSV
    )
    weak_label_path = _path(
        weak_label_csv_path or DEFAULT_WEAK_LABEL_CSV
    )
    audit_path = _path(audit_json_path or DEFAULT_AUDIT_JSON)

    annotation_fields = (
        "review_id",
        "place_id",
        "title",
        "source_area",
        "text_raw",
        "detected_language",
        "original_language",
        "source_language",
        "published_at",
        "source_file",
        "source_path",
        "source_index",
        "selection_reason",
        "heuristic_matches",
        "human_label",
        "annotation_notes",
    )
    weak_label_fields = (
        "review_id",
        "place_id",
        "stars",
        "weak_label",
        "source_file",
        "source_index",
    )
    _write_csv(
        annotation_path,
        selection.rows,
        annotation_fields,
    )
    _write_csv(
        weak_label_path,
        selection.weak_label_reference,
        weak_label_fields,
    )
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(selection.audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return annotation_path, weak_label_path, audit_path


def run_annotation_dataset(
    enrichment_csv_path: os.PathLike[str] | str | None = None,
    original_csv_path: os.PathLike[str] | str | None = None,
    annotation_csv_path: os.PathLike[str] | str | None = None,
    weak_label_csv_path: os.PathLike[str] | str | None = None,
    audit_json_path: os.PathLike[str] | str | None = None,
) -> tuple[AnnotationSelection, Path, Path, Path]:
    """Load enrichment CSV, select rows, and export annotation artifacts."""
    enrichment_path = _path(
        enrichment_csv_path or DEFAULT_ENRICHMENT_CSV
    )
    original_path = _path(
        original_csv_path or DEFAULT_ORIGINAL_CSV
    )
    rows = _read_csv(
        enrichment_path,
        (
            "review_id",
            "place_id",
            "text_raw",
            "text_final",
            "detected_language",
            "stars",
            "weak_label",
            "source_file",
            "source_path",
            "source_index",
        ),
    )
    test_place_ids = _held_out_test_place_ids(original_path)
    selection = build_annotation_dataset(rows, test_place_ids)
    paths = export_annotation_dataset(
        selection,
        annotation_csv_path=annotation_csv_path,
        weak_label_csv_path=weak_label_csv_path,
        audit_json_path=audit_json_path,
    )
    return selection, *paths


__all__ = [
    "AnnotationDatasetError",
    "AnnotationSelection",
    "HUMAN_LABEL_OPTIONS",
    "NEGATIVE_TERMS",
    "POSITIVE_TERMS",
    "build_annotation_dataset",
    "export_annotation_dataset",
    "run_annotation_dataset",
]
