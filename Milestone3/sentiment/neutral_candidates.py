"""Build blind and prioritized neutral-candidate annotation exports."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
from typing import Any, Sequence


_REPO_ROOT = Path(__file__).resolve().parents[2]
_SENTIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_ENRICHMENT_CSV = _SENTIMENT_DIR / "enrichment_cleaned.csv"
DEFAULT_ANNOTATED_CSV = _SENTIMENT_DIR / "human_annotation.csv"
DEFAULT_ORIGINAL_CSV = (
    _REPO_ROOT / "Milestone1" / "reviews_clean Yas.csv"
)
DEFAULT_BLIND_CSV = _SENTIMENT_DIR / "remaining_blind.csv"
DEFAULT_CANDIDATE_CSV = _SENTIMENT_DIR / "neutral_candidates.csv"
DEFAULT_AUDIT_JSON = _SENTIMENT_DIR / "neutral_candidates_audit.json"

HUMAN_LABEL_OPTIONS = ("positive", "negative", "neutral", "unclear")

CONTRAST_TERMS = frozenset(
    {
        "although",
        "but",
        "however",
        "nevertheless",
        "on the other hand",
        "though",
        "whereas",
        "while",
        "yet",
        "بس",
        "برغم",
        "رغم",
        "على الرغم",
        "في حين",
        "في المقابل",
        "لكن",
        "مع ان",
        "مع أنه",
        "مع انه",
        "مع ذلك",
        "ولكن",
        "ومع ذلك",
    }
)

MODERATE_TERMS = frozenset(
    {
        "acceptable",
        "average",
        "decent",
        "fair",
        "fine",
        "mediocre",
        "moderate",
        "not bad",
        "not great",
        "ok",
        "okay",
        "reasonable",
        "so so",
        "so-so",
        "لا بأس",
        "لا باس",
        "معتدل",
        "معتدلة",
        "مقبول",
        "معقول",
        "متوسط",
        "مش حلو",
        "مش حلوة",
        "مش حلوه",
        "مش سيء",
        "مش سيئ",
        "مش سيئة",
        "مش سيئه",
        "مش كويس",
        "مش كويسة",
        "مش وحش",
        "مش وحشة",
        "مش وحشه",
        "عادي",
        "ولا باس",
        "ولا بأس",
    }
)

FACTUAL_TERMS = frozenset(
    {
        "address",
        "available",
        "branch",
        "closed",
        "delivery",
        "hours",
        "location",
        "menu",
        "open",
        "opening",
        "order",
        "ordered",
        "parking",
        "portion",
        "price",
        "prices",
        "quantity",
        "table",
        "tables",
        "الطلب",
        "الطاولة",
        "الطاولات",
        "الكمية",
        "المنيو",
        "المكان",
        "المينو",
        "السعر",
        "الأسعار",
        "الفرع",
        "مغلق",
        "مفتوح",
        "متوفر",
        "موقع",
        "مكان",
        "اوردر",
        "أوردر",
        "يقع",
        "يوجد",
        "توجد",
    }
)

NEGATION_TERMS = frozenset(
    {
        "can t",
        "cannot",
        "couldn t",
        "didn t",
        "doesn t",
        "don t",
        "hadn t",
        "hasn t",
        "haven t",
        "isn t",
        "never",
        "no",
        "not",
        "without",
        "wasn t",
        "weren t",
        "will not",
        "won t",
        "wouldn t",
        "بدون",
        "لا",
        "لم",
        "لن",
        "ليس",
        "ما",
        "مفيش",
        "مش",
        "غير",
    }
)

POSITIVE_TERMS = frozenset(
    {
        "amazing",
        "awesome",
        "best",
        "clean",
        "delicious",
        "excellent",
        "fantastic",
        "friendly",
        "good",
        "great",
        "love",
        "loved",
        "nice",
        "perfect",
        "recommend",
        "recommended",
        "satisfied",
        "tasty",
        "wonderful",
        "احب",
        "أحب",
        "جيد",
        "جميل",
        "حلو",
        "حلوة",
        "ذوق",
        "رائع",
        "رائعة",
        "سريع",
        "لذيذ",
        "محترم",
        "مميز",
        "ممتاز",
        "ممتازة",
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
        "awful",
        "bad",
        "cold",
        "dirty",
        "disappointing",
        "disappointed",
        "disgusting",
        "do not recommend",
        "expensive",
        "hate",
        "hated",
        "horrible",
        "late",
        "never again",
        "not clean",
        "not fresh",
        "not good",
        "not recommend",
        "not tasty",
        "not worth",
        "overpriced",
        "poor",
        "problem",
        "rude",
        "slow",
        "stale",
        "terrible",
        "unfriendly",
        "worst",
        "wrong",
        "اسوأ",
        "اسوء",
        "بطيء",
        "بطيئة",
        "رديء",
        "رديئ",
        "رديئة",
        "سوء",
        "سيء",
        "سئ",
        "ضعيف",
        "ضعيفة",
        "غير جيد",
        "غير كويس",
        "غير لذيذ",
        "غير نظيف",
        "غير طازج",
        "فاشل",
        "فاشلة",
        "قذر",
        "قرف",
        "كارثة",
        "لا انصح",
        "لا أنصح",
        "لا يستحق",
        "لا يستاهل",
        "لن اكرر",
        "مقرف",
        "مقرفة",
        "مقرفه",
        "مستاهلش",
        "مستهلش",
        "متأخر",
        "تأخير",
        "مش حلو",
        "مش كويس",
        "مش ممتاز",
        "مش عاجبني",
        "مش نظيف",
        "مش نظيفة",
        "مفيش",
        "نظافة صفر",
        "وحش",
        "وحشة",
        "غالي",
        "غاليه",
    }
)


class NeutralCandidateError(ValueError):
    """Raised when neutral candidate inputs cannot be safely adapted."""


@dataclass(frozen=True)
class NeutralCandidate:
    review_id: str
    place_id: str
    text_raw: str
    detected_language: str
    source_file: str
    source_path: str
    source_index: str
    neutral_score: int
    neutral_rank: int
    selection_reason: str
    heuristic_matches: tuple[str, ...]


@dataclass(frozen=True)
class NeutralCandidateResult:
    blind_rows: tuple[dict[str, str], ...]
    candidates: tuple[NeutralCandidate, ...]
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
                raise NeutralCandidateError(
                    f"{path.name} missing required columns: "
                    f"{', '.join(missing)}"
                )
            return list(reader)
    except OSError as error:
        raise NeutralCandidateError(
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
    return tuple(
        sorted(
            term
            for term in terms
            if f" {term.casefold()} " in normalized
        )
    )


def _neutral_evidence(
    row: dict[str, str],
) -> tuple[int, tuple[str, ...], tuple[str, ...]]:
    text = row.get("text_final", "")
    positive = _term_matches(text, POSITIVE_TERMS)
    negative = _term_matches(text, NEGATIVE_TERMS)
    contrast = _term_matches(text, CONTRAST_TERMS)
    moderate = _term_matches(text, MODERATE_TERMS)
    factual = _term_matches(text, FACTUAL_TERMS)
    negation = _term_matches(text, NEGATION_TERMS)

    score = 0
    reasons: list[str] = []
    if positive and negative:
        score += 5
        reasons.append("mixed_polarity")
    if contrast:
        score += 4
        reasons.append("contrast_pattern")
    if moderate:
        score += 4
        reasons.append("moderate_satisfaction")
    if factual:
        score += 2
        reasons.append("factual_description")
    if negation:
        score += 2
        reasons.append("negation_pattern")
    if positive and negative and contrast:
        score += 2
        reasons.append("mixed_contrast")

    matches = tuple(
        sorted(
            set(positive + negative + contrast + moderate + factual + negation)
        )
    )
    return score, tuple(reasons), matches


def build_neutral_candidate_dataset(
    enrichment_rows: Sequence[dict[str, str]],
    annotated_review_ids: set[str],
    held_out_test_place_ids: set[str],
    candidate_threshold: int = 4,
) -> NeutralCandidateResult:
    """Build blind rows and ranked neutral candidates from remaining reviews."""
    if candidate_threshold < 1:
        raise NeutralCandidateError(
            "candidate_threshold must be positive"
        )

    remaining = [
        row
        for row in enrichment_rows
        if row.get("review_id") not in annotated_review_ids
    ]
    if len(remaining) != len(
        {row["review_id"] for row in remaining}
    ):
        raise NeutralCandidateError(
            "remaining enrichment rows contain duplicate review IDs"
        )

    test_overlap = [
        row["review_id"]
        for row in remaining
        if row.get("place_id") in held_out_test_place_ids
    ]
    if test_overlap:
        raise NeutralCandidateError(
            "held-out test restaurant overlap detected"
        )

    blind_rows: list[dict[str, str]] = []
    candidate_rows: list[tuple[int, dict[str, str], tuple[str, ...], tuple[str, ...]]] = []
    for row in remaining:
        blind_rows.append(
            {
                "review_id": row["review_id"],
                "place_id": row["place_id"],
                "text_raw": row.get("text_raw", ""),
                "detected_language": row.get(
                    "detected_language", ""
                ),
                "source_file": row.get("source_file", ""),
                "source_path": row.get("source_path", ""),
                "source_index": row.get("source_index", ""),
                "human_label": "",
                "annotation_notes": "",
            }
        )
        score, reasons, matches = _neutral_evidence(row)
        if score >= candidate_threshold:
            candidate_rows.append(
                (score, row, reasons, matches)
            )

    candidate_rows.sort(
        key=lambda item: (
            -item[0],
            -len(item[2]),
            item[1]["review_id"],
        )
    )
    candidates: list[NeutralCandidate] = []
    for rank, (score, row, reasons, matches) in enumerate(
        candidate_rows, 1
    ):
        candidates.append(
            NeutralCandidate(
                review_id=row["review_id"],
                place_id=row["place_id"],
                text_raw=row.get("text_raw", ""),
                detected_language=row.get(
                    "detected_language", ""
                ),
                source_file=row.get("source_file", ""),
                source_path=row.get("source_path", ""),
                source_index=row.get("source_index", ""),
                neutral_score=score,
                neutral_rank=rank,
                selection_reason="|".join(reasons),
                heuristic_matches=matches,
            )
        )

    candidate_language_counts = Counter(
        candidate.detected_language for candidate in candidates
    )
    reason_counts: Counter[str] = Counter()
    reason_language_counts: dict[str, dict[str, int]] = {}
    for candidate in candidates:
        for reason in candidate.selection_reason.split("|"):
            reason_counts[reason] += 1
            reason_language_counts.setdefault(reason, Counter())[
                candidate.detected_language
            ] += 1

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "annotated_review_ids_excluded": len(annotated_review_ids),
        "remaining_review_count": len(remaining),
        "candidate_threshold": candidate_threshold,
        "candidate_count": len(candidates),
        "candidate_language_counts": {
            language: count
            for language, count in sorted(
                candidate_language_counts.items()
            )
        },
        "candidate_reason_counts": {
            reason: count
            for reason, count in sorted(reason_counts.items())
        },
        "candidate_reason_language_counts": {
            reason: {
                language: count
                for language, count in sorted(
                    reason_language_counts[reason].items()
                )
            }
            for reason in sorted(reason_language_counts)
        },
        "held_out_test_restaurants": {
            "excluded_place_count": len(held_out_test_place_ids),
            "remaining_place_ids": [],
        },
        "human_label_options": list(HUMAN_LABEL_OPTIONS),
    }
    return NeutralCandidateResult(
        blind_rows=tuple(blind_rows),
        candidates=tuple(candidates),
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


def export_neutral_candidate_dataset(
    result: NeutralCandidateResult,
    blind_csv_path: os.PathLike[str] | str | None = None,
    candidate_csv_path: os.PathLike[str] | str | None = None,
    audit_json_path: os.PathLike[str] | str | None = None,
) -> tuple[Path, Path, Path]:
    """Export blind, prioritized candidate, and audit files."""
    blind_path = _path(blind_csv_path or DEFAULT_BLIND_CSV)
    candidate_path = _path(
        candidate_csv_path or DEFAULT_CANDIDATE_CSV
    )
    audit_path = _path(audit_json_path or DEFAULT_AUDIT_JSON)

    blind_fields = (
        "review_id",
        "place_id",
        "text_raw",
        "detected_language",
        "source_file",
        "source_path",
        "source_index",
        "human_label",
        "annotation_notes",
    )
    candidate_fields = (
        "neutral_rank",
        "neutral_score",
        "selection_reason",
        "heuristic_matches",
        "review_id",
        "place_id",
        "text_raw",
        "detected_language",
        "source_file",
        "source_path",
        "source_index",
        "human_label",
        "annotation_notes",
    )
    _write_csv(blind_path, result.blind_rows, blind_fields)
    candidate_rows = [
        {
            "neutral_rank": str(candidate.neutral_rank),
            "neutral_score": str(candidate.neutral_score),
            "selection_reason": candidate.selection_reason,
            "heuristic_matches": "|".join(
                candidate.heuristic_matches
            ),
            "review_id": candidate.review_id,
            "place_id": candidate.place_id,
            "text_raw": candidate.text_raw,
            "detected_language": candidate.detected_language,
            "source_file": candidate.source_file,
            "source_path": candidate.source_path,
            "source_index": candidate.source_index,
            "human_label": "",
            "annotation_notes": "",
        }
        for candidate in result.candidates
    ]
    _write_csv(candidate_path, candidate_rows, candidate_fields)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(result.audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return blind_path, candidate_path, audit_path


def run_neutral_candidate_dataset(
    enrichment_csv_path: os.PathLike[str] | str | None = None,
    annotated_csv_path: os.PathLike[str] | str | None = None,
    original_csv_path: os.PathLike[str] | str | None = None,
    blind_csv_path: os.PathLike[str] | str | None = None,
    candidate_csv_path: os.PathLike[str] | str | None = None,
    audit_json_path: os.PathLike[str] | str | None = None,
) -> tuple[NeutralCandidateResult, Path, Path, Path]:
    """Load source CSVs, build candidates, and export artifacts."""
    enrichment_path = _path(
        enrichment_csv_path or DEFAULT_ENRICHMENT_CSV
    )
    annotated_path = _path(
        annotated_csv_path or DEFAULT_ANNOTATED_CSV
    )
    original_path = _path(
        original_csv_path or DEFAULT_ORIGINAL_CSV
    )
    enrichment_rows = _read_csv(
        enrichment_path,
        (
            "review_id",
            "place_id",
            "text_raw",
            "text_final",
            "detected_language",
            "source_file",
            "source_path",
            "source_index",
        ),
    )
    annotated_rows = _read_csv(annotated_path, ("review_id",))
    annotated_ids = {
        row["review_id"] for row in annotated_rows if row["review_id"]
    }
    test_place_ids = _held_out_test_place_ids(original_path)
    result = build_neutral_candidate_dataset(
        enrichment_rows,
        annotated_ids,
        test_place_ids,
    )
    paths = export_neutral_candidate_dataset(
        result,
        blind_csv_path=blind_csv_path,
        candidate_csv_path=candidate_csv_path,
        audit_json_path=audit_json_path,
    )
    return result, *paths


__all__ = [
    "CONTRAST_TERMS",
    "FACTUAL_TERMS",
    "MODERATE_TERMS",
    "NEGATION_TERMS",
    "NeutralCandidate",
    "NeutralCandidateError",
    "NeutralCandidateResult",
    "build_neutral_candidate_dataset",
    "export_neutral_candidate_dataset",
    "run_neutral_candidate_dataset",
]
