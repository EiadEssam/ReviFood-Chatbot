"""Standard-library adapter for raw enrichment review JSON files."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
import zipfile
import xml.etree.ElementTree as ET

from ..contracts import SentimentLabel
from .preprocessing import (
    PreprocessedReview,
    flag_exact_duplicates,
    flag_near_duplicates,
    near_duplicate_matches,
    preprocess_review,
)


DEFAULT_DOWNLOADS_DIR = Path.home() / "Downloads"
DEFAULT_RAW_PATHS = (
    DEFAULT_DOWNLOADS_DIR
    / "dataset_Google-Maps-Reviews-Scraper_2026-12-15_12-45-05-757.json",
    DEFAULT_DOWNLOADS_DIR
    / "dataset_Google-Maps-Reviews-Scraper_2026-12-15_12-21-19-474.json",
    DEFAULT_DOWNLOADS_DIR
    / "dataset_Google-Maps-Reviews-Scraper_2026-12-01_23-19-17-172.json",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA_PATH = (
    _REPO_ROOT / "Milestone1" / "restaurants_metadata_clean.xlsx"
)
DEFAULT_ORIGINAL_DATASET_PATH = (
    _REPO_ROOT / "Milestone1" / "reviews_clean Yas.csv"
)
DEFAULT_ORIGINAL_RAW_PATHS = (
    _REPO_ROOT / "Reviews fifth settlment.json",
    _REPO_ROOT / "Rehab_first settlment review.json",
)
DEFAULT_CANDIDATE_PATH = (
    _REPO_ROOT / "Milestone2" / "neutral_train_only_candidates.csv"
)
SENTIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_CLEANED_OUTPUT_PATH = SENTIMENT_DIR / "enrichment_cleaned.csv"
DEFAULT_AUDIT_OUTPUT_PATH = SENTIMENT_DIR / "enrichment_audit.json"

REQUIRED_RAW_FIELDS = (
    "reviewId",
    "placeId",
    "title",
    "text",
    "stars",
    "publishedAtDate",
    "originalLanguage",
    "responseFromOwnerText",
    "textTranslated",
    "language",
)

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = (
    "http://schemas.openxmlformats.org/officeDocument/"
    "2006/relationships"
)
_PACKAGE_REL_NS = (
    "http://schemas.openxmlformats.org/package/2006/relationships"
)


class EnrichmentDataError(ValueError):
    """Raised when enrichment input cannot be safely adapted."""


@dataclass(frozen=True)
class SourceProvenance:
    source_file: str
    source_path: str
    source_index: int


@dataclass(frozen=True)
class EnrichmentReview:
    review_id: str
    place_id: str
    title: str | None
    text_raw: str
    stars: int | float
    published_at: str | None
    original_language: str | None
    source_language: str | None
    response_from_owner_text: str | None
    text_translated: str | None
    source_area: str
    weak_label: SentimentLabel
    human_label: None = None
    candidate_overlap: bool = False
    source_provenance: SourceProvenance | None = None
    preprocessed: PreprocessedReview | None = None

    @property
    def source_file(self) -> str:
        if self.source_provenance is None:
            return ""
        return self.source_provenance.source_file

    @property
    def source_path(self) -> str:
        if self.source_provenance is None:
            return ""
        return self.source_provenance.source_path

    @property
    def source_index(self) -> int | None:
        if self.source_provenance is None:
            return None
        return self.source_provenance.source_index

    @property
    def detected_language(self) -> str | None:
        if self.preprocessed is None:
            return None
        return self.preprocessed.language

    @property
    def text_clean(self) -> str | None:
        if self.preprocessed is None:
            return None
        return self.preprocessed.text_clean

    @property
    def text_final(self) -> str | None:
        if self.preprocessed is None:
            return None
        return self.preprocessed.text_final


@dataclass(frozen=True)
class EnrichmentLoadStats:
    input_rows: int
    kept_rows: int
    empty_text_rows: int
    test_restaurant_rows: int
    duplicate_review_rows: int
    original_dataset_overlap_rows: int
    original_raw_overlap_rows: int
    original_clean_overlap_rows: int
    candidate_overlap_rows: int
    source_row_counts: tuple[tuple[str, int], ...]
    kept_review_ids: tuple[str, ...]
    empty_text_review_ids: tuple[str, ...]
    duplicate_review_ids: tuple[str, ...]
    original_dataset_overlap_review_ids: tuple[str, ...]
    original_raw_overlap_review_ids: tuple[str, ...]
    original_clean_overlap_review_ids: tuple[str, ...]
    candidate_overlap_review_ids: tuple[str, ...]
    excluded_test_place_ids: tuple[str, ...]


@dataclass(frozen=True)
class EnrichmentLoadResult:
    reviews: tuple[EnrichmentReview, ...]
    stats: EnrichmentLoadStats


@dataclass(frozen=True)
class EnrichmentFilterStats:
    stage_counts: tuple[tuple[str, int], ...]
    exact_within_review_ids: tuple[str, ...]
    exact_original_review_ids: tuple[str, ...]
    near_original_review_ids: tuple[str, ...]
    near_enrichment_review_ids: tuple[str, ...]
    unusable_review_ids: tuple[str, ...]
    final_review_ids: tuple[str, ...]


@dataclass(frozen=True)
class EnrichmentProcessResult:
    reviews: tuple[EnrichmentReview, ...]
    load_stats: EnrichmentLoadStats
    filter_stats: EnrichmentFilterStats
    sentiment_distribution: tuple[tuple[str, int], ...]
    language_distribution: tuple[tuple[str, int], ...]
    three_star_candidates_by_language: tuple[
        tuple[str, tuple[str, ...]], ...
    ]


def _path(value: os.PathLike[str] | str) -> Path:
    return Path(value)


def _column_index(reference: str) -> int:
    letters = "".join(character for character in reference if character.isalpha())
    index = 0
    for letter in letters.upper():
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def _inline_string(cell: ET.Element) -> str:
    return "".join(
        node.text or ""
        for node in cell.iter()
        if node.tag == f"{{{_MAIN_NS}}}t"
    )


def _cell_value(
    cell: ET.Element,
    shared_strings: Sequence[str],
) -> Any:
    cell_type = cell.get("t")
    value_node = cell.find(f"{{{_MAIN_NS}}}v")
    if cell_type == "inlineStr":
        return _inline_string(cell)
    if value_node is None:
        return None
    value = value_node.text or ""
    if cell_type == "s":
        return shared_strings[int(value)]
    if cell_type == "b":
        return value == "1"
    if cell_type == "str":
        return value
    try:
        return float(value) if "." in value or "E" in value.upper() else int(value)
    except ValueError:
        return value


def _read_xlsx_rows(path: Path) -> list[dict[str, Any]]:
    try:
        with zipfile.ZipFile(path) as workbook:
            shared_strings: list[str] = []
            try:
                shared_root = ET.fromstring(
                    workbook.read("xl/sharedStrings.xml")
                )
                for item in shared_root.findall(
                    f"{{{_MAIN_NS}}}si"
                ):
                    shared_strings.append(
                        "".join(
                            node.text or ""
                            for node in item.iter()
                            if node.tag == f"{{{_MAIN_NS}}}t"
                        )
                    )
            except KeyError:
                pass

            workbook_root = ET.fromstring(workbook.read("xl/workbook.xml"))
            relationships = ET.fromstring(
                workbook.read("xl/_rels/workbook.xml.rels")
            )
            relationship_targets = {
                node.get("Id"): node.get("Target")
                for node in relationships.findall(
                    f"{{{_PACKAGE_REL_NS}}}Relationship"
                )
            }

            sheet_id = None
            for sheet in workbook_root.findall(
                f".//{{{_MAIN_NS}}}sheet"
            ):
                if sheet.get("name") == "places_clean":
                    sheet_id = sheet.get(f"{{{_REL_NS}}}id")
                    break
            if sheet_id is None:
                raise EnrichmentDataError(
                    "restaurant metadata must contain a places_clean sheet"
                )

            target = relationship_targets.get(sheet_id)
            if target is None:
                raise EnrichmentDataError(
                    "places_clean sheet relationship is missing"
                )
            sheet_path = target.lstrip("/")
            if not sheet_path.startswith("xl/"):
                sheet_path = f"xl/{sheet_path}"

            sheet_root = ET.fromstring(workbook.read(sheet_path))
            rows: list[dict[int, Any]] = []
            for row in sheet_root.findall(
                f".//{{{_MAIN_NS}}}sheetData/{{{_MAIN_NS}}}row"
            ):
                values: dict[int, Any] = {}
                for cell in row.findall(f"{{{_MAIN_NS}}}c"):
                    reference = cell.get("r")
                    if reference is None:
                        continue
                    values[_column_index(reference)] = _cell_value(
                        cell, shared_strings
                    )
                rows.append(values)
    except (OSError, KeyError, ET.ParseError, zipfile.BadZipFile) as error:
        raise EnrichmentDataError(
            f"could not read restaurant metadata XLSX: {path}"
        ) from error

    if not rows:
        return []
    headers = {
        index: value
        for index, value in rows[0].items()
        if isinstance(value, str)
    }
    return [
        {
            headers[index]: row[index]
            for index in headers
            if index in row
        }
        for row in rows[1:]
    ]


def _load_place_area_map(metadata_path: os.PathLike[str] | str) -> dict[str, str]:
    path = _path(metadata_path)
    place_areas: dict[str, str] = {}
    for row in _read_xlsx_rows(path):
        place_id = row.get("placeId")
        area = row.get("area")
        if not isinstance(place_id, str) or not place_id:
            continue
        if not isinstance(area, str) or not area:
            raise EnrichmentDataError(
                f"metadata row for {place_id} has no source area"
            )
        if place_id in place_areas:
            raise EnrichmentDataError(
                f"duplicate placeId in restaurant metadata: {place_id}"
            )
        place_areas[place_id] = area
    if not place_areas:
        raise EnrichmentDataError(
            "restaurant metadata contains no placeId/area rows"
        )
    return place_areas


def _read_csv(path: Path, required_fields: Sequence[str]) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or ())
            missing = [
                field for field in required_fields if field not in fieldnames
            ]
            if missing:
                raise EnrichmentDataError(
                    f"{path.name} missing required columns: {', '.join(missing)}"
                )
            return list(reader)
    except OSError as error:
        raise EnrichmentDataError(f"could not read CSV: {path}") from error


def _load_original_dataset_state(
    path: os.PathLike[str] | str,
) -> tuple[set[str], set[str]]:
    rows = _read_csv(
        _path(path),
        ("reviewId", "placeId", "split"),
    )
    review_ids = {
        row["reviewId"]
        for row in rows
        if isinstance(row.get("reviewId"), str)
        and row["reviewId"]
    }
    test_place_ids = {
        row["placeId"]
        for row in rows
        if row.get("split") == "test"
        and isinstance(row.get("placeId"), str)
        and row["placeId"]
    }
    return review_ids, test_place_ids


def _load_original_raw_ids(
    paths: Sequence[os.PathLike[str] | str],
) -> set[str]:
    review_ids: set[str] = set()
    for path in tuple(_path(value) for value in paths):
        for row in _load_raw_json(path):
            if not isinstance(row, dict):
                raise EnrichmentDataError(
                    f"original raw JSON row is not an object: {path}"
                )
            review_id = row.get("reviewId")
            if not isinstance(review_id, str) or not review_id:
                raise EnrichmentDataError(
                    f"original raw JSON row has invalid reviewId: {path}"
                )
            review_ids.add(review_id)
    return review_ids


def _load_original_dataset_review_data(
    path: os.PathLike[str] | str,
) -> list[dict[str, str]]:
    return _read_csv(
        _path(path),
        ("reviewId", "placeId", "split", "text_clean", "text_model"),
    )


def _load_candidate_ids(
    path: os.PathLike[str] | str,
) -> set[str]:
    rows = _read_csv(_path(path), ("reviewId",))
    return {
        row["reviewId"]
        for row in rows
        if isinstance(row.get("reviewId"), str)
        and row["reviewId"]
    }


def _validate_raw_row(
    row: Any,
    source_path: Path,
    source_index: int,
) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise EnrichmentDataError(
            f"{source_path.name} row {source_index} is not an object"
        )
    missing = [
        field for field in REQUIRED_RAW_FIELDS if field not in row
    ]
    if missing:
        raise EnrichmentDataError(
            f"{source_path.name} row {source_index} missing required fields: "
            f"{', '.join(missing)}"
        )
    review_id = row["reviewId"]
    place_id = row["placeId"]
    if not isinstance(review_id, str) or not review_id:
        raise EnrichmentDataError(
            f"{source_path.name} row {source_index} has invalid reviewId"
        )
    if not isinstance(place_id, str) or not place_id:
        raise EnrichmentDataError(
            f"{source_path.name} row {source_index} has invalid placeId"
        )
    text = row["text"]
    if text is not None and not isinstance(text, str):
        raise EnrichmentDataError(
            f"{source_path.name} row {source_index} has invalid text"
        )
    optional_text_fields = (
        "title",
        "publishedAtDate",
        "originalLanguage",
        "responseFromOwnerText",
        "textTranslated",
        "language",
    )
    for field in optional_text_fields:
        value = row[field]
        if value is not None and not isinstance(value, str):
            raise EnrichmentDataError(
                f"{source_path.name} row {source_index} has invalid "
                f"{field}"
            )
    stars = row["stars"]
    if (
        isinstance(stars, bool)
        or not isinstance(stars, (int, float))
        or not 1 <= stars <= 5
    ):
        raise EnrichmentDataError(
            f"{source_path.name} row {source_index} has invalid stars"
        )
    return row


def _weak_label(stars: int | float) -> SentimentLabel:
    if stars <= 2:
        return SentimentLabel.NEGATIVE
    if stars == 3:
        return SentimentLabel.NEUTRAL
    return SentimentLabel.POSITIVE


def _load_raw_json(path: Path) -> list[Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise EnrichmentDataError(
            f"could not read enrichment JSON: {path}"
        ) from error
    if not isinstance(data, list):
        raise EnrichmentDataError(
            f"enrichment JSON must contain a list: {path}"
        )
    return data


def load_enrichment_data(
    raw_paths: Sequence[os.PathLike[str] | str] | None = None,
    metadata_path: os.PathLike[str] | str | None = None,
    original_dataset_path: os.PathLike[str] | str | None = None,
    original_raw_paths: Sequence[os.PathLike[str] | str] | None = None,
    candidate_path: os.PathLike[str] | str | None = None,
    place_area_map: Mapping[str, str] | None = None,
) -> EnrichmentLoadResult:
    """Load and safely adapt raw enrichment records without changing splits."""
    if raw_paths is None:
        paths = DEFAULT_RAW_PATHS
    elif isinstance(raw_paths, (str, os.PathLike)):
        paths = (_path(raw_paths),)
    else:
        paths = tuple(_path(path) for path in raw_paths)
    if not paths:
        raise EnrichmentDataError("at least one enrichment JSON path is required")

    if place_area_map is None:
        areas = _load_place_area_map(
            metadata_path or DEFAULT_METADATA_PATH
        )
    else:
        areas = dict(place_area_map)

    original_review_ids, test_place_ids = _load_original_dataset_state(
        original_dataset_path or DEFAULT_ORIGINAL_DATASET_PATH
    )
    if original_raw_paths is None:
        raw_original_paths = DEFAULT_ORIGINAL_RAW_PATHS
    elif isinstance(original_raw_paths, (str, os.PathLike)):
        raw_original_paths = (_path(original_raw_paths),)
    else:
        raw_original_paths = tuple(
            _path(path) for path in original_raw_paths
        )
    original_raw_review_ids = _load_original_raw_ids(
        raw_original_paths
    )
    original_dataset_review_ids = original_review_ids | original_raw_review_ids
    candidate_ids = _load_candidate_ids(
        candidate_path or DEFAULT_CANDIDATE_PATH
    )

    reviews: list[EnrichmentReview] = []
    source_row_counts: list[tuple[str, int]] = []
    empty_text_review_ids: list[str] = []
    duplicate_review_ids: list[str] = []
    original_overlap_review_ids: list[str] = []
    original_raw_overlap_review_ids: list[str] = []
    original_clean_overlap_review_ids: list[str] = []
    candidate_overlap_review_ids: list[str] = []
    kept_review_ids: list[str] = []
    excluded_test_place_ids: list[str] = []
    test_restaurant_row_count = 0
    seen_review_ids: set[str] = set()
    input_rows = 0

    for path in paths:
        raw_rows = _load_raw_json(path)
        source_row_counts.append((path.name, len(raw_rows)))
        input_rows += len(raw_rows)
        for source_index, raw_row in enumerate(raw_rows):
            row = _validate_raw_row(raw_row, path, source_index)
            review_id = row["reviewId"]
            place_id = row["placeId"]

            if review_id in original_dataset_review_ids:
                original_overlap_review_ids.append(review_id)
                if review_id in original_raw_review_ids:
                    original_raw_overlap_review_ids.append(review_id)
                if review_id in original_review_ids:
                    original_clean_overlap_review_ids.append(review_id)
                continue
            if review_id in seen_review_ids:
                duplicate_review_ids.append(review_id)
                continue
            seen_review_ids.add(review_id)

            if place_id not in areas:
                raise EnrichmentDataError(
                    f"placeId {place_id} is absent from restaurant metadata"
                )
            if place_id in test_place_ids:
                test_restaurant_row_count += 1
                if place_id not in excluded_test_place_ids:
                    excluded_test_place_ids.append(place_id)
                continue

            text = row["text"]
            if text is None or not text.strip():
                empty_text_review_ids.append(review_id)
                continue

            processed = preprocess_review(
                text,
                text_translated=row["textTranslated"],
                response_from_owner_text=row["responseFromOwnerText"],
            )
            candidate_overlap = review_id in candidate_ids
            if candidate_overlap:
                candidate_overlap_review_ids.append(review_id)

            provenance = SourceProvenance(
                source_file=path.name,
                source_path=str(path.resolve()),
                source_index=source_index,
            )
            reviews.append(
                EnrichmentReview(
                    review_id=review_id,
                    place_id=place_id,
                    title=row["title"],
                    text_raw=text,
                    stars=row["stars"],
                    published_at=row["publishedAtDate"],
                    original_language=row["originalLanguage"],
                    source_language=row["language"],
                    response_from_owner_text=row[
                        "responseFromOwnerText"
                    ],
                    text_translated=row["textTranslated"],
                    source_area=areas[place_id],
                    weak_label=_weak_label(row["stars"]),
                    human_label=None,
                    candidate_overlap=candidate_overlap,
                    source_provenance=provenance,
                    preprocessed=processed,
                )
            )
            kept_review_ids.append(review_id)

    stats = EnrichmentLoadStats(
        input_rows=input_rows,
        kept_rows=len(reviews),
        empty_text_rows=len(empty_text_review_ids),
        test_restaurant_rows=test_restaurant_row_count,
        duplicate_review_rows=len(duplicate_review_ids),
        original_dataset_overlap_rows=len(original_overlap_review_ids),
        original_raw_overlap_rows=len(original_raw_overlap_review_ids),
        original_clean_overlap_rows=len(
            original_clean_overlap_review_ids
        ),
        candidate_overlap_rows=len(candidate_overlap_review_ids),
        source_row_counts=tuple(source_row_counts),
        kept_review_ids=tuple(kept_review_ids),
        empty_text_review_ids=tuple(empty_text_review_ids),
        duplicate_review_ids=tuple(duplicate_review_ids),
        original_dataset_overlap_review_ids=tuple(
            original_overlap_review_ids
        ),
        original_raw_overlap_review_ids=tuple(
            original_raw_overlap_review_ids
        ),
        original_clean_overlap_review_ids=tuple(
            original_clean_overlap_review_ids
        ),
        candidate_overlap_review_ids=tuple(
            candidate_overlap_review_ids
        ),
        excluded_test_place_ids=tuple(excluded_test_place_ids),
    )
    return EnrichmentLoadResult(reviews=tuple(reviews), stats=stats)


def process_enrichment_data(
    load_result: EnrichmentLoadResult,
    original_dataset_path: os.PathLike[str] | str | None = None,
) -> EnrichmentProcessResult:
    """Apply exact, near, and usability filters to adapted reviews."""
    original_rows = _load_original_dataset_review_data(
        original_dataset_path or DEFAULT_ORIGINAL_DATASET_PATH
    )
    original_clean_texts = {
        row["text_clean"] for row in original_rows
    }
    original_text_models = [
        row["text_model"] for row in original_rows
    ]

    reviews = list(load_result.reviews)
    stage_counts: list[tuple[str, int]] = [
        ("input_raw_rows", load_result.stats.input_rows),
        (
            "after_original_review_id_overlap",
            load_result.stats.input_rows
            - load_result.stats.original_dataset_overlap_rows,
        ),
        (
            "after_enrichment_review_id_duplicates",
            load_result.stats.input_rows
            - load_result.stats.original_dataset_overlap_rows
            - load_result.stats.duplicate_review_rows,
        ),
        (
            "after_test_restaurant_exclusion",
            load_result.stats.input_rows
            - load_result.stats.original_dataset_overlap_rows
            - load_result.stats.duplicate_review_rows
            - load_result.stats.test_restaurant_rows,
        ),
        (
            "after_empty_text",
            load_result.stats.input_rows
            - load_result.stats.original_dataset_overlap_rows
            - load_result.stats.duplicate_review_rows
            - load_result.stats.test_restaurant_rows
            - load_result.stats.empty_text_rows,
        ),
    ]

    exact_within_flags = flag_exact_duplicates(
        [review.text_clean or "" for review in reviews]
    )
    exact_within_ids = tuple(
        review.review_id
        for review, duplicate in zip(reviews, exact_within_flags)
        if duplicate
    )
    reviews = [
        review
        for review, duplicate in zip(reviews, exact_within_flags)
        if not duplicate
    ]
    stage_counts.append(("after_exact_text_within_enrichment", len(reviews)))

    exact_original_flags = [
        (review.text_clean or "") in original_clean_texts
        for review in reviews
    ]
    exact_original_ids = tuple(
        review.review_id
        for review, duplicate in zip(reviews, exact_original_flags)
        if duplicate
    )
    reviews = [
        review
        for review, duplicate in zip(reviews, exact_original_flags)
        if not duplicate
    ]
    stage_counts.append(("after_exact_text_original_dataset", len(reviews)))

    near_original_flags = near_duplicate_matches(
        [review.preprocessed.text_model for review in reviews],
        original_text_models,
    )
    near_original_ids = tuple(
        review.review_id
        for review, duplicate in zip(reviews, near_original_flags)
        if duplicate
    )
    reviews = [
        review
        for review, duplicate in zip(reviews, near_original_flags)
        if not duplicate
    ]
    stage_counts.append(("after_near_duplicate_original", len(reviews)))

    near_enrichment_flags = flag_near_duplicates(
        [review.preprocessed.text_model for review in reviews]
    )
    near_enrichment_ids = tuple(
        review.review_id
        for review, duplicate in zip(reviews, near_enrichment_flags)
        if duplicate
    )
    reviews = [
        review
        for review, duplicate in zip(reviews, near_enrichment_flags)
        if not duplicate
    ]
    stage_counts.append(("after_near_duplicate_enrichment", len(reviews)))

    unusable_ids: list[str] = []
    usable_reviews: list[EnrichmentReview] = []
    for review in reviews:
        processed = review.preprocessed
        if processed is None:
            unusable_ids.append(review.review_id)
            continue
        usable = (
            processed.n_words >= 3
            and processed.language not in {"none", "other"}
            and not processed.owner_reply_copy
        )
        if usable:
            usable_reviews.append(review)
        else:
            unusable_ids.append(review.review_id)
    stage_counts.append(
        ("after_original_usability_filter", len(usable_reviews))
    )

    final_reviews = tuple(usable_reviews)
    sentiment_counts = Counter(
        review.weak_label.value for review in final_reviews
    )
    language_counts = Counter(
        review.detected_language or "none"
        for review in final_reviews
    )
    three_star_by_language: dict[str, list[str]] = {}
    for review in final_reviews:
        if review.stars == 3:
            language = review.detected_language or "none"
            three_star_by_language.setdefault(language, []).append(
                review.review_id
            )

    filter_stats = EnrichmentFilterStats(
        stage_counts=tuple(stage_counts),
        exact_within_review_ids=exact_within_ids,
        exact_original_review_ids=exact_original_ids,
        near_original_review_ids=near_original_ids,
        near_enrichment_review_ids=near_enrichment_ids,
        unusable_review_ids=tuple(unusable_ids),
        final_review_ids=tuple(
            review.review_id for review in final_reviews
        ),
    )
    return EnrichmentProcessResult(
        reviews=final_reviews,
        load_stats=load_result.stats,
        filter_stats=filter_stats,
        sentiment_distribution=tuple(
            sorted(sentiment_counts.items())
        ),
        language_distribution=tuple(
            sorted(language_counts.items())
        ),
        three_star_candidates_by_language=tuple(
            (language, tuple(ids))
            for language, ids in sorted(
                three_star_by_language.items()
            )
        ),
    )


def _audit_stats_dict(stats: EnrichmentLoadStats) -> dict[str, Any]:
    return {
        "input_rows": stats.input_rows,
        "kept_rows": stats.kept_rows,
        "empty_text_rows": stats.empty_text_rows,
        "test_restaurant_rows": stats.test_restaurant_rows,
        "duplicate_review_rows": stats.duplicate_review_rows,
        "original_dataset_overlap_rows": (
            stats.original_dataset_overlap_rows
        ),
        "original_raw_overlap_rows": stats.original_raw_overlap_rows,
        "original_clean_overlap_rows": (
            stats.original_clean_overlap_rows
        ),
        "candidate_overlap_rows": stats.candidate_overlap_rows,
        "source_row_counts": {
            source: count
            for source, count in stats.source_row_counts
        },
        "kept_review_ids": list(stats.kept_review_ids),
        "empty_text_review_ids": list(stats.empty_text_review_ids),
        "duplicate_review_ids": list(stats.duplicate_review_ids),
        "original_dataset_overlap_review_ids": list(
            stats.original_dataset_overlap_review_ids
        ),
        "original_raw_overlap_review_ids": list(
            stats.original_raw_overlap_review_ids
        ),
        "original_clean_overlap_review_ids": list(
            stats.original_clean_overlap_review_ids
        ),
        "candidate_overlap_review_ids": list(
            stats.candidate_overlap_review_ids
        ),
        "excluded_test_place_ids": list(
            stats.excluded_test_place_ids
        ),
    }


def export_enrichment_outputs(
    result: EnrichmentProcessResult,
    cleaned_csv_path: os.PathLike[str] | str | None = None,
    audit_json_path: os.PathLike[str] | str | None = None,
) -> tuple[Path, Path]:
    """Export the cleaned enrichment CSV and audit JSON."""
    csv_path = _path(cleaned_csv_path or DEFAULT_CLEANED_OUTPUT_PATH)
    json_path = _path(audit_json_path or DEFAULT_AUDIT_OUTPUT_PATH)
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
        "original_language",
        "source_language",
        "detected_language",
        "stars",
        "weak_label",
        "human_label",
        "source_file",
        "source_path",
        "source_index",
        "candidate_overlap",
        "response_from_owner_text",
        "text_translated",
        "owner_reply_copy",
        "has_elongation",
        "n_words",
        "n_tokens",
        "is_exact_duplicate",
        "is_near_duplicate",
        "usable",
        "quarantine_reason",
    )
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for review in result.reviews:
            processed = review.preprocessed
            if processed is None:
                continue
            writer.writerow(
                {
                    "review_id": review.review_id,
                    "place_id": review.place_id,
                    "title": review.title,
                    "source_area": review.source_area,
                    "text_raw": review.text_raw,
                    "text_clean": processed.text_clean,
                    "text_emoji_text": processed.text_emoji_text,
                    "text_model": processed.text_model,
                    "text_final": processed.text_final,
                    "text_tfidf": processed.text_tfidf,
                    "published_at": review.published_at,
                    "original_language": review.original_language,
                    "source_language": review.source_language,
                    "detected_language": processed.language,
                    "stars": review.stars,
                    "weak_label": review.weak_label.value,
                    "human_label": "",
                    "source_file": review.source_file,
                    "source_path": review.source_path,
                    "source_index": review.source_index,
                    "candidate_overlap": review.candidate_overlap,
                    "response_from_owner_text": (
                        review.response_from_owner_text
                    ),
                    "text_translated": review.text_translated,
                    "owner_reply_copy": processed.owner_reply_copy,
                    "has_elongation": processed.has_elongation,
                    "n_words": processed.n_words,
                    "n_tokens": processed.n_tokens,
                    "is_exact_duplicate": False,
                    "is_near_duplicate": False,
                    "usable": True,
                    "quarantine_reason": "",
                }
            )

    final_place_ids = tuple(
        sorted({review.place_id for review in result.reviews})
    )
    final_candidate_ids = tuple(
        review.review_id
        for review in result.reviews
        if review.candidate_overlap
    )
    candidate_overlap_ids = set(
        result.load_stats.candidate_overlap_review_ids
    )
    removed_candidate_ids = tuple(
        sorted(candidate_overlap_ids - set(final_candidate_ids))
    )
    held_out_remaining = tuple(
        sorted(
            place_id
            for place_id in final_place_ids
            if place_id
            in set(result.load_stats.excluded_test_place_ids)
        )
    )
    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "load_stats": _audit_stats_dict(result.load_stats),
        "filter_stats": {
            "stage_counts": {
                stage: count
                for stage, count in result.filter_stats.stage_counts
            },
            "exact_within_review_ids": list(
                result.filter_stats.exact_within_review_ids
            ),
            "exact_original_review_ids": list(
                result.filter_stats.exact_original_review_ids
            ),
            "near_original_review_ids": list(
                result.filter_stats.near_original_review_ids
            ),
            "near_enrichment_review_ids": list(
                result.filter_stats.near_enrichment_review_ids
            ),
            "unusable_review_ids": list(
                result.filter_stats.unusable_review_ids
            ),
            "final_review_ids": list(
                result.filter_stats.final_review_ids
            ),
        },
        "sentiment_distribution": {
            label: count
            for label, count in result.sentiment_distribution
        },
        "language_distribution": {
            language: count
            for language, count in result.language_distribution
        },
        "three_star_candidates_by_language": {
            language: {
                "count": len(ids),
                "review_ids": list(ids),
            }
            for language, ids in (
                result.three_star_candidates_by_language
            )
        },
        "candidate_overlap": {
            "count": result.load_stats.candidate_overlap_rows,
            "unique_review_ids": len(
                set(result.load_stats.candidate_overlap_review_ids)
            ),
            "review_ids": list(
                result.load_stats.candidate_overlap_review_ids
            ),
            "final_count": len(final_candidate_ids),
            "removed_count": len(removed_candidate_ids),
            "final_review_ids": list(final_candidate_ids),
            "removed_review_ids": list(removed_candidate_ids),
        },
        "held_out_test_restaurants": {
            "excluded_place_ids": list(
                result.load_stats.excluded_test_place_ids
            ),
            "remaining_place_ids": list(held_out_remaining),
        },
        "final_place_ids": list(final_place_ids),
        "final_row_count": len(result.reviews),
    }
    json_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return csv_path, json_path


def run_enrichment_pipeline(
    raw_paths: Sequence[os.PathLike[str] | str] | None = None,
    metadata_path: os.PathLike[str] | str | None = None,
    original_dataset_path: os.PathLike[str] | str | None = None,
    original_raw_paths: Sequence[os.PathLike[str] | str] | None = None,
    candidate_path: os.PathLike[str] | str | None = None,
    cleaned_csv_path: os.PathLike[str] | str | None = None,
    audit_json_path: os.PathLike[str] | str | None = None,
) -> tuple[EnrichmentProcessResult, Path, Path]:
    """Load, filter, and export all configured enrichment inputs."""
    loaded = load_enrichment_data(
        raw_paths=raw_paths,
        metadata_path=metadata_path,
        original_dataset_path=original_dataset_path,
        original_raw_paths=original_raw_paths,
        candidate_path=candidate_path,
    )
    processed = process_enrichment_data(
        loaded,
        original_dataset_path=original_dataset_path,
    )
    csv_path, json_path = export_enrichment_outputs(
        processed,
        cleaned_csv_path=cleaned_csv_path,
        audit_json_path=audit_json_path,
    )
    return processed, csv_path, json_path


__all__ = [
    "DEFAULT_CANDIDATE_PATH",
    "DEFAULT_CLEANED_OUTPUT_PATH",
    "DEFAULT_AUDIT_OUTPUT_PATH",
    "DEFAULT_METADATA_PATH",
    "DEFAULT_ORIGINAL_DATASET_PATH",
    "DEFAULT_ORIGINAL_RAW_PATHS",
    "DEFAULT_RAW_PATHS",
    "EnrichmentDataError",
    "EnrichmentLoadResult",
    "EnrichmentLoadStats",
    "EnrichmentFilterStats",
    "EnrichmentProcessResult",
    "EnrichmentReview",
    "SourceProvenance",
    "export_enrichment_outputs",
    "load_enrichment_data",
    "process_enrichment_data",
    "run_enrichment_pipeline",
]
