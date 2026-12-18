"""Build the REVI_FOOD recommendation database from the source files.

Run from the repository root:

    python -m Milestone3.recommendation.database.build_database

The database is rebuilt from scratch on every run, so it can always be
reproduced from the sources. Source files are only read, never modified.

Merge rules
-----------
* Restaurants come from the two Google Maps discovery files. ``place_id`` is
  the exact source ``placeId``; a place seen twice is kept once.
* Reviews come from the two original raw review files (all 6,120 reviews,
  with or without text) and from the enrichment collection
  (``enrichment_cleaned.csv``). ``review_id`` is the exact source
  ``reviewId``. A review id that is already stored is never overwritten:
  the first source in ``REVIEW_SOURCES`` wins and later duplicates are
  counted as skipped.
* Processed text (``text_clean`` ... ``split``) is attached from the
  Milestone 1 cleaned file and from the enrichment file.
* ``weak_label`` is derived from the star rating for every review with the
  same rule everywhere: 1-2 negative, 3 neutral, 4-5 positive.
* Labels that do not come from stars go to ``review_labels`` with their type
  (``human`` or ``ai_assisted``) and source, so none of them can pass for
  another kind of label.
* Reviewer identities (name, id, profile and photo links) are not stored.

Cleaning rules (team decision)
------------------------------
* Places whose Google category is not a restaurant (gas station, shops,
  market, mall, roasteries, caterer) are left out, with their reviews.
* Food courts, closed places, and places with no Google rating or fewer than
  ``MIN_GOOGLE_RATINGS`` ratings stay in the database with their reviews but
  get ``is_recommendable = 0`` and an ``exclusion_reason``.
* Raw values are never changed; a hand-corrected city goes to ``city_clean``.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

try:  # works both as part of the package and when run directly
    from . import cuisines, locations
except ImportError:  # pragma: no cover
    import cuisines, locations  # type: ignore

csv.field_size_limit(sys.maxsize if sys.maxsize < 2**31 else 2**31 - 1)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = REPO_ROOT / "Milestone3" / "recommendation" / "data" / "revifood.db"
SCHEMA_PATH = Path(__file__).with_name("schema.sql")


# --------------------------------------------------------------------------
# Source registry: every file the build reads, relative to the repository root
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Source:
    key: str
    path: str
    required: bool
    notes: str = ""


RESTAURANT_SOURCES = (
    Source("discovery_fifth_settlement", "fifth-settlement-discovery.json", True,
           "Google Maps places, source_area = Fifth Settlement"),
    Source("discovery_rehab_first_settlement", "Rehab-discovery.json", True,
           "Google Maps places, source_area = Rehab/First Settlement"),
)
AREA_BY_SOURCE = {
    "discovery_fifth_settlement": "Fifth Settlement",
    "discovery_rehab_first_settlement": "Rehab/First Settlement",
}

# --------------------------------------------------------------------------
# Cleaning rules (team decision, 2026-12-15)
# --------------------------------------------------------------------------

# Places that are not restaurants are left out of the database entirely,
# together with their reviews. Matched on the exact raw Google category.
NOT_A_RESTAURANT_CATEGORIES = frozenset({
    "Gas station", "Convenience store", "Grocery store", "Shopping mall",
    "Market", "Nut store", "Fish store", "Coffee roastery", "Coffee store",
    "Caterer",
})

# Restaurants that stay in the database (with their reviews) but are never
# recommended. is_recommendable = 0 and exclusion_reason says why.
NOT_RECOMMENDABLE_CATEGORIES = {"Food court": "food_court"}
NOT_RECOMMENDABLE_PLACE_IDS = {
    "ChIJcWmRXZEiWBQRiOretmZJNrU": "not_a_restaurant",  # River Walk Wadi Degla MALL
    "ChIJs62o5cc8WBQRPjA_XvOcSxk": "not_a_restaurant",  # Dahab New Mall
    "ChIJ_zW7cUMZWBQR-FGYNcUee1o": "not_a_restaurant",  # طيور شريف وحمادة (poultry shop)
    "ChIJDaGEkJI9WBQRLiS40tP-tks": "food_court",        # Ola gas station food court
    "ChIJY8R_LMwZWBQRfNEjMhigD2k": "duplicate",         # Pizza Hut - Rehab City (dup of Pizza Hut | Rehab City)
}
# Zero-rating, zero-review duplicate stubs left out of the database entirely.
EXCLUDED_DUPLICATE_STUB_IDS = frozenset({
    "ChIJlTR3YAA9WBQRZIKmceYo_CY",  # بيتزا وفطائر الامير (0-rating dup stub)
    "ChIJUS0SPQA9WBQR4mYKVN52QNE",  # بيتزا وفطائر الامير (0-rating dup stub)
    "ChIJ71nWHQA9WBQRLB3WE83BvEk",  # أسماك الأندلس (0-rating dup stub)
})
MIN_GOOGLE_RATINGS = 5   # fewer Google ratings than this -> too_few_ratings

# Manual location decisions, filled by hand (optional). They win over the
# automatic rule in locations.py and are marked location_evidence = 'manual'.
LOCATION_MANUAL = Source(
    "location_manual", "Milestone3/recommendation/data/location_manual.csv", False,
    "Manual location decisions (location_evidence = manual)")

# Manual cuisine decisions, filled by hand (optional). They win over the
# taxonomy rules in cuisines.py and are marked cuisine_evidence = 'manual'.
CUISINE_MANUAL = Source(
    "cuisine_manual", "Milestone3/recommendation/data/cuisine_manual.csv", False,
    "Manual cuisine decisions (cuisine_evidence = manual)")

# Manual city corrections, filled by hand (optional).
CITY_CORRECTIONS = Source(
    "city_corrections", "Milestone3/recommendation/data/city_corrections.csv", False,
    "Manual city corrections (city_clean)")

# Order matters: the first source that stores a review_id wins.
REVIEW_SOURCES = (
    Source("reviews_raw_fifth_settlement", "Reviews fifth settlment.json", True,
           "Original Milestone 1 review collection (raw, with and without text)"),
    Source("reviews_raw_rehab_first_settlement", "Rehab_first settlment review.json", True,
           "Original Milestone 1 review collection (raw, with and without text)"),
    Source("reviews_enrichment_cleaned", "enrichment_cleaned.csv", False,
           "Milestone 3 enrichment collection after cleaning (written reviews only)"),
)

PROCESSED_TEXT_SOURCES = (
    Source("milestone1_reviews_clean", "Milestone1/reviews_clean Yas.csv", True,
           "Milestone 1 preprocessing output for the written original reviews"),
)

LABEL_SOURCES = (
    Source("labels_text_relabel", "Milestone3/data/reviews_clean_relabeled.csv", False,
           "Human text relabeling of 173 reviews (label_text)"),
    Source("labels_final_development", "final_development.csv", False,
           "AI-assisted annotations (rows with annotation_provenance = ai_assisted)"),
    Source("labels_neutral_candidates", "Milestone2/neutral_train_only_candidates.csv", False,
           "AI-assisted suggested sentiment for 83 extra 3-star reviews"),
)


# Sentiment predictions from the sentiment module (Yassin). One file per model
# version; rows are joined to reviews by review_id AND place_id. Only
# predictions with a valid label are stored; weak labels and stars are never
# touched. Which predictions count for ranking is decided in ranking.py.
PREDICTION_SOURCES = (
    Source("sentiment_predictions_v1", "Milestone3/sentiment/sentiment_predictions.csv", False,
           "Sentiment module predictions (MARBERT / XLM-R with TF-IDF check, E9d gate)"),
)
PREDICTION_LABELS = frozenset({"negative", "neutral", "positive"})


# --------------------------------------------------------------------------
# Value helpers
# --------------------------------------------------------------------------

# Exact markers the sources use for a missing value. Case matters: the
# pipeline language tag "none" (no language, e.g. emoji only) is a real value.
_NONE_STRINGS = {"", "None", "NaN", "nan", "null", "NULL"}


_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_BROKEN_HOTLINE_RE = re.compile(r"^\+20\s*(?:02|20|2)\s*(1[5679]\d{3})$")


def strip_invisible(value: Any) -> Any:
    """Remove invisible bidi/zero-width marks and normalize NBSP in text fields."""
    value = clean_value(value)
    if not isinstance(value, str):
        return value
    cleaned = _INVISIBLE_RE.sub("", value).replace("\u00a0", " ")
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned or None


def normalize_phone(value: Any) -> Any:
    """Repair 5-digit Egyptian hotlines mangled by Google (e.g. +20 0219066 -> 19066)."""
    value = clean_value(value)
    if not isinstance(value, str):
        return value
    m = _BROKEN_HOTLINE_RE.match(value.strip())
    return m.group(1) if m else value


def clean_value(value: Any) -> Any:
    """Turn the empty markers used in the sources ('None', '', 'nan') into None."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip() in _NONE_STRINGS:
        return None
    return value


def to_int(value: Any) -> Optional[int]:
    value = clean_value(value)
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def to_float(value: Any) -> Optional[float]:
    value = clean_value(value)
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def to_bool_int(value: Any) -> Optional[int]:
    """Booleans are stored as 0/1; anything unrecognised becomes NULL."""
    value = clean_value(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return 1
    if text in {"false", "0", "no"}:
        return 0
    return None


def parse_structure(value: Any) -> Any:
    """Parse a dict/list that may arrive as JSON or as a Python repr string."""
    value = clean_value(value)
    if value is None or isinstance(value, (dict, list)):
        return value
    text = str(value)
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (ValueError, SyntaxError, TypeError):
            continue
    return None


def to_json(value: Any) -> Optional[str]:
    value = parse_structure(value)
    if value in (None, {}, []):
        return None
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def weak_label_from_stars(stars: Optional[int]) -> Optional[str]:
    if stars is None:
        return None
    if stars <= 2:
        return "negative"
    if stars == 3:
        return "neutral"
    return "positive"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_date(path: Path) -> str:
    from datetime import datetime, timezone
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json_list(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


# --------------------------------------------------------------------------
# Row mappers: source record -> database row
# --------------------------------------------------------------------------

def restaurant_row(place: dict[str, Any], source_key: str) -> dict[str, Any]:
    location = parse_structure(place.get("location")) or {}
    distribution = parse_structure(place.get("reviewsDistribution")) or {}
    histogram = parse_structure(place.get("popularTimesHistogram")) or {}
    popular = {
        day: [{"hour": e.get("hour"), "occupancy_percent": e.get("occupancyPercent")}
              for e in entries or []]
        for day, entries in histogram.items()
    } if isinstance(histogram, dict) else {}
    return {
        "place_id": place["placeId"],
        "title": clean_value(place.get("title")),
        "category_name": clean_value(place.get("categoryName")),
        "categories_json": to_json(place.get("categories")),
        "address": strip_invisible(place.get("address")),
        "street": strip_invisible(place.get("street")),
        "neighborhood": clean_value(place.get("neighborhood")),
        "city": clean_value(place.get("city")),
        "postal_code": clean_value(place.get("postalCode")),
        "plus_code": clean_value(place.get("plusCode")),
        "located_in": clean_value(place.get("locatedIn")),
        "latitude": to_float(location.get("lat")) if isinstance(location, dict) else None,
        "longitude": to_float(location.get("lng")) if isinstance(location, dict) else None,
        "total_score": to_float(place.get("totalScore")),
        "reviews_count": to_int(place.get("reviewsCount")),
        "one_star": to_int(distribution.get("oneStar")) if distribution else None,
        "two_star": to_int(distribution.get("twoStar")) if distribution else None,
        "three_star": to_int(distribution.get("threeStar")) if distribution else None,
        "four_star": to_int(distribution.get("fourStar")) if distribution else None,
        "five_star": to_int(distribution.get("fiveStar")) if distribution else None,
        "price": clean_value(place.get("price")),
        "phone": normalize_phone(place.get("phone")),
        "website": clean_value(place.get("website")),
        "url": clean_value(place.get("url")),
        "menu": clean_value(place.get("menu")),
        "description": clean_value(place.get("description")),
        "permanently_closed": to_bool_int(place.get("permanentlyClosed")),
        "temporarily_closed": to_bool_int(place.get("temporarilyClosed")),
        "opening_hours_json": to_json(place.get("openingHours")),
        "popular_times_json": json.dumps(popular, ensure_ascii=False, sort_keys=True) if popular else None,
        "reviews_tags_json": to_json(place.get("reviewsTags")),
        "additional_info_json": to_json(place.get("additionalInfo")),
        "scraped_at": clean_value(place.get("scrapedAt")),
        "source_area": AREA_BY_SOURCE[source_key],
        "source_file": source_key,
        "location_id": None,
        "cuisine_id": None,
    }


def raw_review_row(review: dict[str, Any], source_key: str) -> dict[str, Any]:
    """A review from the raw Apify export (every value arrives as text)."""
    text = clean_value(review.get("text"))
    stars = to_int(review.get("stars"))
    return {
        "review_id": review["reviewId"],
        "place_id": review["placeId"],
        "original_rating": stars,
        "weak_label": weak_label_from_stars(stars),
        "published_at": clean_value(review.get("publishedAtDate")),
        "has_text": int(text is not None),
        "text_raw": text,
        "original_language": clean_value(review.get("originalLanguage")),
        "text_translated": clean_value(review.get("textTranslated")),
        "response_from_owner_text": clean_value(review.get("responseFromOwnerText")),
        "likes_count": to_int(review.get("likesCount")),
        "review_origin": clean_value(review.get("reviewOrigin")),
        "visited_in": clean_value(review.get("visitedIn")),
        "detailed_rating_json": to_json(review.get("reviewDetailedRating")),
        "review_context_json": to_json(review.get("reviewContext")),
        "data_source": "milestone1_collection",
        "source_file": source_key,
    }


PROCESSED_COLUMNS = (
    "text_clean", "text_emoji_text", "text_model", "text_final", "text_tfidf",
    "language", "has_elongation", "n_words", "n_tokens", "is_duplicate",
    "is_near_duplicate", "usable", "split",
)


def processed_values(row: dict[str, str], *, language_column: str,
                     duplicate_column: str, split_value: Optional[str]) -> dict[str, Any]:
    return {
        "text_clean": clean_value(row.get("text_clean")),
        "text_emoji_text": clean_value(row.get("text_emoji_text")),
        "text_model": clean_value(row.get("text_model")),
        "text_final": clean_value(row.get("text_final")),
        "text_tfidf": clean_value(row.get("text_tfidf")),
        "language": clean_value(row.get(language_column)),
        "has_elongation": to_bool_int(row.get("has_elongation")),
        "n_words": to_int(row.get("n_words")),
        "n_tokens": to_int(row.get("n_tokens")),
        "is_duplicate": to_bool_int(row.get(duplicate_column)),
        "is_near_duplicate": to_bool_int(row.get("is_near_duplicate")),
        "usable": to_bool_int(row.get("usable")),
        "split": split_value,
    }


def enrichment_review_row(row: dict[str, str], source_key: str) -> dict[str, Any]:
    """A review from enrichment_cleaned.csv (already cleaned by the sentiment pipeline)."""
    text = clean_value(row.get("text_raw"))
    stars = to_int(row.get("stars"))
    values = {
        "review_id": row["review_id"],
        "place_id": row["place_id"],
        "original_rating": stars,
        "weak_label": weak_label_from_stars(stars),
        "published_at": clean_value(row.get("published_at")),
        "has_text": int(text is not None),
        "text_raw": text,
        "original_language": clean_value(row.get("original_language")),
        "text_translated": clean_value(row.get("text_translated")),
        "response_from_owner_text": clean_value(row.get("response_from_owner_text")),
        "likes_count": None,
        "review_origin": None,
        "visited_in": None,
        "detailed_rating_json": None,
        "review_context_json": None,
        "data_source": "milestone3_enrichment",
        "source_file": source_key,
        "processed_from": source_key,
    }
    # Enrichment reviews were never part of the Milestone 1 train/val/test split.
    values.update(processed_values(row, language_column="detected_language",
                                   duplicate_column="is_exact_duplicate", split_value=None))
    return values


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

@dataclass
class SourceResult:
    source: Source
    rows_read: int = 0
    rows_inserted: int = 0
    rows_skipped: int = 0
    notes: list[str] = field(default_factory=list)


class DatabaseBuilder:
    def __init__(self, root: Path, connection: sqlite3.Connection) -> None:
        self.root = root
        self.db = connection
        self.results: list[SourceResult] = []
        self.warnings: list[str] = []
        self.removed_places: set[str] = set()
        self.location_counts: dict[str, int] = {}

    # -- helpers -----------------------------------------------------------
    def _path(self, source: Source) -> Optional[Path]:
        path = self.root / source.path
        if path.exists():
            return path
        if source.required:
            raise FileNotFoundError(f"Required source missing: {source.path}")
        self.warnings.append(f"Optional source not found, skipped: {source.path}")
        return None


    def _insert(self, table: str, row: dict[str, Any]) -> bool:
        columns = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        cursor = self.db.execute(
            f"INSERT OR IGNORE INTO {table} ({columns}) VALUES ({marks})", tuple(row.values()))
        return cursor.rowcount == 1

    def _register_placeholder(self, source: Source) -> None:
        """source_files rows must exist before rows that reference them."""
        self.db.execute(
            "INSERT INTO source_files (source_key, path, sha256, rows_read, rows_inserted,"
            " rows_skipped) VALUES (?, ?, '', 0, 0, 0)", (source.key, source.path))

    def _finish(self, result: SourceResult, path: Path) -> None:
        """Fill in the source_files row once the source has been read."""
        notes = "; ".join([result.source.notes, *result.notes]).strip("; ")
        self.db.execute(
            "UPDATE source_files SET sha256 = ?, rows_read = ?, rows_inserted = ?,"
            " rows_skipped = ?, notes = ? WHERE source_key = ?",
            (sha256_of(path), result.rows_read, result.rows_inserted, result.rows_skipped,
             notes or None, result.source.key),
        )
        self.results.append(result)

    # -- stages ------------------------------------------------------------
    def load_restaurants(self) -> None:
        for source in RESTAURANT_SOURCES:
            path = self._path(source)
            result = SourceResult(source)
            self._register_placeholder(source)
            removed = invalid = duplicates = 0
            for place in read_json_list(path):
                result.rows_read += 1
                if not clean_value(place.get("placeId")) or not clean_value(place.get("title")):
                    invalid += 1
                elif (clean_value(place.get("categoryName")) in NOT_A_RESTAURANT_CATEGORIES
                      or place["placeId"] in EXCLUDED_DUPLICATE_STUB_IDS):
                    removed += 1
                    self.removed_places.add(place["placeId"])
                elif self._insert("restaurants", restaurant_row(place, source.key)):
                    result.rows_inserted += 1
                    continue
                else:
                    duplicates += 1
                result.rows_skipped += 1
            for count, what in ((removed, "not a restaurant (removed with their reviews)"),
                                (invalid, "missing placeId or title"),
                                (duplicates, "duplicate place_id")):
                if count:
                    result.notes.append(f"{count} skipped: {what}")
            self._finish(result, path)

    def apply_recommendability(self) -> None:
        """Mark restaurants that stay in the database but are never recommended.

        The first matching reason wins, in this order: closed, food_court,
        no_google_rating, too_few_ratings.
        """
        rules = [
            ("closed", "permanently_closed = 1 OR temporarily_closed = 1", ()),
            *[(reason, "place_id = ?", (place_id,))
              for place_id, reason in NOT_RECOMMENDABLE_PLACE_IDS.items()],
            *[(reason, "category_name = ?", (category,))
              for category, reason in NOT_RECOMMENDABLE_CATEGORIES.items()],
            ("no_google_rating", "total_score IS NULL OR reviews_count IS NULL", ()),
            ("too_few_ratings", "reviews_count < ?", (MIN_GOOGLE_RATINGS,)),
        ]
        for reason, condition, params in rules:
            self.db.execute(
                f"UPDATE restaurants SET is_recommendable = 0, exclusion_reason = ? "
                f"WHERE is_recommendable = 1 AND ({condition})", (reason, *params))

    def apply_manual_locations(self) -> None:
        source = LOCATION_MANUAL
        path = self._path(source)
        if path is None:
            return
        result = SourceResult(source)
        self._register_placeholder(source)
        unknown_place = invalid_value = changed = 0
        for row in read_csv_rows(path):
            result.rows_read += 1
            value = clean_value((row.get("location_manual") or "").strip())
            if value is None:
                result.rows_skipped += 1
                continue
            if value not in locations.LOCATIONS:
                invalid_value += 1
                result.rows_skipped += 1
                continue
            before = self.db.execute("SELECT location_id FROM restaurants WHERE place_id = ?",
                                     (row.get("place_id"),)).fetchone()
            if before is None:
                unknown_place += 1
                result.rows_skipped += 1
                continue
            changed += before[0] is not None and before[0] != value
            self.db.execute("UPDATE restaurants SET location_id = ?, location_evidence = 'manual'"
                            " WHERE place_id = ?", (value, row.get("place_id")))
            result.rows_inserted += 1
        if invalid_value:
            result.notes.append(f"{invalid_value} rows skipped: location_manual must be one of "
                                + ", ".join(locations.LOCATIONS))
        if unknown_place:
            result.notes.append(f"{unknown_place} place_id not among the restaurants")
        if changed:
            result.notes.append(f"{changed} restaurants changed from an automatic location")
        self._finish(result, path)

    def apply_manual_cuisines(self) -> None:
        source = CUISINE_MANUAL
        path = self._path(source)
        if path is None:
            return
        result = SourceResult(source)
        self._register_placeholder(source)
        unknown_place = invalid_value = 0
        for row in read_csv_rows(path):
            result.rows_read += 1
            value = clean_value((row.get("cuisine_manual") or "").strip())
            if value is None:
                result.rows_skipped += 1
            elif value not in cuisines.CUISINE_IDS:
                invalid_value += 1
                result.rows_skipped += 1
            elif self.db.execute("UPDATE restaurants SET cuisine_id = ?, cuisine_evidence = 'manual'"
                                 " WHERE place_id = ?", (value, row.get("place_id"))).rowcount == 1:
                result.rows_inserted += 1
            else:
                unknown_place += 1
                result.rows_skipped += 1
        if invalid_value:
            result.notes.append(f"{invalid_value} rows skipped: cuisine_manual must be a cuisine_id"
                                " from the cuisines table")
        if unknown_place:
            result.notes.append(f"{unknown_place} place_id not among the restaurants")
        self._finish(result, path)

    def apply_city_corrections(self) -> None:
        source = CITY_CORRECTIONS
        path = self._path(source)
        if path is None:
            return
        result = SourceResult(source)
        self._register_placeholder(source)
        unknown = 0
        for row in read_csv_rows(path):
            result.rows_read += 1
            value = clean_value((row.get("city_clean") or "").strip())
            if value is None:
                result.rows_skipped += 1
                continue
            cursor = self.db.execute("UPDATE restaurants SET city_clean = ? WHERE place_id = ?",
                                     (value, row.get("place_id")))
            if cursor.rowcount == 1:
                result.rows_inserted += 1
            else:
                unknown += 1
                result.rows_skipped += 1
        if unknown:
            result.notes.append(f"{unknown} place_id not among the restaurants")
        self._finish(result, path)

    def _known_places(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT place_id FROM restaurants")}

    def load_reviews(self) -> None:
        places = self._known_places()
        for source in REVIEW_SOURCES:
            path = self._path(source)
            if path is None:
                continue
            result = SourceResult(source)
            self._register_placeholder(source)
            if path.suffix == ".json":
                records: Iterable[dict[str, Any]] = read_json_list(path)
                mapper: Callable[[dict[str, Any], str], dict[str, Any]] = raw_review_row
                id_key, place_key = "reviewId", "placeId"
            else:
                records = read_csv_rows(path)
                mapper = enrichment_review_row
                id_key, place_key = "review_id", "place_id"
            duplicates = unknown_place = removed_place = 0
            for record in records:
                result.rows_read += 1
                if not clean_value(record.get(id_key)):
                    result.rows_skipped += 1
                    continue
                if record.get(place_key) in self.removed_places:
                    removed_place += 1
                    result.rows_skipped += 1
                    continue
                if record.get(place_key) not in places:
                    unknown_place += 1
                    result.rows_skipped += 1
                    continue
                if self._insert("reviews", mapper(record, source.key)):
                    result.rows_inserted += 1
                else:
                    duplicates += 1
                    result.rows_skipped += 1
            if duplicates:
                result.notes.append(f"{duplicates} review_id already stored from an earlier source (kept the earlier one)")
            if removed_place:
                result.notes.append(f"{removed_place} reviews skipped: their place is not a restaurant")
            if unknown_place:
                result.notes.append(f"{unknown_place} reviews skipped: place_id not among the restaurants")
            self._finish(result, path)

    def attach_milestone1_processing(self) -> None:
        for source in PROCESSED_TEXT_SOURCES:
            path = self._path(source)
            result = SourceResult(source)
            self._register_placeholder(source)
            assignments = ", ".join(f"{c} = ?" for c in PROCESSED_COLUMNS)
            missing = 0
            for row in read_csv_rows(path):
                result.rows_read += 1
                values = processed_values(row, language_column="language",
                                          duplicate_column="is_duplicate",
                                          split_value=clean_value(row.get("split")))
                cursor = self.db.execute(
                    f"UPDATE reviews SET {assignments}, processed_from = ? "
                    "WHERE review_id = ? AND processed_from IS NULL",
                    (*[values[c] for c in PROCESSED_COLUMNS], source.key, row.get("reviewId")),
                )
                if cursor.rowcount == 1:
                    result.rows_inserted += 1
                else:
                    missing += 1
                    result.rows_skipped += 1
            if missing:
                result.notes.append(f"{missing} rows have no matching review in the database"
                                    " (for example reviews of removed places)")
            self._finish(result, path)

    def load_labels(self) -> None:
        known = {r[0] for r in self.db.execute("SELECT review_id FROM reviews")}
        loaders = {
            "labels_text_relabel": self._labels_text_relabel,
            "labels_final_development": self._labels_final_development,
            "labels_neutral_candidates": self._labels_neutral_candidates,
        }
        for source in LABEL_SOURCES:
            path = self._path(source)
            if path is None:
                continue
            result = SourceResult(source)
            self._register_placeholder(source)
            not_in_db = 0
            for review_id, label, label_type, confidence, notes in loaders[source.key](path, result):
                if review_id not in known:
                    not_in_db += 1
                    result.rows_skipped += 1
                    continue
                inserted = self._insert("review_labels", {
                    "review_id": review_id, "label": label, "label_type": label_type,
                    "label_source": source.key, "confidence": confidence, "notes": notes,
                })
                result.rows_inserted += int(inserted)
                result.rows_skipped += int(not inserted)
            if not_in_db:
                result.notes.append(f"{not_in_db} labelled reviews are not in the reviews table")
            self._finish(result, path)

    @staticmethod
    def _labels_text_relabel(path: Path, result: SourceResult):
        for row in read_csv_rows(path):
            result.rows_read += 1
            if to_bool_int(row.get("relabeled")) != 1 or not clean_value(row.get("label_text")):
                result.rows_skipped += 1
                continue
            yield (row["reviewId"], row["label_text"].strip(), "human",
                   clean_value(row.get("label_confidence")), clean_value(row.get("label_notes")))

    @staticmethod
    def _labels_final_development(path: Path, result: SourceResult):
        for row in read_csv_rows(path):
            result.rows_read += 1
            if clean_value(row.get("annotation_provenance")) != "ai_assisted" or not clean_value(row.get("human_label")):
                result.rows_skipped += 1
                continue
            note = "; ".join(x for x in (clean_value(row.get("label_source")),
                                          clean_value(row.get("annotation_notes"))) if x)
            yield (row["review_id"], row["human_label"].strip(), "ai_assisted", None, note or None)

    @staticmethod
    def _labels_neutral_candidates(path: Path, result: SourceResult):
        for row in read_csv_rows(path):
            result.rows_read += 1
            if not clean_value(row.get("suggested_sentiment")):
                result.rows_skipped += 1
                continue
            yield (row["reviewId"], row["suggested_sentiment"].strip(), "ai_assisted", None,
                   clean_value(row.get("annotation_source")))

    def load_predictions(self) -> None:
        """Import sentiment predictions, matched on review_id and place_id."""
        review_place = dict(self.db.execute("SELECT review_id, place_id FROM reviews"))
        for source in PREDICTION_SOURCES:
            path = self._path(source)
            if path is None:
                continue
            result = SourceResult(source)
            self._register_placeholder(source)
            # File date, not the clock: rebuilding from the same file gives the same database.
            imported_at = _file_date(path)
            counts = {"not_in_db": 0, "removed_place": 0, "place_mismatch": 0,
                      "bad_label": 0, "bad_uncertain": 0, "duplicate": 0}
            for row in read_csv_rows(path):
                result.rows_read += 1
                review_id, place_id = clean_value(row.get("review_id")), clean_value(row.get("place_id"))
                label = (clean_value(row.get("sentiment_label")) or "").strip().lower()
                uncertain = to_bool_int(row.get("is_uncertain"))
                reason = None
                if review_id not in review_place:
                    reason = "removed_place" if place_id in self.removed_places else "not_in_db"
                elif review_place[review_id] != place_id:
                    reason = "place_mismatch"
                elif label not in PREDICTION_LABELS:
                    reason = "bad_label"
                elif uncertain is None:
                    reason = "bad_uncertain"
                if reason is None:
                    inserted = self._insert("sentiment_predictions", {
                        "review_id": review_id, "place_id": place_id, "sentiment_label": label,
                        "confidence": to_float(row.get("confidence")), "is_uncertain": uncertain,
                        "p_negative": to_float(row.get("p_negative")),
                        "p_neutral": to_float(row.get("p_neutral")),
                        "p_positive": to_float(row.get("p_positive")),
                        "model_version": clean_value(row.get("model_version")) or source.key,
                        "imported_at": imported_at,
                    })
                    if inserted:
                        result.rows_inserted += 1
                        continue
                    reason = "duplicate"
                counts[reason] += 1
                result.rows_skipped += 1
            labels = {
                "not_in_db": "review_id not in the reviews table",
                "removed_place": "their place is not a restaurant (removed)",
                "place_mismatch": "place_id differs from the review's place",
                "bad_label": "unknown sentiment_label",
                "bad_uncertain": "is_uncertain is not 0/1",
                "duplicate": "review_id + model_version already stored",
            }
            for key, n in counts.items():
                if n:
                    result.notes.append(f"{n} skipped: {labels[key]}")
            self._finish(result, path)

    # -- checks ------------------------------------------------------------
    def check(self) -> dict[str, Any]:
        q = lambda sql: self.db.execute(sql).fetchone()[0]
        problems = self.db.execute("PRAGMA foreign_key_check").fetchall()
        summary = {
            "restaurants": q("SELECT COUNT(*) FROM restaurants"),
            "restaurants_removed_not_a_restaurant": len(self.removed_places),
            "restaurants_recommendable": q("SELECT COUNT(*) FROM restaurants WHERE is_recommendable = 1"),
            "not_recommendable_by_reason": dict(self.db.execute(
                "SELECT exclusion_reason, COUNT(*) FROM restaurants WHERE is_recommendable = 0"
                " GROUP BY exclusion_reason ORDER BY exclusion_reason").fetchall()),
            "restaurants_with_city_clean": q("SELECT COUNT(*) FROM restaurants WHERE city_clean IS NOT NULL"),
            "restaurants_with_cuisine": q("SELECT COUNT(*) FROM restaurants WHERE cuisine_id IS NOT NULL"),
            "fast_food_places": q("SELECT COUNT(*) FROM restaurants WHERE is_fast_food = 1"),
            "recommendable_without_cuisine": q("SELECT COUNT(*) FROM restaurants"
                                               " WHERE is_recommendable = 1 AND cuisine_id IS NULL"),
            "restaurants_by_location": dict(self.db.execute(
                "SELECT COALESCE(location_id, 'unresolved'), COUNT(*) FROM restaurants"
                " GROUP BY 1 ORDER BY 1").fetchall()),
            "reviews": q("SELECT COUNT(*) FROM reviews"),
            "reviews_with_text": q("SELECT COUNT(*) FROM reviews WHERE has_text = 1"),
            "reviews_processed": q("SELECT COUNT(*) FROM reviews WHERE processed_from IS NOT NULL"),
            "restaurants_with_reviews": q("SELECT COUNT(DISTINCT place_id) FROM reviews"),
            "restaurants_with_text_reviews": q("SELECT COUNT(DISTINCT place_id) FROM reviews WHERE has_text = 1"),
            "review_labels": q("SELECT COUNT(*) FROM review_labels"),
            "sentiment_predictions": q("SELECT COUNT(*) FROM sentiment_predictions"),
            "trusted_predictions": q("SELECT COUNT(*) FROM sentiment_predictions WHERE is_uncertain = 0"
                                     " AND sentiment_label IN ('positive', 'negative')"),
            "foreign_key_problems": len(problems),
        }
        if problems:
            raise RuntimeError(f"Foreign key check failed: {problems[:5]}")
        return summary


def build_database(root: Path = REPO_ROOT, out: Path = DEFAULT_DB_PATH,
                   *, verbose: bool = True) -> dict[str, Any]:
    """Rebuild the database at ``out`` from the sources under ``root``."""
    root, out = Path(root), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    connection = sqlite3.connect(tmp)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        builder = DatabaseBuilder(root, connection)
        with connection:
            builder.load_restaurants()
            builder.apply_recommendability()
            builder.apply_city_corrections()
            builder.location_counts = locations.resolve_database(connection)
            builder.apply_manual_locations()
            cuisines.apply_taxonomy(connection)
            builder.apply_manual_cuisines()
            builder.load_reviews()
            builder.attach_milestone1_processing()
            builder.load_labels()
            builder.load_predictions()
        summary = builder.check()
        connection.execute("VACUUM")
    except BaseException:
        connection.close()
        tmp.unlink(missing_ok=True)  # leave no half-built file behind
        raise
    finally:
        connection.close()
    try:
        os.replace(tmp, out)  # replace the old database only after a successful build
    except PermissionError:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"The new database was built, but {out.name} could not be replaced because "
            "another program has it open (for example DB Browser for SQLite or a sqlite3 "
            "window). Close it and run the build again; the old database is unchanged.")
    if verbose:
        print(f"Database written to {out}")
        for r in builder.results:
            print(f"  {r.source.key:38s} read {r.rows_read:6d}  inserted {r.rows_inserted:6d}"
                  f"  skipped {r.rows_skipped:5d}" + (f"  ({'; '.join(r.notes)})" if r.notes else ""))
        for w in builder.warnings:
            print("  WARNING:", w)
        for k, v in summary.items():
            print(f"  {k}: {v}")
    return {"summary": summary, "warnings": builder.warnings,
            "sources": {r.source.key: (r.rows_read, r.rows_inserted, r.rows_skipped) for r in builder.results}}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT,
                        help="repository root that contains the source files")
    parser.add_argument("--out", type=Path, default=DEFAULT_DB_PATH,
                        help="where to write the SQLite database")
    args = parser.parse_args(argv)
    build_database(args.root, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
