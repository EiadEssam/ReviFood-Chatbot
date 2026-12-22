"""SQLite implementation of the shared ``RecommendationService`` protocol.

The service reads ``revifood.db`` (built by ``database/build_database.py``)
in read-only mode. Every call opens and closes its own connection, so the
file is never left locked (this matters on Windows).

Rules applied here (see docs/RECOMMENDATION.md):

* Only recommendable restaurants are recommended; every restaurant can still
  be found by name, opened and read.
* A location filter only matches restaurants with that resolved
  ``location_id``; unresolved restaurants never match a location.
* ``cuisine_id = "fast_food"`` matches every fast-food place (``is_fast_food``)
  as well as places whose cuisine is fast food; other cuisines match
  ``cuisine_id`` only.
* Nothing is invented: missing values stay ``None``.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

from ..contracts import (
    CuisineOption,
    ErrorCode,
    ErrorDetail,
    GeoLocation,
    LanguageCode,
    LocationOption,
    NotFoundError,
    OpeningHoursEntry,
    PopularTimesEntry,
    RecommendationItem,
    RecommendationRequest,
    RecommendationResponse,
    ResponseStatus,
    RestaurantRecord,
    ReviewRecord,
    ReviewsDistribution,
    SentimentLabel,
    SentimentPrediction,
    SplitLabel,
)
from ..contracts.errors import InvalidInputError, UnsupportedIdentifierError
from . import ranking

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "revifood.db"
DB_PATH_ENV = "REVIFOOD_DB"

# location_id -> (display name, exact source_area label or None)
LOCATION_OPTIONS = (
    LocationOption("fifth_settlement", "Fifth Settlement", source_area="Fifth Settlement"),
    LocationOption("first_settlement", "First Settlement"),
    LocationOption("al_rehab", "Al Rehab"),
)
LOCATION_IDS = frozenset(o.location_id for o in LOCATION_OPTIONS)
FAST_FOOD = "fast_food"


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _json(value: Optional[str]) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return None


def _bool(value: Any) -> Optional[bool]:
    return None if value is None else bool(value)


def _enum(enum_type, value):
    try:
        return None if value is None else enum_type(value)
    except ValueError:
        return None


_ARABIC_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_ARABIC_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
                                 "ؤ": "و", "ئ": "ي"})
_NOT_WORD = re.compile(r"[^\w]+")


def normalize_name(text: str) -> str:
    """Lower case, no accents or Arabic diacritics, unified Arabic letters,
    punctuation removed ("Papa John's" -> "papa johns")."""
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch) or "؀" <= ch <= "ۿ")
    text = _ARABIC_DIACRITICS.sub("", text).translate(_ARABIC_LETTERS)
    text = text.replace("'", "").replace("’", "")
    return " ".join(_NOT_WORD.sub(" ", text).split())


def levenshtein(a: str, b: str) -> int:
    """Fewest single-letter insertions, deletions and replacements from a to b."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def typo_distance(query: str, title: str) -> Optional[int]:
    """How far a misspelled name is from a run of words in the title, or None.

    Both are normalized. Short names must be exact; 5 to 7 letters allow one
    mistake, longer names two. The first letter must be right.
    """
    wanted = query.replace(" ", "")
    if len(wanted) < 5:
        return None
    limit = 1 if len(wanted) < 8 else 2
    words, size = title.split(), len(query.split())
    best = None
    # One word more or fewer too: "aldor" is written "Al-durr" (two words).
    runs = (words[i:i + n] for n in (size - 1, size, size + 1) if n > 0
            for i in range(len(words) - n + 1))
    for run in runs:
        found = "".join(run)
        if found[:1] != wanted[:1] or abs(len(found) - len(wanted)) > limit:
            continue
        distance = levenshtein(wanted, found)
        if distance <= limit and (best is None or distance < best):
            best = distance
    return best


def _error(code: ErrorCode, message: str, field: str, value: Any) -> ErrorDetail:
    return ErrorDetail(code=code, message=message, field=field, details={field: value})


# --------------------------------------------------------------------------
# Service
# --------------------------------------------------------------------------

class SQLiteRecommendationService:
    """Implements ``RecommendationService`` on top of ``revifood.db``."""

    def __init__(self, db_path: Optional[Path | str] = None,
                 config: ranking.RankingConfig = ranking.DEFAULT_CONFIG,
                 model_version: Optional[str] = None) -> None:
        self.db_path = Path(db_path or os.environ.get(DB_PATH_ENV) or DEFAULT_DB_PATH)
        self.config = config
        self.model_version = model_version  # None: newest imported sentiment model

    # -- connection --------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found: {self.db_path}. Build it with "
                "'py -m Milestone3.recommendation.database.build_database'.")
        connection = sqlite3.connect(f"{self.db_path.resolve().as_uri()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def _sentiment_version(self, db: sqlite3.Connection) -> Optional[str]:
        if self.model_version is not None:
            return self.model_version
        row = db.execute("SELECT model_version FROM sentiment_predictions"
                         " GROUP BY model_version ORDER BY MAX(imported_at) DESC,"
                         " model_version DESC LIMIT 1").fetchone()
        return row[0] if row else None

    # -- validation --------------------------------------------------------
    @staticmethod
    def _cuisine_ids(db: sqlite3.Connection) -> set[str]:
        return {r[0] for r in db.execute("SELECT cuisine_id FROM cuisines")}

    @staticmethod
    def _check_location(location_id: Optional[str]) -> None:
        if location_id is not None and location_id not in LOCATION_IDS:
            raise UnsupportedIdentifierError(
                ErrorCode.UNSUPPORTED_LOCATION, "Unsupported location_id",
                field="location_id", details={"location_id": location_id})

    # -- 1. recommend_restaurants -------------------------------------------
    def recommend_restaurants(self, location_id: str, cuisine_id: Optional[str] = None,
                              top_k: int = 5) -> RecommendationResponse:
        """Never raises: problems come back as a status with an ErrorDetail."""
        request = RecommendationRequest(location_id, cuisine_id, top_k)

        def fail(status: ResponseStatus, error: ErrorDetail) -> RecommendationResponse:
            return RecommendationResponse(request=request, status=status, error=error)

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            return fail(ResponseStatus.INVALID_INPUT, _error(
                ErrorCode.INVALID_INPUT, "top_k must be a positive integer", "top_k", repr(top_k)))
        if not isinstance(location_id, str) or location_id not in LOCATION_IDS:
            return fail(ResponseStatus.UNSUPPORTED, _error(
                ErrorCode.UNSUPPORTED_LOCATION, "Unsupported location_id", "location_id",
                repr(location_id) if not isinstance(location_id, str) else location_id))
        try:
            with closing(self._connect()) as db:
                if cuisine_id is not None and (not isinstance(cuisine_id, str)
                                               or cuisine_id not in self._cuisine_ids(db)):
                    return fail(ResponseStatus.UNSUPPORTED, _error(
                        ErrorCode.UNSUPPORTED_CUISINE, "Unsupported cuisine_id", "cuisine_id",
                        cuisine_id if isinstance(cuisine_id, str) else repr(cuisine_id)))
                scored, rows = self._rank(db, location_id, cuisine_id)
                items = tuple(
                    RecommendationItem(restaurant=self._restaurant(rows[s.candidate.place_id]),
                                       rank=i, score=round(s.score, 4))
                    for i, s in enumerate(scored[:top_k], start=1))
        except Exception as exc:  # the contract says this call never raises
            return fail(ResponseStatus.INTERNAL_ERROR, ErrorDetail(
                code=ErrorCode.INTERNAL_ERROR, message=f"{type(exc).__name__}: {exc}"))
        return RecommendationResponse(request=request, status=ResponseStatus.SUCCESS, items=items)

    def _rank(self, db: sqlite3.Connection, location_id: str, cuisine_id: Optional[str]):
        prior = ranking.prior_rating((r[0] for r in db.execute(
            "SELECT total_score FROM restaurants WHERE is_recommendable = 1")),
            self.config.prior_quantile)
        where = ["r.is_recommendable = 1", "r.location_id = ?"]
        params: list[Any] = [location_id]
        if cuisine_id == FAST_FOOD:
            where.append("(r.cuisine_id = ? OR r.is_fast_food = 1)")
            params.append(cuisine_id)
        elif cuisine_id is not None:
            where.append("r.cuisine_id = ?")
            params.append(cuisine_id)
        version = self._sentiment_version(db)
        rows = db.execute(
            "SELECT r.*, COALESCE(s.trusted_positive, 0) AS trusted_positive,"
            " COALESCE(s.trusted_negative, 0) AS trusted_negative"
            " FROM restaurants r LEFT JOIN restaurant_sentiment s"
            " ON s.place_id = r.place_id AND s.model_version = ?"
            f" WHERE {' AND '.join(where)}", (version, *params)).fetchall()
        candidates = [ranking.Candidate(
            place_id=r["place_id"], title=r["title"], total_score=r["total_score"],
            reviews_count=r["reviews_count"], trusted_positive=r["trusted_positive"],
            trusted_negative=r["trusted_negative"]) for r in rows]
        return ranking.rank(candidates, prior, self.config), {r["place_id"]: r for r in rows}

    def explain_ranking(self, location_id: str, cuisine_id: Optional[str] = None
                        ) -> list[ranking.ScoredCandidate]:
        """Every candidate with its score parts (for analysis, not in the contract)."""
        self._check_location(location_id)
        with closing(self._connect()) as db:
            return self._rank(db, location_id, cuisine_id)[0]

    # -- 2. get_restaurant_details ------------------------------------------
    def get_restaurant_details(self, place_id: str) -> RestaurantRecord:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM restaurants WHERE place_id = ?", (place_id,)).fetchone()
        if row is None:
            raise NotFoundError(ErrorCode.PLACE_NOT_FOUND, "Unknown place_id",
                                field="place_id", details={"place_id": place_id})
        return self._restaurant(row)

    # -- 3. get_restaurant_reviews ------------------------------------------
    def get_restaurant_reviews(self, place_id: str, limit: Optional[int] = None
                               ) -> tuple[ReviewRecord, ...]:
        """Written reviews first, newest first; reviews with stars only come after."""
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 0):
            raise InvalidInputError(ErrorCode.INVALID_INPUT,
                                    "limit must be a non-negative integer or None", field="limit")
        with closing(self._connect()) as db:
            place = db.execute("SELECT place_id, title, source_area, location_id FROM restaurants"
                               " WHERE place_id = ?", (place_id,)).fetchone()
            if place is None:
                raise NotFoundError(ErrorCode.PLACE_NOT_FOUND, "Unknown place_id",
                                    field="place_id", details={"place_id": place_id})
            version = self._sentiment_version(db)
            sql = ("SELECT v.*, p.sentiment_label, p.confidence AS p_confidence, p.is_uncertain,"
                   " p.p_negative, p.p_neutral, p.p_positive, p.model_version,"
                   " (SELECT l.label FROM review_labels l WHERE l.review_id = v.review_id"
                   "  AND l.label_type = 'human' ORDER BY l.label_source LIMIT 1) AS human_label"
                   " FROM reviews v LEFT JOIN sentiment_predictions p"
                   " ON p.review_id = v.review_id AND p.model_version = ?"
                   " WHERE v.place_id = ?"
                   " ORDER BY v.has_text DESC, v.published_at DESC, v.review_id")
            params: list[Any] = [version, place_id]
            if limit is not None:
                sql += " LIMIT ?"
                params.append(limit)
            rows = db.execute(sql, params).fetchall()
        return tuple(self._review(r, place) for r in rows)

    # -- 4. get_supported_locations -----------------------------------------
    def get_supported_locations(self) -> tuple[LocationOption, ...]:
        return LOCATION_OPTIONS

    # -- 5. get_supported_cuisines ------------------------------------------
    def get_supported_cuisines(self, location_id: Optional[str] = None
                               ) -> tuple[CuisineOption, ...]:
        """Cuisines with at least one recommendable restaurant (in the location)."""
        self._check_location(location_id)
        where, params = "r.is_recommendable = 1", []
        if location_id is not None:
            where += " AND r.location_id = ?"
            params.append(location_id)
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT c.cuisine_id, c.display_name, c.source_category_names FROM cuisines c"
                " WHERE EXISTS (SELECT 1 FROM restaurants r WHERE " + where +
                " AND (r.cuisine_id = c.cuisine_id OR (c.cuisine_id = ? AND r.is_fast_food = 1)))"
                " ORDER BY c.sort_order", (*params, FAST_FOOD)).fetchall()
        return tuple(CuisineOption(r["cuisine_id"], r["display_name"],
                                   tuple(_json(r["source_category_names"]) or ()))
                     for r in rows)

    # -- 6. search_restaurants ----------------------------------------------
    def search_restaurants(self, name: str, location_id: Optional[str] = None
                           ) -> tuple[RestaurantRecord, ...]:
        """All restaurants whose normalized title contains the normalized name.

        When none does, the name is taken as misspelled: the restaurants with the
        smallest Levenshtein distance are returned (see ``typo_distance``).

        Several results mean several branches or similar names: the chatbot
        asks which one. Exact matches come first, then recommendable places,
        then places with more Google ratings.
        """
        if not isinstance(name, str) or not normalize_name(name):
            raise InvalidInputError(ErrorCode.INVALID_INPUT, "name must be a non-empty string",
                                    field="name")
        self._check_location(location_id)
        query = normalize_name(name)
        with closing(self._connect()) as db:
            if location_id is None:
                rows = db.execute("SELECT * FROM restaurants").fetchall()
            else:
                rows = db.execute("SELECT * FROM restaurants WHERE location_id = ?",
                                  (location_id,)).fetchall()
        matches = []
        for row in rows:
            title = normalize_name(row["title"] or "")
            if query in title:
                matches.append((title != query, -row["is_recommendable"],
                                -(row["reviews_count"] or 0), row["title"], row["place_id"], row))
        if not matches:
            close = [(typo_distance(query, normalize_name(row["title"] or "")), row)
                     for row in rows]
            nearest = min((d for d, _ in close if d is not None), default=None)
            matches = [(True, -row["is_recommendable"], -(row["reviews_count"] or 0),
                        row["title"], row["place_id"], row)
                       for d, row in close if d is not None and d == nearest]
        matches.sort(key=lambda m: m[:5])
        return tuple(self._restaurant(m[-1]) for m in matches)

    # -- extra (not in the contract) ----------------------------------------
    def get_sentiment_summary(self, place_id: str) -> dict[str, Any]:
        """Trusted sentiment counts for one restaurant (for the chatbot reply)."""
        with closing(self._connect()) as db:
            if db.execute("SELECT 1 FROM restaurants WHERE place_id = ?", (place_id,)).fetchone() is None:
                raise NotFoundError(ErrorCode.PLACE_NOT_FOUND, "Unknown place_id",
                                    field="place_id", details={"place_id": place_id})
            version = self._sentiment_version(db)
            row = db.execute("SELECT * FROM restaurant_sentiment WHERE place_id = ? AND model_version = ?",
                             (place_id, version)).fetchone()
        positive = row["trusted_positive"] if row else 0
        negative = row["trusted_negative"] if row else 0
        trusted = positive + negative
        return {
            "place_id": place_id, "model_version": version,
            "trusted_positive": positive, "trusted_negative": negative,
            "trusted_reviews": trusted,
            "excluded_predictions": row["excluded_predictions"] if row else 0,
            "positive_share": positive / trusted if trusted else None,
            "enough_for_ranking": trusted >= self.config.min_trusted,
        }

    # -- row mapping ---------------------------------------------------------
    @staticmethod
    def _restaurant(row: sqlite3.Row) -> RestaurantRecord:
        stars = [row[k] for k in ("one_star", "two_star", "three_star", "four_star", "five_star")]
        has_distribution = any(s is not None for s in stars)
        hours = _json(row["opening_hours_json"]) or []
        popular = _json(row["popular_times_json"]) or {}
        lat, lng = row["latitude"], row["longitude"]
        return RestaurantRecord(
            place_id=row["place_id"],
            title=row["title"],
            category_name=row["category_name"],
            categories=tuple(_json(row["categories_json"]) or ()),
            cuisine_id=row["cuisine_id"],
            address=row["address"],
            # city_clean holds a hand correction of the raw city; the raw value is kept in the DB.
            city=row["city_clean"] or row["city"],
            location=GeoLocation(lat, lng) if lat is not None and lng is not None else None,
            total_score=row["total_score"],
            reviews_count=row["reviews_count"],
            reviews_distribution=ReviewsDistribution(*stars) if has_distribution else None,
            price=row["price"],
            phone=row["phone"],
            website=row["website"],
            url=row["url"],
            permanently_closed=_bool(row["permanently_closed"]),
            temporarily_closed=_bool(row["temporarily_closed"]),
            located_in=row["located_in"],
            opening_hours=tuple(OpeningHoursEntry(h.get("day"), h.get("hours"))
                                for h in hours if isinstance(h, dict)),
            menu=row["menu"],
            popular_times_histogram={
                day: tuple(PopularTimesEntry(e.get("hour"), e.get("occupancy_percent"))
                           for e in entries if isinstance(e, dict))
                for day, entries in popular.items() if isinstance(entries, list)},
            scraped_at=row["scraped_at"],
            neighborhood=row["neighborhood"],
            street=row["street"],
            description=row["description"],
            source_file=row["source_file"],
            latitude=lat,
            longitude=lng,
            has_menu=row["menu"] is not None,
            has_opening_hours=bool(hours),
            has_popular_times=bool(popular),
            has_reviews_distribution=has_distribution,
            source_area=row["source_area"],
            location_id=row["location_id"],
        )

    @staticmethod
    def _review(row: sqlite3.Row, place: sqlite3.Row) -> ReviewRecord:
        prediction = None
        if row["sentiment_label"] is not None:
            probabilities = {label: row[col] for label, col in (
                (SentimentLabel.NEGATIVE, "p_negative"), (SentimentLabel.NEUTRAL, "p_neutral"),
                (SentimentLabel.POSITIVE, "p_positive")) if row[col] is not None}
            prediction = SentimentPrediction(
                input_text=row["text_raw"] or "",
                label=SentimentLabel(row["sentiment_label"]),
                confidence=row["p_confidence"],
                uncertain=bool(row["is_uncertain"]),
                probabilities=probabilities,
                model_id=row["model_version"],
            )
        return ReviewRecord(
            review_id=row["review_id"],
            place_id=row["place_id"],
            title=place["title"],
            source_area=place["source_area"],
            location_id=place["location_id"],
            original_rating=row["original_rating"],
            published_at=row["published_at"],
            text_raw=row["text_raw"],
            text_clean=row["text_clean"],
            text_emoji_text=row["text_emoji_text"],
            text_model=row["text_model"],
            text_final=row["text_final"],
            text_tfidf=row["text_tfidf"],
            original_language=row["original_language"],
            language=_enum(LanguageCode, row["language"]),
            weak_label=_enum(SentimentLabel, row["weak_label"]),
            human_label=_enum(SentimentLabel, row["human_label"]),
            predicted_sentiment=prediction,
            has_elongation=_bool(row["has_elongation"]),
            n_words=row["n_words"],
            n_tokens=row["n_tokens"],
            is_duplicate=_bool(row["is_duplicate"]),
            is_near_duplicate=_bool(row["is_near_duplicate"]),
            usable=_bool(row["usable"]),
            split=_enum(SplitLabel, row["split"]),
            response_from_owner_text=row["response_from_owner_text"],
            text_translated=row["text_translated"],
        )
