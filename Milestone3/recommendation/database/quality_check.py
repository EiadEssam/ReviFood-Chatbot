"""Data-quality checks for revifood.db.

Run from the repository root after building the database:

    py -m Milestone3.recommendation.database.quality_check [--db PATH] [--strict]

Writes:

* ``recommendation/docs/DATA_QUALITY_REPORT.md``: one line per check (dimension,
  severity, rows affected, pass/fail, suggested fix) plus field completeness;
* ``recommendation/data/quality_issues.csv``: one row per problem found, with
  the place_id / review_id so each one can be inspected or fixed. Contains
  restaurant names and IDs only, never review text.

Severity:

* ``error``   breaks the chatbot or a team rule; must be 0 before a release.
* ``warning`` wrong or doubtful information could reach a user; review it.
* ``info``    cosmetic or expected; listed so nothing is hidden.

Exit code: 0, or 1 when any ``error`` check fails (2 with ``--strict`` when any
``warning`` fails too), so the script can gate a build.

Checks only read the database; nothing is changed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

RECOMMENDATION_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB = RECOMMENDATION_DIR / "data" / "revifood.db"
DEFAULT_REPORT = RECOMMENDATION_DIR / "docs" / "DATA_QUALITY_REPORT.md"
DEFAULT_ISSUES = RECOMMENDATION_DIR / "data" / "quality_issues.csv"

# New Cairo study area (same box as the collection plan, with a margin).
LAT_RANGE = (29.95, 30.12)
LNG_RANGE = (31.35, 31.60)
FALLBACK_POINT_MIN_PLACES = 5      # same as location resolution
DUPLICATE_RADIUS_M = 100           # same normalized name closer than this = duplicate listing
FIRST_REVIEW_YEAR = 2010
EGYPT_MOBILE = re.compile(r"^\+20 1[0125] \d{8}$")          # +20 10 12345678
EGYPT_LANDLINE = re.compile(r"^\+20 \d{1,3} \d{6,8}$")      # +20 2 24285070 (Cairo)
PRICE = re.compile(r"^E£[\d,]+(–[\d,]+|\+)$")
POSTAL = re.compile(r"^\d{5}$")
JUNK_NEIGHBORHOOD = {"st", "street", "st،", "road", "rd"}
NEW_CAIRO_CITY = re.compile(
    r"new cairo|5th|fifth|tagmo|tagamo|التجمع|القاهره الجديده|القاهرة الجديدة|rehab|الرحاب|first|1st",
    re.IGNORECASE)
CITY_AREA_HINTS = {
    "fifth_settlement": re.compile(r"5th|fifth|tagmoaa 5|tagamoa 5|الخامس", re.IGNORECASE),
    "al_rehab": re.compile(r"rehab|الرحاب", re.IGNORECASE),
}
# Category words that should agree with the cuisine taxonomy when the category decided it.
CATEGORY_CUISINE_WORDS = {
    "pizza": "pizza", "hamburger": "burgers", "sushi": "sushi_japanese", "seafood": "seafood",
    "shawarma": "shawarma", "syrian": "levantine", "lebanese": "levantine", "egyptian": "egyptian",
    "italian": "italian", "chicken": "chicken", "breakfast": "breakfast",
}

DIMENSIONS = ("completeness", "validity", "consistency", "uniqueness", "plausibility", "coverage")


@dataclass
class Issue:
    key: str           # place_id or review_id
    name: str          # restaurant title (never review text)
    detail: str


@dataclass
class Check:
    check_id: str
    table: str
    dimension: str
    severity: str
    title: str
    fix: str
    run: Callable[["Context"], list[Issue]]
    population: str = "restaurants"
    issues: list[Issue] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.issues


class Context:
    """Loads the tables once; checks read from here."""

    def __init__(self, db: sqlite3.Connection) -> None:
        db.row_factory = sqlite3.Row
        self.db = db
        self.restaurants = db.execute("SELECT * FROM restaurants").fetchall()
        self.by_place = {r["place_id"]: r for r in self.restaurants}
        self.reviews = db.execute(
            "SELECT review_id, place_id, original_rating, weak_label, published_at, has_text,"
            " text_raw, language, usable FROM reviews").fetchall()
        self.predictions = db.execute("SELECT * FROM sentiment_predictions").fetchall()
        self.labels = db.execute("SELECT * FROM review_labels").fetchall()
        self.cuisine_ids = {r[0] for r in db.execute("SELECT cuisine_id FROM cuisines")}
        self.counts = {
            "restaurants": len(self.restaurants),
            "recommendable": sum(1 for r in self.restaurants if r["is_recommendable"]),
            "reviews": len(self.reviews),
            "written reviews": sum(1 for v in self.reviews if v["has_text"]),
            "predictions": len(self.predictions),
            "labels": len(self.labels),
        }

    def title(self, place_id: str) -> str:
        r = self.by_place.get(place_id)
        return r["title"] if r else ""


def _r(r: sqlite3.Row, detail: str) -> Issue:
    return Issue(r["place_id"], r["title"] or "", detail)


def _km(a: sqlite3.Row, b: sqlite3.Row) -> float:
    lat1, lat2 = math.radians(a["latitude"]), math.radians(b["latitude"])
    dlat, dlng = lat2 - lat1, math.radians(b["longitude"] - a["longitude"])
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def normalize_title(title: str) -> str:
    return re.sub(r"\W", "", (title or "").casefold())


# --------------------------------------------------------------------------
# Restaurant checks
# --------------------------------------------------------------------------

def c_required(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        missing = [c for c in ("place_id", "title", "source_area", "url") if not r[c]]
        if missing:
            out.append(_r(r, "missing " + ", ".join(missing)))
    return out


def c_rating_valid(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        score, count = r["total_score"], r["reviews_count"]
        if (score is None) != (count is None):
            out.append(_r(r, f"rating {score} with count {count}"))
        elif score is not None and not (1.0 <= score <= 5.0):
            out.append(_r(r, f"rating {score} outside 1-5"))
        elif count is not None and count < 0:
            out.append(_r(r, f"negative rating count {count}"))
    return out


def c_star_distribution(ctx: Context) -> list[Issue]:
    keys = ("one_star", "two_star", "three_star", "four_star", "five_star")
    out = []
    for r in ctx.restaurants:
        if r["reviews_count"] is None or r["one_star"] is None:
            continue
        total = sum(r[k] or 0 for k in keys)
        if total != r["reviews_count"]:
            out.append(_r(r, f"stars add up to {total}, rating count is {r['reviews_count']}"))
        elif total:
            mean = sum((i + 1) * (r[k] or 0) for i, k in enumerate(keys)) / total
            if abs(mean - r["total_score"]) > 0.15:
                out.append(_r(r, f"star distribution mean {mean:.2f} vs rating {r['total_score']}"))
    return out


def c_coordinates(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        lat, lng = r["latitude"], r["longitude"]
        if lat is None or lng is None:
            out.append(_r(r, "no coordinates"))
        elif not (LAT_RANGE[0] <= lat <= LAT_RANGE[1] and LNG_RANGE[0] <= lng <= LNG_RANGE[1]):
            out.append(_r(r, f"({lat:.5f}, {lng:.5f}) outside New Cairo"))
    return out


def c_fallback_point(ctx: Context) -> list[Issue]:
    points = Counter((round(r["latitude"], 5), round(r["longitude"], 5))
                     for r in ctx.restaurants if r["latitude"] is not None)
    shared = {p for p, n in points.items() if n >= FALLBACK_POINT_MIN_PLACES}
    return [_r(r, f"shares coordinate {p} with {points[p] - 1} other places")
            for r in ctx.restaurants if r["latitude"] is not None
            for p in [(round(r["latitude"], 5), round(r["longitude"], 5))] if p in shared]


def c_closed_recommendable(ctx: Context) -> list[Issue]:
    return [_r(r, "closed but recommendable") for r in ctx.restaurants
            if r["is_recommendable"] and (r["permanently_closed"] or r["temporarily_closed"])]


def c_recommendable_rules(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        if r["is_recommendable"] and r["exclusion_reason"]:
            out.append(_r(r, f"recommendable with exclusion_reason {r['exclusion_reason']}"))
        elif not r["is_recommendable"] and not r["exclusion_reason"]:
            out.append(_r(r, "not recommendable without a reason"))
        elif r["is_recommendable"] and (r["reviews_count"] or 0) < 5:
            out.append(_r(r, f"recommendable with {r['reviews_count']} ratings"))
    return out


def c_missing_location(ctx: Context) -> list[Issue]:
    return [_r(r, f"no area ({r['location_evidence']})") for r in ctx.restaurants
            if r["is_recommendable"] and not r["location_id"]]


def c_missing_cuisine(ctx: Context) -> list[Issue]:
    return [_r(r, f"no cuisine (category {r['category_name']!r}, {r['cuisine_evidence']})")
            for r in ctx.restaurants if r["is_recommendable"] and not r["cuisine_id"]]


def c_unknown_ids(ctx: Context) -> list[Issue]:
    areas = {"fifth_settlement", "first_settlement", "al_rehab"}
    out = []
    for r in ctx.restaurants:
        if r["location_id"] and r["location_id"] not in areas:
            out.append(_r(r, f"unknown location_id {r['location_id']}"))
        if r["cuisine_id"] and r["cuisine_id"] not in ctx.cuisine_ids:
            out.append(_r(r, f"unknown cuisine_id {r['cuisine_id']}"))
    return out


def c_category_cuisine(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        category = (r["category_name"] or "").casefold()
        if not r["cuisine_id"] or r["cuisine_evidence"] == "manual":
            continue
        for word, cuisine in CATEGORY_CUISINE_WORDS.items():
            if re.search(rf"\b{word}\b", category) and r["cuisine_id"] != cuisine:
                out.append(_r(r, f"category {r['category_name']!r} but cuisine {r['cuisine_id']} "
                                 f"({r['cuisine_evidence']})"))
                break
    return out


def c_duplicate_listing(ctx: Context) -> list[Issue]:
    groups = defaultdict(list)
    for r in ctx.restaurants:
        if r["latitude"] is not None:
            groups[normalize_title(r["title"])].append(r)
    out = []
    for rows in groups.values():
        for i, a in enumerate(rows):
            for b in rows[i + 1:]:
                metres = _km(a, b) * 1000
                if metres <= DUPLICATE_RADIUS_M:
                    out.append(_r(b, f"same name as {a['place_id']} {metres:.0f} m away "
                                     f"(ratings {a['reviews_count']} vs {b['reviews_count']})"))
    return out


def c_branches(ctx: Context) -> list[Issue]:
    groups = defaultdict(list)
    for r in ctx.restaurants:
        groups[normalize_title(r["title"])].append(r)
    return [_r(r, f"one of {len(rows)} places named {rows[0]['title']!r}")
            for rows in groups.values() if len(rows) > 1 for r in rows]


def c_title_format(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        t = r["title"] or ""
        notes = []
        if re.search(r"[\u0600-\u06ff]", t) and re.search(r"[A-Za-z]{3,}", t):
            notes.append("Arabic and English in one name")
        if re.search(r"\s[|–—-]\s|\|", t):
            notes.append("separator (| or -)")
        if re.search(r"branch|فرع|mall|plaza|settlement|التجمع|rehab|الرحاب|new cairo", t, re.IGNORECASE):
            notes.append("branch or place inside the name")
        if t != t.strip() or "  " in t:
            notes.append("extra spaces")
        if len(t) > 45:
            notes.append(f"long ({len(t)} chars)")
        if notes:
            out.append(_r(r, "; ".join(notes)))
    return out


def c_city_outside(ctx: Context) -> list[Issue]:
    return [_r(r, f"city {r['city']!r} (area {r['location_id']})") for r in ctx.restaurants
            if r["city"] and not NEW_CAIRO_CITY.search(r["city"]) and not r["city_clean"]]


def c_city_conflict(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        city = r["city_clean"] or r["city"] or ""
        for area, pattern in CITY_AREA_HINTS.items():
            if pattern.search(city) and r["location_id"] and r["location_id"] != area \
                    and not (area == "al_rehab" and r["location_id"] == "first_settlement"):
                out.append(_r(r, f"city {city!r} but area {r['location_id']} ({r['location_evidence']})"))
    return out


def c_city_spelling(ctx: Context) -> list[Issue]:
    spellings = Counter(r["city"] for r in ctx.restaurants if r["city"])
    rare = {c for c, n in spellings.items() if n < 5}
    return [_r(r, f"rare city spelling {r['city']!r}") for r in ctx.restaurants
            if r["city"] in rare and not r["city_clean"]]


def c_junk_address(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        if r["neighborhood"] and r["neighborhood"].strip().casefold() in JUNK_NEIGHBORHOOD:
            out.append(_r(r, f"neighborhood {r['neighborhood']!r}"))
        if r["postal_code"] and (not POSTAL.match(r["postal_code"]) or r["postal_code"] == "11111"):
            out.append(_r(r, f"postal code {r['postal_code']!r}"))
    return out


def _hotline(phone: str) -> Optional[str]:
    """Egyptian 5-digit hotlines (19xxx, 15xxx, 16xxx, 17xxx) that the source
    turned into '+20 0219066', '+20 219606' or '+20 2019914'."""
    digits = re.sub(r"\D", "", phone)
    if digits.startswith("20"):
        digits = digits[2:]
    match = re.fullmatch(r"0?2?0?(1[5-9]\d{3})", digits)
    return match.group(1) if match else None


def c_phone(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        phone = r["phone"]
        if not phone or EGYPT_MOBILE.match(phone):
            continue
        hotline = _hotline(phone)
        if hotline:
            out.append(_r(r, f"phone {phone!r} looks like hotline {hotline} with a wrong prefix"))
        elif not EGYPT_LANDLINE.match(phone) or len(re.sub(r"\D", "", phone)) not in (11, 12):
            out.append(_r(r, f"phone {phone!r} has an unexpected length or format"))
    return out


def c_price(ctx: Context) -> list[Issue]:
    return [_r(r, f"price {r['price']!r}") for r in ctx.restaurants
            if r["price"] and not PRICE.match(r["price"])]


def c_json_fields(ctx: Context) -> list[Issue]:
    out = []
    for r in ctx.restaurants:
        for column in ("categories_json", "opening_hours_json", "popular_times_json",
                       "reviews_tags_json", "additional_info_json"):
            if r[column] is None:
                continue
            try:
                json.loads(r[column])
            except ValueError:
                out.append(_r(r, f"{column} is not valid JSON"))
    return out


# --------------------------------------------------------------------------
# Review, label and prediction checks
# --------------------------------------------------------------------------

def _v(ctx: Context, v: sqlite3.Row, detail: str) -> Issue:
    return Issue(v["review_id"], ctx.title(v["place_id"]), detail)


WEAK = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}


def c_review_orphans(ctx: Context) -> list[Issue]:
    return [_v(ctx, v, f"place {v['place_id']} not in restaurants")
            for v in ctx.reviews if v["place_id"] not in ctx.by_place]


def c_review_rating(ctx: Context) -> list[Issue]:
    out = []
    for v in ctx.reviews:
        if v["original_rating"] not in WEAK:
            out.append(_v(ctx, v, f"rating {v['original_rating']}"))
        elif v["weak_label"] != WEAK[v["original_rating"]]:
            out.append(_v(ctx, v, f"{v['original_rating']} stars but weak_label {v['weak_label']}"))
    return out


def c_review_text_flag(ctx: Context) -> list[Issue]:
    return [_v(ctx, v, f"has_text={v['has_text']} but text is {'present' if (v['text_raw'] or '').strip() else 'empty'}")
            for v in ctx.reviews if bool(v["has_text"]) != bool((v["text_raw"] or "").strip())]


def c_review_dates(ctx: Context) -> list[Issue]:
    now = datetime.now(timezone.utc)
    out = []
    for v in ctx.reviews:
        raw = v["published_at"]
        try:
            when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
        except (AttributeError, ValueError):
            out.append(_v(ctx, v, f"date {raw!r} not readable"))
            continue
        if when > now or when.year < FIRST_REVIEW_YEAR:
            out.append(_v(ctx, v, f"date {raw}"))
    return out


def c_review_count_vs_google(ctx: Context) -> list[Issue]:
    stored = Counter(v["place_id"] for v in ctx.reviews)
    return [_r(r, f"{stored[r['place_id']]} reviews stored, Google count {r['reviews_count']}")
            for r in ctx.restaurants
            if r["reviews_count"] is not None and stored[r["place_id"]] > r["reviews_count"]]


def c_duplicate_text(ctx: Context) -> list[Issue]:
    seen = {}
    out = []
    for v in ctx.reviews:
        text = re.sub(r"\s+", " ", (v["text_raw"] or "").strip().casefold())
        if not v["has_text"] or len(text.split()) < 4:
            continue
        key = (v["place_id"], text)
        if key in seen:
            out.append(_v(ctx, v, f"same text as review {seen[key]}"))
        else:
            seen[key] = v["review_id"]
    return out


def c_html(ctx: Context) -> list[Issue]:
    return [_v(ctx, v, "text contains <br> or HTML") for v in ctx.reviews
            if v["text_raw"] and re.search(r"<\s*br|</?\w+>", v["text_raw"], re.IGNORECASE)]


def c_language(ctx: Context) -> list[Issue]:
    return [_v(ctx, v, f"language {v['language']!r}") for v in ctx.reviews
            if v["has_text"] and v["language"] in (None, "none", "other")]


def c_prediction_match(ctx: Context) -> list[Issue]:
    review_place = {v["review_id"]: v["place_id"] for v in ctx.reviews}
    out = []
    for p in ctx.predictions:
        if review_place.get(p["review_id"]) != p["place_id"]:
            out.append(Issue(p["review_id"], ctx.title(p["place_id"]),
                             "prediction's place differs from its review's place"))
        elif p["sentiment_label"] not in ("negative", "neutral", "positive") or p["is_uncertain"] not in (0, 1):
            out.append(Issue(p["review_id"], ctx.title(p["place_id"]),
                             f"label {p['sentiment_label']!r}, is_uncertain {p['is_uncertain']!r}"))
    return out


def c_prediction_coverage(ctx: Context) -> list[Issue]:
    predicted = {p["review_id"] for p in ctx.predictions}
    return [_v(ctx, v, "usable written review without prediction") for v in ctx.reviews
            if v["has_text"] and v["usable"] == 1 and v["review_id"] not in predicted]


def c_sentiment_coverage(ctx: Context) -> list[Issue]:
    trusted = Counter(p["place_id"] for p in ctx.predictions
                      if p["is_uncertain"] == 0 and p["sentiment_label"] in ("positive", "negative"))
    return [_r(r, f"{trusted[r['place_id']]} trusted reviews") for r in ctx.restaurants
            if r["is_recommendable"] and trusted[r["place_id"]] < 3]


def c_label_text(ctx: Context) -> list[Issue]:
    has_text = {v["review_id"]: v for v in ctx.reviews}
    return [Issue(l["review_id"], ctx.title(has_text[l["review_id"]]["place_id"]) if l["review_id"] in has_text else "",
                  f"{l['label_type']} label on a review without text")
            for l in ctx.labels
            if l["review_id"] not in has_text or not has_text[l["review_id"]]["has_text"]]


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

def checks() -> list[Check]:
    C = Check
    return [
        # restaurants: must hold
        C("R01", "restaurants", "completeness", "error", "Required fields present (place_id, title, source_area, url)",
          "Fix the source row or drop it in build_database.py", c_required),
        C("R02", "restaurants", "validity", "error", "Rating 1-5 and rating count present together",
          "Check the source file; never edit ratings by hand", c_rating_valid),
        C("R03", "restaurants", "consistency", "error", "Star distribution adds up to the rating count and matches the rating",
          "Re-scrape the place", c_star_distribution),
        C("R04", "restaurants", "validity", "error", "Coordinates present and inside New Cairo",
          "Remove the place or correct the source coordinate", c_coordinates),
        C("R05", "restaurants", "consistency", "error", "Closed places are not recommendable",
          "Check apply_recommendability", c_closed_recommendable),
        C("R06", "restaurants", "consistency", "error", "is_recommendable and exclusion_reason agree; >= 5 ratings",
          "Check apply_recommendability", c_recommendable_rules),
        C("R07", "restaurants", "validity", "error", "location_id and cuisine_id are known IDs",
          "Fix the manual CSVs or the taxonomy", c_unknown_ids),
        C("R08", "restaurants", "validity", "error", "JSON columns parse",
          "Fix parse_structure for that column", c_json_fields),
        # restaurants: review
        C("R09", "restaurants", "uniqueness", "warning", f"No duplicate listing (same name within {DUPLICATE_RADIUS_M} m)",
          "Keep the listing with ratings; mark the other not recommendable (duplicate)", c_duplicate_listing),
        C("R10", "restaurants", "coverage", "warning", "Recommendable places have an area",
          "Add them to location_manual.csv", c_missing_location, "recommendable"),
        C("R11", "restaurants", "coverage", "warning", "Recommendable places have a cuisine",
          "Add them to cuisine_manual.csv", c_missing_cuisine, "recommendable"),
        C("R12", "restaurants", "consistency", "warning", "Google category agrees with the cuisine",
          "Check the name rule that overrode the category; add to cuisine_manual.csv if wrong",
          c_category_cuisine),
        C("R13", "restaurants", "consistency", "warning", "City text agrees with the resolved area",
          "Check the place on the map; fix location_manual.csv or city_corrections.csv", c_city_conflict),
        C("R14", "restaurants", "plausibility", "warning", "City is in New Cairo",
          "Look up the address; add a city_corrections.csv row", c_city_outside),
        C("R15", "restaurants", "plausibility", "warning", "Coordinates are not a shared fallback point",
          "Area comes from text or manual rows; do not use these coordinates for distance", c_fallback_point),
        C("R16", "restaurants", "validity", "warning", "Phone is a valid Egyptian mobile or landline",
          "Hotlines: show the 5-digit number (e.g. 19066), not the +20 form; other bad numbers: hide",
          c_phone),
        C("R17", "restaurants", "validity", "warning", "Price format E£min–max or E£n+",
          "Parse into price_min / price_max if prices are used", c_price),
        # restaurants: cosmetic
        C("R18", "restaurants", "uniqueness", "info", "Same name in several places (branches)",
          "Expected; the chatbot asks which branch", c_branches),
        C("R19", "restaurants", "validity", "info", "Title formatting (mixed scripts, separators, branch in name)",
          "Keep title raw; derive a display name if needed", c_title_format),
        C("R20", "restaurants", "validity", "info", "Raw city spelling is common (>= 5 uses)",
          "Use location_id for areas, not city", c_city_spelling),
        C("R21", "restaurants", "validity", "info", "Neighborhood and postal code are real values",
          "Do not show neighborhood or postal_code to users", c_junk_address),
        # reviews
        C("V01", "reviews", "consistency", "error", "Every review belongs to a stored restaurant",
          "Check the foreign-key load order", c_review_orphans, "reviews"),
        C("V02", "reviews", "validity", "error", "Stars 1-5 and weak_label follows the star rule",
          "Check weak_label_from_stars", c_review_rating, "reviews"),
        C("V03", "reviews", "consistency", "error", "has_text matches the text",
          "Check clean_value / has_text in load_reviews", c_review_text_flag, "reviews"),
        C("V04", "reviews", "plausibility", "error", f"Dates readable, {FIRST_REVIEW_YEAR} to today",
          "Check the source date format", c_review_dates, "reviews"),
        C("V05", "reviews", "plausibility", "error", "Stored reviews <= Google rating count",
          "Check for duplicated reviews or a wrong place_id", c_review_count_vs_google),
        C("V06", "reviews", "uniqueness", "warning", "No repeated text (4+ words) within one restaurant",
          "Keep one copy for sentiment statistics (is_duplicate)", c_duplicate_text, "reviews"),
        C("V07", "reviews", "validity", "info", "No HTML in text",
          "Chatbot replaces <br> with a line break; text_raw stays as collected", c_html, "reviews"),
        C("V08", "reviews", "validity", "info", "Language detected for written reviews",
          "Expected for emoji-only or very short text", c_language, "reviews"),
        # labels and predictions
        C("P01", "sentiment_predictions", "consistency", "error", "Prediction joins its review on review_id and place_id; valid label",
          "Check load_predictions", c_prediction_match, "predictions"),
        C("P02", "review_labels", "consistency", "warning", "Text labels only on written reviews",
          "Check the label source file", c_label_text, "labels"),
        C("P03", "sentiment_predictions", "coverage", "info", "Usable written reviews have a prediction",
          "Ask the sentiment module to score them", c_prediction_coverage, "written reviews"),
        C("P04", "restaurants", "coverage", "info", "Recommendable places have >= 3 trusted reviews",
          "Expected: ranking falls back to the rating", c_sentiment_coverage, "recommendable"),
    ]


COMPLETENESS_FIELDS = {
    "shown to users": ("title", "total_score", "reviews_count", "url", "address", "phone",
                       "price", "opening_hours_json", "website", "menu"),
    "used for matching": ("location_id", "cuisine_id", "latitude", "category_name"),
    "raw address parts": ("city", "street", "neighborhood", "postal_code", "plus_code"),
}


# --------------------------------------------------------------------------
# Run and report
# --------------------------------------------------------------------------

def run(db_path: Path) -> tuple[list[Check], Context]:
    if not db_path.exists():
        raise SystemExit(f"Database not found: {db_path}. Build it first.")
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as db:
        ctx = Context(db)
        result = checks()
        for check in result:
            check.issues = check.run(ctx)
    return result, ctx


def write_issues(result: list[Check], path: Path) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["check_id", "severity", "table", "key", "restaurant", "detail", "fix"])
        for check in result:
            for issue in check.issues:
                writer.writerow([check.check_id, check.severity, check.table, issue.key,
                                 issue.name, issue.detail, check.fix])


def _md(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def report(result: list[Check], ctx: Context, examples: int = 5) -> str:
    rest = ctx.restaurants
    lines = ["# Data quality report", "",
             f"Database: {ctx.counts['restaurants']} restaurants ({ctx.counts['recommendable']} recommendable), "
             f"{ctx.counts['reviews']:,} reviews ({ctx.counts['written reviews']:,} written), "
             f"{ctx.counts['predictions']:,} predictions, {ctx.counts['labels']} labels.", ""]
    by_sev = Counter((c.severity, c.passed) for c in result)
    lines += ["| Severity | Checks | Passed | Failed |", "|---|---:|---:|---:|"]
    for sev in ("error", "warning", "info"):
        p, f = by_sev[(sev, True)], by_sev[(sev, False)]
        lines.append(f"| {sev} | {p + f} | {p} | {f} |")
    lines += ["", "Error = breaks the chatbot or a team rule (must be 0). "
              "Warning = doubtful information could reach a user. Info = cosmetic or expected.", "",
              "## Checks", "",
              "| ID | Dimension | Severity | Check | Rows | Result | Fix |", "|---|---|---|---|---:|---|---|"]
    for c in result:
        total = ctx.counts.get(c.population, len(rest))
        share = f"{len(c.issues)} / {total:,}"
        mark = "pass" if c.passed else ("**FAIL**" if c.severity == "error" else "review")
        lines.append(f"| {c.check_id} | {c.dimension} | {c.severity} | {_md(c.title)} | {share} | {mark} | {_md(c.fix)} |")

    lines += ["", "## Field completeness (restaurants)", "",
              "| Group | Field | Filled | Recommendable filled |", "|---|---|---:|---:|"]
    recs = [r for r in rest if r["is_recommendable"]]
    for group, fields in COMPLETENESS_FIELDS.items():
        for f in fields:
            filled = sum(1 for r in rest if r[f] not in (None, ""))
            rfilled = sum(1 for r in recs if r[f] not in (None, ""))
            lines.append(f"| {group} | `{f}` | {filled / len(rest):.0%} | {rfilled / len(recs):.0%} |")

    lines += ["", "## Examples of failed checks", "",
              f"Up to {examples} rows per check; all rows are in `data/quality_issues.csv`.", ""]
    for c in result:
        if c.passed:
            continue
        lines += [f"### {c.check_id} {c.title} ({len(c.issues)})", ""]
        for i in c.issues[:examples]:
            name = f"{_md(i.name)}: " if i.name else ""
            lines.append(f"- {name}{_md(i.detail)} (`{i.key}`)")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Check the quality of revifood.db")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--issues", type=Path, default=DEFAULT_ISSUES)
    parser.add_argument("--strict", action="store_true", help="also fail on warnings")
    args = parser.parse_args(argv)

    result, ctx = run(args.db)
    args.report.write_text(report(result, ctx), encoding="utf-8")
    write_issues(result, args.issues)

    width = max(len(c.title) for c in result)
    for c in result:
        status = "ok  " if c.passed else ("FAIL" if c.severity == "error" else c.severity[:4])
        print(f"{status} {c.check_id} {c.title.ljust(width)} {len(c.issues):>5}")
    errors = [c for c in result if c.severity == "error" and not c.passed]
    warnings = [c for c in result if c.severity == "warning" and not c.passed]
    print(f"\n{len(errors)} error checks failed, {len(warnings)} warning checks to review.")
    print(f"Report: {args.report}\nIssues: {args.issues}")
    if errors:
        return 1
    if args.strict and warnings:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
