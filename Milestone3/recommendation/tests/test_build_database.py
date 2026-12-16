"""Tests for the recommendation database build, on small synthetic sources.

Run from the repository root:

    python -m unittest discover -s Milestone3/recommendation/tests -t . -v
"""

from __future__ import annotations

import csv
from contextlib import closing
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from Milestone3.recommendation.database import build_database as bd

PLACE_A = "ChIJ_place_A"
PLACE_B = "ChIJ_place_B"
PLACE_GAS = "ChIJ_gas_station"
PLACE_COURT = "ChIJ_food_court"
PLACE_FEW = "ChIJ_few_ratings"


def _place(place_id: str, title: str, **extra):
    base = {
        "placeId": place_id, "title": title, "categoryName": "Pizza restaurant",
        "categories": ["Pizza restaurant"], "location": {"lat": 30.0, "lng": 31.4},
        "totalScore": 4.5, "reviewsCount": 120,
        "reviewsDistribution": {"oneStar": 5, "twoStar": 5, "threeStar": 10, "fourStar": 30, "fiveStar": 70},
        "permanentlyClosed": False, "temporarilyClosed": False,
        "openingHours": [{"day": "Monday", "hours": "12 PM to 1 AM"}],
        "popularTimesHistogram": {"Mo": [{"hour": 12, "occupancyPercent": 40}]},
        "phone": "+20 10 0000 0000", "url": "https://maps.example/place", "city": "New Cairo 1",
    }
    base.update(extra)
    return base


def _raw_review(review_id: str, place_id: str, stars: str, text: str = "None"):
    # The raw Apify review export stores every value as text, including "None".
    return {
        "reviewId": review_id, "placeId": place_id, "stars": stars, "text": text,
        "publishedAtDate": "2026-10-01T10:00:00.000Z", "likesCount": "2",
        "reviewOrigin": "Google", "originalLanguage": "None", "textTranslated": "None",
        "responseFromOwnerText": "None", "visitedIn": "None",
        "reviewDetailedRating": "{'Food': 5, 'Service': 3}", "reviewContext": "{}",
        "name": "Private Person", "reviewerId": "12345", "reviewerUrl": "https://example/user",
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _dump(path: Path) -> str:
    """Full SQL text of a database. The connection is closed afterwards so
    Windows can delete the file during cleanup."""
    with closing(sqlite3.connect(path)) as connection:
        return "\n".join(connection.iterdump())


class BuildDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        r = self.root
        (r / "fifth-settlement-discovery.json").write_text(json.dumps([
            _place(PLACE_A, "Pizza A"),
            _place(PLACE_A, "Pizza A duplicate"),                 # duplicate place_id
        ]), encoding="utf-8")
        (r / "Rehab-discovery.json").write_text(json.dumps([
            _place(PLACE_B, "Grill B", totalScore=None, reviewsCount=None,
                   reviewsDistribution=None, phone=None),          # missing rating data
            _place(PLACE_GAS, "Fuel Stop", categoryName="Gas station"),       # not a restaurant
            _place(PLACE_COURT, "Big Food Court", categoryName="Food court"),
            _place(PLACE_FEW, "New Spot", reviewsCount=3),
        ]), encoding="utf-8")
        (r / "Reviews fifth settlment.json").write_text(json.dumps([
            _raw_review("R1", PLACE_A, "5", "Great pizza"),
            _raw_review("R2", PLACE_A, "3"),                      # rating only
            _raw_review("R9", "ChIJ_unknown", "4", "Orphan"),    # restaurant not known
        ]), encoding="utf-8")
        (r / "Rehab_first settlment review.json").write_text(json.dumps([
            _raw_review("R3", PLACE_B, "1", "Cold food"),
            _raw_review("G1", PLACE_GAS, "5", "Quick fuel"),      # review of a removed place
            _raw_review("C1", PLACE_COURT, "4", "Many choices"),
        ]), encoding="utf-8")
        _write_csv(r / "Milestone3" / "recommendation" / "data" / "city_corrections.csv", [
            {"place_id": PLACE_A, "title": "Pizza A", "city_clean": "Fifth Settlement"},
            {"place_id": PLACE_B, "title": "Grill B", "city_clean": "  "},
            {"place_id": "ChIJ_not_in_db", "title": "?", "city_clean": "Rehab"},
        ])
        _write_csv(r / "enrichment_cleaned.csv", [
            {"review_id": "R1", "place_id": PLACE_A, "stars": "1", "text_raw": "Should not overwrite",
             "published_at": "", "original_language": "en", "detected_language": "en",
             "text_clean": "x", "text_final": "x", "usable": "True", "is_exact_duplicate": "False"},
            {"review_id": "E1", "place_id": PLACE_B, "stars": "2", "text_raw": "Slow service",
             "published_at": "2026-12-01", "original_language": "en", "detected_language": "en",
             "text_clean": "slow service", "text_final": "slow service", "usable": "True",
             "is_exact_duplicate": "False"},
        ])
        _write_csv(r / "Milestone1" / "reviews_clean Yas.csv", [
            {"reviewId": "R1", "text_clean": "great pizza", "text_final": "great pizza",
             "language": "en", "usable": "True", "split": "train", "is_duplicate": "False"},
            {"reviewId": "R3", "text_clean": "cold food", "text_final": "cold food",
             "language": "none", "usable": "True", "split": "test", "is_duplicate": "False"},
        ])
        _write_csv(r / "Milestone3" / "data" / "reviews_clean_relabeled.csv", [
            {"reviewId": "R3", "relabeled": "True", "label_text": "negative",
             "label_confidence": "sure", "label_notes": ""},
            {"reviewId": "R1", "relabeled": "False", "label_text": "", "label_confidence": "",
             "label_notes": ""},
        ])
        _write_csv(r / "Milestone3" / "recommendation" / "data" / "location_manual.csv", [
            {"place_id": PLACE_B, "title": "Grill B", "location_manual": "al_rehab", "note": "team decision"},
            {"place_id": PLACE_COURT, "title": "Big Food Court", "location_manual": "rehab", "note": "typo"},
            {"place_id": PLACE_FEW, "title": "New Spot", "location_manual": "", "note": "undecided"},
            {"place_id": "ChIJ_not_in_db", "title": "?", "location_manual": "al_rehab", "note": ""},
        ])
        _write_csv(r / "Milestone3" / "recommendation" / "data" / "cuisine_manual.csv", [
            {"place_id": PLACE_B, "title": "Grill B", "cuisine_manual": "grills"},
            {"place_id": PLACE_FEW, "title": "New Spot", "cuisine_manual": "Grills & BBQ"},  # display name, invalid
        ])
        _write_csv(r / "Milestone3" / "sentiment" / "sentiment_predictions.csv", [
            {"review_id": "R1", "place_id": PLACE_A, "sentiment_label": "positive",
             "confidence": "0.99", "is_uncertain": "0", "model_version": "v1"},
            {"review_id": "R3", "place_id": PLACE_B, "sentiment_label": "negative",
             "confidence": "0.80", "is_uncertain": "1", "model_version": "v1"},
            {"review_id": "E1", "place_id": PLACE_A, "sentiment_label": "negative",   # wrong place
             "confidence": "0.99", "is_uncertain": "0", "model_version": "v1"},
            {"review_id": "G1", "place_id": PLACE_GAS, "sentiment_label": "positive",  # removed place
             "confidence": "0.99", "is_uncertain": "0", "model_version": "v1"},
            {"review_id": "C1", "place_id": PLACE_COURT, "sentiment_label": "mixed",   # unknown label
             "confidence": "0.99", "is_uncertain": "0", "model_version": "v1"},
            {"review_id": "R1", "place_id": PLACE_A, "sentiment_label": "negative",    # duplicate
             "confidence": "0.99", "is_uncertain": "0", "model_version": "v1"},
        ])
        self.db_path = r / "out" / "test.db"
        self.result = bd.build_database(r, self.db_path, verbose=False)
        self.db = sqlite3.connect(self.db_path)

    def tearDown(self) -> None:
        self.db.close()
        self.tmp.cleanup()

    def one(self, sql, *params):
        return self.db.execute(sql, params).fetchone()

    def test_restaurants_deduplicated_and_area_kept(self):
        self.assertEqual(self.one("SELECT COUNT(*) FROM restaurants")[0], 4)
        self.assertEqual(self.one("SELECT title, source_area FROM restaurants WHERE place_id=?", PLACE_A),
                         ("Pizza A", "Fifth Settlement"))
        self.assertEqual(self.one("SELECT source_area FROM restaurants WHERE place_id=?", PLACE_B)[0],
                         "Rehab/First Settlement")

    def test_locations_and_cuisines_filled(self):
        rows = dict(self.db.execute("SELECT place_id, location_id FROM restaurants"))
        self.assertEqual(rows[PLACE_A], "fifth_settlement")   # Fifth Settlement search, no other text
        self.assertIsNone(rows[PLACE_COURT])                   # combined label alone places nothing
        self.assertEqual(self.one("SELECT location_evidence FROM restaurants WHERE place_id=?", PLACE_A)[0],
                         "search_area")
        # synthetic places are "Pizza restaurant" unless said otherwise
        self.assertEqual(self.one("SELECT cuisine_id, cuisine_evidence FROM restaurants WHERE place_id=?",
                                  PLACE_A), ("pizza", "category"))
        self.assertEqual(self.one("SELECT COUNT(*) FROM cuisines")[0], 19)
        self.assertEqual(self.one("SELECT is_fast_food FROM restaurants WHERE place_id=?", PLACE_A)[0], 0)

    def test_missing_values_are_null(self):
        row = self.one("SELECT total_score, reviews_count, one_star, phone FROM restaurants"
                       " WHERE place_id=?", PLACE_B)
        self.assertEqual(row, (None, None, None, None))

    def test_existing_review_is_never_overwritten(self):
        row = self.one("SELECT text_raw, original_rating, data_source FROM reviews WHERE review_id='R1'")
        self.assertEqual(row, ("Great pizza", 5, "milestone1_collection"))
        self.assertEqual(self.result["sources"]["reviews_enrichment_cleaned"], (2, 1, 1))

    def test_orphan_review_skipped(self):
        self.assertIsNone(self.one("SELECT 1 FROM reviews WHERE review_id='R9'"))
        self.assertEqual(self.one("SELECT COUNT(*) FROM reviews")[0], 5)

    def test_not_a_restaurant_removed_with_its_reviews(self):
        self.assertIsNone(self.one("SELECT 1 FROM restaurants WHERE place_id=?", PLACE_GAS))
        self.assertIsNone(self.one("SELECT 1 FROM reviews WHERE review_id='G1'"))
        self.assertEqual(self.result["summary"]["restaurants_removed_not_a_restaurant"], 1)

    def test_recommendability_rules(self):
        rows = dict(self.db.execute(
            "SELECT place_id, exclusion_reason FROM restaurants WHERE is_recommendable = 0"))
        self.assertEqual(rows, {PLACE_B: "no_google_rating", PLACE_COURT: "food_court",
                                PLACE_FEW: "too_few_ratings"})
        self.assertEqual(self.one("SELECT is_recommendable, exclusion_reason FROM restaurants"
                                  " WHERE place_id=?", PLACE_A), (1, None))

    def test_not_recommendable_place_keeps_its_reviews(self):
        self.assertEqual(self.one("SELECT place_id FROM reviews WHERE review_id='C1'")[0], PLACE_COURT)

    def test_manual_locations(self):
        rows = {pid: (loc, ev) for pid, loc, ev in self.db.execute(
            "SELECT place_id, location_id, location_evidence FROM restaurants")}
        self.assertEqual(rows[PLACE_B], ("al_rehab", "manual"))
        self.assertEqual(rows[PLACE_COURT], (None, "too_few_nearby_restaurants"))  # invalid value ignored
        self.assertEqual(rows[PLACE_FEW][1], "too_few_nearby_restaurants")       # blank cell ignored
        self.assertEqual(self.result["sources"]["location_manual"], (4, 1, 3))

    def test_manual_cuisines(self):
        self.assertEqual(self.one("SELECT cuisine_id, cuisine_evidence FROM restaurants WHERE place_id=?",
                                  PLACE_B), ("grills", "manual"))
        self.assertEqual(self.one("SELECT cuisine_evidence FROM restaurants WHERE place_id=?", PLACE_FEW)[0],
                         "category")                                   # invalid value ignored
        self.assertEqual(self.result["sources"]["cuisine_manual"], (2, 1, 1))

    def test_city_corrections_go_to_city_clean_only(self):
        rows = dict(self.db.execute("SELECT place_id, city_clean FROM restaurants"))
        self.assertEqual(rows[PLACE_A], "Fifth Settlement")
        self.assertIsNone(rows[PLACE_B])                      # blank cell = not corrected
        self.assertEqual(self.result["sources"]["city_corrections"], (3, 1, 2))
        # the raw city is never changed by a correction
        self.assertEqual(self.one("SELECT city FROM restaurants WHERE place_id=?", PLACE_A)[0], "New Cairo 1")

    def test_reviews_point_to_their_restaurant(self):
        self.assertEqual(self.one("SELECT place_id FROM reviews WHERE review_id='E1'")[0], PLACE_B)
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_rating_only_review_kept_without_text(self):
        self.assertEqual(self.one("SELECT has_text, text_raw, weak_label FROM reviews WHERE review_id='R2'"),
                         (0, None, "neutral"))

    def test_weak_label_from_stars(self):
        labels = dict(self.db.execute("SELECT review_id, weak_label FROM reviews"))
        self.assertEqual(labels, {"R1": "positive", "R2": "neutral", "R3": "negative",
                                  "E1": "negative", "C1": "positive"})

    def test_processed_text_attached(self):
        self.assertEqual(self.one("SELECT text_final, split, processed_from FROM reviews WHERE review_id='R3'"),
                         ("cold food", "test", "milestone1_reviews_clean"))
        self.assertEqual(self.one("SELECT split, processed_from FROM reviews WHERE review_id='E1'"),
                         (None, "reviews_enrichment_cleaned"))

    def test_language_tag_none_is_kept(self):
        # "none" is a real pipeline tag (no language), not a missing value
        self.assertEqual(self.one("SELECT language FROM reviews WHERE review_id='R3'")[0], "none")

    def test_labels_keep_their_type(self):
        rows = self.db.execute("SELECT review_id, label, label_type FROM review_labels").fetchall()
        self.assertEqual(rows, [("R3", "negative", "human")])

    def test_no_reviewer_identity_stored(self):
        columns = {c[1] for c in self.db.execute("PRAGMA table_info(reviews)")}
        self.assertFalse({"name", "reviewer_id", "reviewer_url"} & columns)

    def test_raw_structures_parsed(self):
        self.assertEqual(json.loads(self.one("SELECT detailed_rating_json FROM reviews WHERE review_id='R1'")[0]),
                         {"Food": 5, "Service": 3})

    def test_optional_sources_missing_is_a_warning(self):
        self.assertTrue(any("final_development.csv" in w for w in self.result["warnings"]))

    def test_predictions_imported_by_review_and_place(self):
        rows = self.db.execute("SELECT review_id, place_id, sentiment_label, is_uncertain,"
                               " model_version FROM sentiment_predictions ORDER BY review_id").fetchall()
        self.assertEqual(rows, [("R1", PLACE_A, "positive", 0, "v1"),
                                ("R3", PLACE_B, "negative", 1, "v1")])
        read, inserted, skipped = self.result["sources"]["sentiment_predictions_v1"]
        self.assertEqual((read, inserted, skipped), (6, 2, 4))

    def test_prediction_never_changes_stars_or_weak_label(self):
        self.assertEqual(self.one("SELECT original_rating, weak_label FROM reviews WHERE review_id = 'R3'"),
                         (1, "negative"))

    def test_restaurant_sentiment_counts_trusted_only(self):
        self.assertEqual(self.one("SELECT trusted_positive, trusted_negative, trusted_reviews,"
                                  " excluded_predictions FROM restaurant_sentiment WHERE place_id = ?",
                                  PLACE_A), (1, 0, 1, 0))
        self.assertEqual(self.one("SELECT trusted_reviews, excluded_predictions FROM restaurant_sentiment"
                                  " WHERE place_id = ?", PLACE_B), (0, 1))

    def test_rebuild_is_identical(self):
        second = self.root / "out" / "second.db"
        bd.build_database(self.root, second, verbose=False)
        self.assertEqual(_dump(self.db_path), _dump(second))

    def test_required_source_missing_fails(self):
        (self.root / "Rehab-discovery.json").unlink()
        with self.assertRaises(FileNotFoundError):
            bd.build_database(self.root, self.root / "out" / "fail.db", verbose=False)
        self.assertTrue(self.db_path.exists())  # the previous database is left untouched


if __name__ == "__main__":
    unittest.main()
