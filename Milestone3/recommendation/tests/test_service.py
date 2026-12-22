"""Tests for the six recommendation functions on a small synthetic database.

Run from the repository root:

    py -m unittest discover -s Milestone3/recommendation/tests -t . -v
"""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from Milestone3.contracts import (
    ErrorCode,
    InvalidInputError,
    NotFoundError,
    RecommendationService,
    ResponseStatus,
    SentimentLabel,
    UnsupportedIdentifierError,
)
from Milestone3.recommendation.database import build_database as bd
from Milestone3.recommendation.database import cuisines
from Milestone3.recommendation.ranking import RankingConfig
from Milestone3.recommendation.service import (
    SQLiteRecommendationService,
    levenshtein,
    normalize_name,
    typo_distance,
)

# place_id, title, location_id, cuisine_id, is_fast_food, rating, count, recommendable
PLACES = [
    ("P1", "Pizza Palace", "fifth_settlement", "pizza", 0, 4.6, 900, 1),
    ("P2", "Papa John's Pizza", "fifth_settlement", "pizza", 1, 4.0, 500, 1),
    ("P3", "Papa Johns Pizza", "al_rehab", "pizza", 1, 3.8, 300, 1),
    ("P4", "McDonald's - ماكدونالدز", "fifth_settlement", "burgers", 1, 4.2, 2000, 1),
    ("P5", "Tiny Pizza", "fifth_settlement", "pizza", 0, 5.0, 3, 0),      # too few ratings
    ("P6", "Lost Pizza", None, "pizza", 0, 4.9, 800, 1),                  # unresolved location
    ("P7", "Koshary Ali - كشري علي", "first_settlement", "egyptian", 0, 4.4, 400, 1),
]


def make_db(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db:
        db.executescript(bd.SCHEMA_PATH.read_text(encoding="utf-8"))
        db.execute("INSERT INTO source_files (source_key, path, sha256, rows_read, rows_inserted,"
                   " rows_skipped) VALUES ('test', 'test', '', 0, 0, 0),"
                   " ('labels_text_relabel', 'test', '', 0, 0, 0)")
        for i, (cid, display, categories) in enumerate(cuisines.TAXONOMY, start=1):
            db.execute("INSERT INTO cuisines VALUES (?, ?, ?, ?, ?)",
                       (cid, display, cuisines.ARABIC_NAMES.get(cid), str(list(categories)).replace("'", '"'), i))
        for pid, title, loc, cid, ff, rating, count, rec in PLACES:
            db.execute(
                "INSERT INTO restaurants (place_id, title, category_name, categories_json, latitude,"
                " longitude, total_score, reviews_count, one_star, two_star, three_star, four_star,"
                " five_star, phone, url, permanently_closed, temporarily_closed, opening_hours_json,"
                " popular_times_json, source_area, source_file, is_recommendable, exclusion_reason,"
                " location_id, cuisine_id, is_fast_food, city, city_clean)"
                " VALUES (?, ?, 'Pizza restaurant', '[\"Pizza restaurant\"]', 30.0, 31.4, ?, ?,"
                " 1, 1, 2, 3, 10, NULL, 'https://maps.example', 0, 0,"
                " '[{\"day\": \"Monday\", \"hours\": \"12 PM to 1 AM\"}]',"
                " '{\"Mo\": [{\"hour\": 12, \"occupancy_percent\": 40}]}', 'Fifth Settlement', 'test',"
                " ?, ?, ?, ?, ?, 'New Cairo 1', ?)",
                (pid, title, rating, count, rec, None if rec else "too_few_ratings", loc, cid, ff,
                 "Fifth Settlement" if pid == "P1" else None))
        reviews = [  # review_id, place, stars, text, date
            ("V1", "P2", 5, "Great pizza", "2026-01-01"),
            ("V2", "P2", 4, "Good", "2026-03-01"),
            ("V3", "P2", 3, None, "2026-04-01"),
            ("V4", "P2", 1, "Cold", "2026-02-01"),
        ] + [(f"N{i}", "P1", 1, "Bad", "2026-01-01") for i in range(6)]
        for rid, pid, stars, text, date in reviews:
            db.execute("INSERT INTO reviews (review_id, place_id, original_rating, weak_label,"
                       " published_at, has_text, text_raw, language, split, source_file, data_source)"
                       " VALUES (?, ?, ?, ?, ?, ?, ?, 'en', 'train', 'test', 'test')",
                       (rid, pid, stars, bd.weak_label_from_stars(stars), date, int(text is not None), text))
        db.execute("INSERT INTO review_labels VALUES ('V2', 'neutral', 'human', 'labels_text_relabel', NULL, NULL)")
        predictions = [("V1", "P2", "positive", 0), ("V2", "P2", "positive", 0),
                       ("V4", "P2", "negative", 1)] + [(f"N{i}", "P1", "negative", 0) for i in range(6)]
        for rid, pid, label, unc in predictions:
            db.execute("INSERT INTO sentiment_predictions (review_id, place_id, sentiment_label,"
                       " confidence, is_uncertain, model_version, imported_at)"
                       " VALUES (?, ?, ?, 0.99, ?, 'v1', '2026-12-16T00:00:00Z')", (rid, pid, label, unc))
        db.commit()


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmp.name) / "test.db"
        make_db(cls.db_path)
        cls.s = SQLiteRecommendationService(cls.db_path)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def ids(self, response):
        return [i.restaurant.place_id for i in response.items]

    # -- protocol ---------------------------------------------------------
    def test_satisfies_the_shared_protocol(self):
        self.assertIsInstance(self.s, RecommendationService)

    # -- recommend_restaurants ------------------------------------------------
    def test_only_recommendable_in_the_location(self):
        r = self.s.recommend_restaurants("fifth_settlement", "pizza")
        self.assertEqual(r.status, ResponseStatus.SUCCESS)
        self.assertNotIn("P5", self.ids(r))   # not recommendable
        self.assertNotIn("P6", self.ids(r))   # unresolved location never matches
        self.assertNotIn("P3", self.ids(r))   # other location
        self.assertEqual([i.rank for i in r.items], list(range(1, len(r.items) + 1)))

    def test_negative_sentiment_lowers_rank(self):
        # P1 has the better rating, but six trusted negative reviews.
        self.assertEqual(self.ids(self.s.recommend_restaurants("fifth_settlement", "pizza")), ["P2", "P1"])
        bayes = SQLiteRecommendationService(self.db_path, RankingConfig(method="bayesian"))
        self.assertEqual(self.ids(bayes.recommend_restaurants("fifth_settlement", "pizza")), ["P1", "P2"])

    def test_fast_food_includes_every_fast_food_place(self):
        r = self.s.recommend_restaurants("fifth_settlement", "fast_food")
        self.assertEqual(set(self.ids(r)), {"P2", "P4"})
        burgers = self.s.recommend_restaurants("fifth_settlement", "burgers")
        self.assertEqual(self.ids(burgers), ["P4"])   # McDonald's keeps its real cuisine

    def test_top_k_limits(self):
        r = self.s.recommend_restaurants("fifth_settlement", top_k=1)
        self.assertEqual(len(r.items), 1)
        self.assertEqual(r.request.top_k, 1)

    def test_valid_filter_without_match_is_empty_success(self):
        r = self.s.recommend_restaurants("al_rehab", "sushi_japanese")
        self.assertEqual((r.status, r.items, r.error), (ResponseStatus.SUCCESS, (), None))

    def test_invalid_top_k(self):
        for k in (0, -1, "5", True, 2.5):
            with self.subTest(k=k):
                r = self.s.recommend_restaurants("fifth_settlement", top_k=k)
                self.assertEqual(r.status, ResponseStatus.INVALID_INPUT)
                self.assertEqual(r.error.code, ErrorCode.INVALID_INPUT)

    def test_unsupported_ids(self):
        r = self.s.recommend_restaurants("New Cairo")
        self.assertEqual((r.status, r.error.code), (ResponseStatus.UNSUPPORTED, ErrorCode.UNSUPPORTED_LOCATION))
        r = self.s.recommend_restaurants("fifth_settlement", "Pizza")   # display name, not an id
        self.assertEqual((r.status, r.error.code), (ResponseStatus.UNSUPPORTED, ErrorCode.UNSUPPORTED_CUISINE))

    def test_missing_database_never_raises(self):
        broken = SQLiteRecommendationService(Path(self.tmp.name) / "missing.db")
        r = broken.recommend_restaurants("fifth_settlement")
        self.assertEqual(r.status, ResponseStatus.INTERNAL_ERROR)

    # -- get_restaurant_details ---------------------------------------------
    def test_details(self):
        r = self.s.get_restaurant_details("P1")
        self.assertEqual((r.title, r.location_id, r.cuisine_id), ("Pizza Palace", "fifth_settlement", "pizza"))
        self.assertEqual(r.city, "Fifth Settlement")      # hand correction wins
        self.assertIsNone(r.phone)                        # missing stays None
        self.assertEqual(r.opening_hours[0].day, "Monday")
        self.assertEqual(r.popular_times_histogram["Mo"][0].occupancy_percent, 40)
        self.assertEqual(r.reviews_distribution.five_star, 10)
        self.assertEqual(r.location.latitude, 30.0)

    def test_not_recommendable_place_still_has_details(self):
        self.assertEqual(self.s.get_restaurant_details("P5").title, "Tiny Pizza")

    def test_unknown_place_raises(self):
        with self.assertRaises(NotFoundError) as ctx:
            self.s.get_restaurant_details("nope")
        self.assertEqual(ctx.exception.detail.code, ErrorCode.PLACE_NOT_FOUND)

    # -- get_restaurant_reviews ---------------------------------------------
    def test_reviews_text_first_newest_first(self):
        reviews = self.s.get_restaurant_reviews("P2")
        self.assertEqual([r.review_id for r in reviews], ["V2", "V4", "V1", "V3"])

    def test_reviews_carry_labels_separately(self):
        v2 = {r.review_id: r for r in self.s.get_restaurant_reviews("P2")}["V2"]
        self.assertEqual(v2.original_rating, 4)
        self.assertEqual(v2.weak_label, SentimentLabel.POSITIVE)
        self.assertEqual(v2.human_label, SentimentLabel.NEUTRAL)
        self.assertEqual(v2.predicted_sentiment.label, SentimentLabel.POSITIVE)
        self.assertFalse(v2.predicted_sentiment.uncertain)
        v3 = {r.review_id: r for r in self.s.get_restaurant_reviews("P2")}["V3"]
        self.assertIsNone(v3.predicted_sentiment)

    def test_reviews_limit(self):
        self.assertEqual(len(self.s.get_restaurant_reviews("P2", 2)), 2)
        self.assertEqual(self.s.get_restaurant_reviews("P2", 0), ())
        with self.assertRaises(InvalidInputError):
            self.s.get_restaurant_reviews("P2", -1)

    def test_known_place_without_reviews(self):
        self.assertEqual(self.s.get_restaurant_reviews("P7"), ())

    def test_reviews_unknown_place_raises(self):
        with self.assertRaises(NotFoundError):
            self.s.get_restaurant_reviews("nope")

    # -- get_supported_locations / cuisines ---------------------------------
    def test_locations(self):
        self.assertEqual([o.location_id for o in self.s.get_supported_locations()],
                         ["fifth_settlement", "first_settlement", "al_rehab"])

    def test_cuisines_only_where_present(self):
        fifth = [c.cuisine_id for c in self.s.get_supported_cuisines("fifth_settlement")]
        self.assertEqual(fifth, ["pizza", "burgers", "fast_food"])   # taxonomy order
        self.assertEqual([c.cuisine_id for c in self.s.get_supported_cuisines("first_settlement")], ["egyptian"])
        everywhere = {c.cuisine_id for c in self.s.get_supported_cuisines()}
        self.assertEqual(everywhere, {"pizza", "burgers", "fast_food", "egyptian"})

    def test_cuisines_unsupported_location(self):
        with self.assertRaises(UnsupportedIdentifierError):
            self.s.get_supported_cuisines("Rehab")

    # -- search_restaurants -------------------------------------------------
    def test_search_finds_all_branches(self):
        found = self.s.search_restaurants("papa john")
        self.assertEqual({r.place_id for r in found}, {"P2", "P3"})
        self.assertEqual(found, self.s.search_restaurants("PAPA JOHN'S"))

    def test_search_arabic_and_location(self):
        self.assertEqual([r.place_id for r in self.s.search_restaurants("ماكدونالدز")], ["P4"])
        self.assertEqual([r.place_id for r in self.s.search_restaurants("كشرى")], ["P7"])  # ى = ي
        self.assertEqual([r.place_id for r in self.s.search_restaurants("papa", "al_rehab")], ["P3"])

    def test_search_includes_not_recommendable_and_unresolved(self):
        self.assertEqual({r.place_id for r in self.s.search_restaurants("pizza")},
                         {"P1", "P2", "P3", "P5", "P6"})

    def test_search_no_match_and_bad_input(self):
        self.assertEqual(self.s.search_restaurants("sushi"), ())
        with self.assertRaises(InvalidInputError):
            self.s.search_restaurants("  ")
        with self.assertRaises(UnsupportedIdentifierError):
            self.s.search_restaurants("pizza", "Mars")

    def test_levenshtein(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("", "abc"), 3)

    def test_typo_distance(self):
        self.assertEqual(typo_distance("macdonals", "mcdonalds rehab city"), 2)
        self.assertEqual(typo_distance("shakur", "shakour grill"), 1)
        self.assertEqual(typo_distance("shajarat aldor", "shajarat al durr"), 2)
        self.assertIsNone(typo_distance("kfd", "kfc"))  # too short to guess
        self.assertIsNone(typo_distance("burger", "pizza hut"))

    def test_normalize_name(self):
        self.assertEqual(normalize_name("  Café  Papa-John's "), "cafe papa johns")
        self.assertEqual(normalize_name("أحمد"), normalize_name("احمد"))

    # -- extras ---------------------------------------------------------------
    def test_sentiment_summary(self):
        s = self.s.get_sentiment_summary("P2")
        self.assertEqual((s["trusted_positive"], s["trusted_negative"], s["excluded_predictions"]), (2, 0, 1))
        self.assertFalse(s["enough_for_ranking"])
        self.assertTrue(self.s.get_sentiment_summary("P1")["enough_for_ranking"])
        self.assertIsNone(self.s.get_sentiment_summary("P7")["positive_share"])


if __name__ == "__main__":
    unittest.main()
