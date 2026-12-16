"""Tests for the ranking formulas (pure functions, no database)."""

from __future__ import annotations

import unittest

from Milestone3.recommendation import ranking as K


def cand(pid, rating, count, pos=0, neg=0, title=None):
    return K.Candidate(pid, title or pid, rating, count, pos, neg)


class RankingTests(unittest.TestCase):
    def test_prior_rating_is_a_quantile(self):
        self.assertEqual(K.prior_rating([5.0, 4.0, 3.0, 4.5], 0.25), 4.0)
        self.assertEqual(K.prior_rating([], 0.25), 0.0)

    def test_few_ratings_do_not_beat_many(self):
        few, many = cand("few", 5.0, 4), cand("many", 4.6, 2000)
        order = [s.candidate.place_id for s in K.rank([few, many], 4.0)]
        self.assertEqual(order, ["many", "few"])

    def test_raw_method_uses_google_rating(self):
        few, many = cand("few", 5.0, 4), cand("many", 4.6, 2000)
        order = [s.candidate.place_id for s in K.rank([few, many], 4.0, K.RankingConfig(method="raw"))]
        self.assertEqual(order, ["few", "many"])

    def test_sentiment_needs_min_trusted(self):
        c = cand("a", 4.5, 300, pos=2, neg=0)
        s = K.score(c, 4.0)
        self.assertFalse(s.used_sentiment)
        self.assertEqual(s.score, s.bayesian)       # falls back to the rating

    def test_positive_reviews_raise_negative_lower(self):
        base = K.score(cand("a", 4.5, 300), 4.0).score
        self.assertGreater(K.score(cand("a", 4.5, 300, pos=10), 4.0).score, base)
        self.assertLess(K.score(cand("a", 4.5, 300, neg=10), 4.0).score, base)

    def test_sentiment_matching_the_rating_changes_little(self):
        # Rating 4.5 (Bayesian ~4.36) implies ~84% positive; 21 of 25 positive agrees.
        s = K.score(cand("a", 4.5, 300, pos=21, neg=4), 4.0)
        self.assertTrue(s.used_sentiment)
        self.assertAlmostEqual(s.score, s.bayesian, delta=0.02)

    def test_weight_zero_is_bayesian(self):
        c = cand("a", 4.5, 300, pos=0, neg=10)
        s = K.score(c, 4.0, K.RankingConfig(sentiment_weight=0.0))
        self.assertEqual(s.score, s.bayesian)

    def test_tie_order_is_fixed(self):
        a, b, c = cand("b", 4.5, 100, title="Same"), cand("a", 4.5, 100, title="Same"), cand("c", 4.5, 200)
        order = [s.candidate.place_id for s in K.rank([a, b, c], 4.5, K.RankingConfig(method="raw"))]
        self.assertEqual(order, ["c", "a", "b"])   # more ratings, then title, then place_id

    def test_invalid_config(self):
        for kwargs in ({"method": "magic"}, {"sentiment_weight": 1.5}, {"min_trusted": 0},
                       {"prior_ratings": -1}, {"prior_quantile": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                K.RankingConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
