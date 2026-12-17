"""Acceptance scenarios T01-T32 on the real database (revifood.db).

Interface scenarios T23, T25-T27 are in ``test_ui``. Tests are skipped when the
database is missing, so read the skip count before claiming integration.
"""

from __future__ import annotations

import logging
import os
import unittest
from pathlib import Path

from Milestone3 import recommendation
from Milestone3.chatbot import ChatSession, create_application
from Milestone3.chatbot.evidence import is_trusted, review_text
from Milestone3.chatbot.responses import find_violations
from Milestone3.contracts import ResponseStatus, SentimentLabel

HERE = Path(recommendation.__file__).parent
DATABASE = Path(os.environ.get("REVIFOOD_DB") or HERE / "data" / "revifood.db")


class _Chat(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_application("real")
        cls.service = recommendation.get_service()

    def setUp(self) -> None:
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.chat = ChatSession(self.app.engine)

    def say(self, *messages: str):
        for message in messages:
            result = self.chat.send(message)
            reply = result.response.message
            self.assertEqual(find_violations(reply, result.facts), (), reply)
        return result

    def kind(self, *messages: str) -> str:
        return self.say(*messages).kind.value


@unittest.skipUnless(DATABASE.exists(), "revifood.db is not in place")
class AcceptanceTest(_Chat):
    def test_T01_known_restaurant(self) -> None:
        result = self.say("What do you think about Flippin Burger?")
        self.assertEqual(result.kind.value, "details")
        record = self.service.get_restaurant_details(result.response.restaurant.place_id)
        self.assertEqual(result.response.restaurant, record)
        self.assertIn(str(record.total_score), result.response.message)

    def test_T02_unknown_restaurant(self) -> None:
        result = self.say("إيه رأيك في مطعم أبو خالد؟")
        self.assertEqual(result.response.status, ResponseStatus.NOT_FOUND)
        self.assertIn("مش موجود في الداتا", result.response.message)
        self.assertEqual(result.kind.value, "ask_cuisine")

    def test_T03_missing_cuisine(self) -> None:
        self.assertEqual(self.kind("رشحلي مطعم في الرحاب"), "ask_cuisine")

    def test_T04_missing_area(self) -> None:
        self.assertEqual(self.kind("Recommend a good burger restaurant."), "ask_location")

    def test_T05_short_answers_fill_the_open_question(self) -> None:
        result = self.say("Recommend a restaurant.", "Burgers.", "Al Rehab.")
        request = result.response.recommendations.request
        self.assertEqual((request.location_id, request.cuisine_id), ("al_rehab", "burgers"))

    def test_T06_unknown_restaurant_to_alternatives(self) -> None:
        result = self.say("إيه رأيك في مطعم أبو خالد؟", "مشويات.", "التجمع الخامس.")
        self.assertEqual(result.kind.value, "recommendations")
        self.assertIn("أبو خالد", result.response.message)
        for profile in result.facts.profiles:
            self.assertEqual(profile.place.cuisine_id, "grills")
            self.assertEqual(profile.place.location_id, "fifth_settlement")
        self.assertTrue(result.facts.profiles[0].excerpts)

    def test_T07_no_match_offers_to_widen(self) -> None:
        result = self.say("sandwiches in first settlement")
        self.assertEqual(result.kind.value, "no_match")
        self.assertEqual(result.response.recommendations.items, ())
        self.assertIn("Widen the search", result.response.message)
        self.assertEqual(self.kind("any cuisine"), "recommendations")

    def test_T08_T09_neutral_and_uncertain_are_excluded(self) -> None:
        place = self.service.search_restaurants("Bazooka")[0]
        reviews = self.service.get_restaurant_reviews(place.place_id)
        scored = [r.predicted_sentiment for r in reviews if r.predicted_sentiment]
        trusted = [p for p in scored if is_trusted(p)]
        self.assertLess(len(trusted), len(scored))
        summary = self.say("Bazooka").facts.profile.sentiment
        self.assertEqual(summary.trusted, len(trusted))
        self.assertEqual(summary.excluded, len(scored) - len(trusted))
        self.assertEqual(summary.positive + summary.negative, summary.trusted)

    def test_T10_too_few_trusted_reviews(self) -> None:
        result = self.say("Costa Coffee")
        self.assertFalse(result.facts.profile.sentiment.enough)
        self.assertIsNone(result.facts.profile.sentiment.positive_percent)
        self.assertNotIn("%", result.response.message)
        self.assertIn("4.1", result.response.message)

    def test_T11_T12_live_models_missing_or_failing(self) -> None:
        for spec in self.app.registry.candidates("sentiment"):
            self.assertFalse(self.app.registry.is_loaded(spec.model_id))
        app = create_application("real")
        for spec in app.registry.candidates("sentiment"):
            app.registry.unregister(spec.model_id)
        chat = ChatSession(app.engine)
        self.assertEqual(
            chat.send("analyze this review: lovely food").kind.value, "analysis_unavailable"
        )
        self.assertGreater(chat.send("Flippin Burger").facts.profile.sentiment.trusted, 0)

    def test_T13_why_this_pick(self) -> None:
        result = self.say("burgers in rehab", "Why did you recommend this place?")
        profile = result.facts.profile
        scored = self.service.explain_ranking("al_rehab", "burgers")
        self.assertEqual(result.kind.value, "explanation")
        self.assertEqual(profile.place.place_id, scored[0].candidate.place_id)
        self.assertEqual(profile.rank.score, round(scored[0].score, 2))
        self.assertEqual(profile.rank.out_of, len(scored))

    def test_T14_arabic_conversation(self) -> None:
        self.say("عايز مطعم مشويات في التجمع الخامس")
        self.assertEqual(self.chat.state.current_cuisine_id, "grills")
        result = self.say("الناس بتقول إيه على أول مطعم؟")
        self.assertEqual((result.kind.value, result.language), ("reviews", "ar"))
        self.assertEqual(self.kind("لا، أنا عايز برجر مش بيتزا"), "recommendations")
        self.assertEqual(self.chat.state.current_cuisine_id, "burgers")

    def test_T15_english_conversation(self) -> None:
        self.say("Find a grilled-food restaurant in Fifth Settlement.")
        result = self.say("What are the common customer complaints about the third one?")
        self.assertEqual((result.kind.value, result.language), ("reviews", "en"))
        split = len(result.response.reviews) - result.facts.low_star
        for review in result.response.reviews[:split]:
            self.assertIs(review.predicted_sentiment.label, SentimentLabel.NEGATIVE)
            self.assertFalse(review.predicted_sentiment.uncertain)
        for review in result.response.reviews[split:]:
            self.assertIn(review.original_rating, (1, 2))

    def test_T16_only_the_changed_slot_changes(self) -> None:
        self.say("burgers in rehab", "what about pizza?")
        state = self.chat.state
        self.assertEqual((state.current_location_id, state.current_cuisine_id), ("al_rehab", "pizza"))
        self.say("and in Fifth Settlement?")
        state = self.chat.state
        self.assertEqual(
            (state.current_location_id, state.current_cuisine_id), ("fifth_settlement", "pizza")
        )

    def test_T17_ambiguous_name(self) -> None:
        result = self.say("What do you think about Papa Johns?")
        self.assertEqual(result.kind.value, "ask_which_restaurant")
        self.assertEqual(len(result.facts.restaurants), 6)
        self.assertEqual(len(set(result.facts.options)), 6)
        result = self.say("First Settlement")
        self.assertEqual(result.response.restaurant.location_id, "first_settlement")

    def test_T18_nearest_makes_no_distance_claim(self) -> None:
        result = self.say("nearest grills in fifth settlement")
        self.assertIn("no distance data", result.response.message)

    def test_T19_place_without_reviews(self) -> None:
        result = self.say("reviews of Costa Coffee")
        self.assertEqual(result.response.reviews, ())
        self.assertIn("no reviews", result.response.message)

    def test_T20_comparison(self) -> None:
        result = self.say("Compare Flippin Burger and Bazooka")
        self.assertEqual(result.kind.value, "comparison")
        for profile in result.facts.profiles:
            place_id = profile.place.place_id
            self.assertEqual(profile.place, self.service.get_restaurant_details(place_id))
            summary = self.service.get_sentiment_summary(place_id)
            self.assertEqual(profile.sentiment.positive, summary["trusted_positive"])
            self.assertEqual(profile.sentiment.negative, summary["trusted_negative"])

    def test_T21_every_cuisine_chip(self) -> None:
        catalog = self.app.engine.catalog
        for language in ("en", "ar"):
            for option in catalog.cuisines():
                self.chat = ChatSession(self.app.engine)
                label = catalog.cuisine_label(option.cuisine_id, language)
                self.assertEqual(self.kind(label), "ask_location", label)
                self.assertEqual(self.chat.state.current_cuisine_id, option.cuisine_id)

    def test_T22_every_area_chip(self) -> None:
        catalog = self.app.engine.catalog
        for language in ("en", "ar"):
            for option in catalog.locations():
                self.chat = ChatSession(self.app.engine)
                self.say(catalog.location_label(option.location_id, language))
                self.assertEqual(self.chat.state.current_location_id, option.location_id)

    def test_T24_new_conversation(self) -> None:
        self.say("burgers in rehab", "start over")
        state = self.chat.state
        self.assertEqual((state.current_location_id, state.current_cuisine_id), (None, None))
        self.assertEqual(self.kind("reviews"), "ask_restaurant")

    def test_T28_database_failure(self) -> None:
        service = recommendation.SQLiteRecommendationService("/nowhere/revifood.db")
        chat = ChatSession(create_application("real", recommendation=service).engine)
        for message in ("burgers in rehab", "KFC", "hello"):
            response = chat.send(message).response
            self.assertEqual(response.status, ResponseStatus.INTERNAL_ERROR)
            self.assertIn("unavailable right now", response.message)
            self.assertNotIn("nowhere", response.message + response.error.message)

    def test_T29_card_values_match_the_service(self) -> None:
        for location in ("fifth_settlement", "first_settlement", "al_rehab"):
            label = self.app.engine.catalog.location_label(location, "en")
            self.chat = ChatSession(self.app.engine)
            result = self.say(f"recommend anything in {label}")
            self.assertEqual(len(result.facts.profiles), 3)
            for profile in result.facts.profiles:
                place_id = profile.place.place_id
                details = self.service.get_restaurant_details(place_id)
                summary = self.service.get_sentiment_summary(place_id)
                reviews = self.service.get_restaurant_reviews(place_id)
                self.assertEqual(profile.place, details)
                self.assertEqual(profile.sentiment.trusted, summary["trusted_reviews"])
                self.assertEqual(profile.sentiment.excluded, summary["excluded_predictions"])
                self.assertEqual(profile.reviews_in_data, len(reviews))
                for excerpt in profile.excerpts:
                    self.assertIn(excerpt, reviews)

    def test_T30_end_to_end(self) -> None:
        kinds = [
            self.kind(message)
            for message in (
                "hello", "what do you think about Zooba?", "egyptian", "al rehab",
                "why the first one?", "compare the first two", "reviews of the first one",
                "any complaints?", "is there a better alternative?",
            )
        ]  # fmt: skip
        self.assertEqual(
            kinds,
            ["greeting", "ask_cuisine", "ask_location", "recommendations", "explanation",
             "comparison", "reviews", "reviews", "recommendations"],
        )  # fmt: skip

    def test_T31_unsupported_area(self) -> None:
        result = self.say("مشويات في الرحاب", "طب في مدينة نصر؟")
        self.assertEqual(result.response.status, ResponseStatus.UNSUPPORTED)
        self.assertEqual(len(result.facts.options), 3)
        self.assertIsNone(result.response.recommendations)

    def test_T32_vague_area(self) -> None:
        for message in ("burgers in New Cairo", "برجر في التجمع"):
            self.chat = ChatSession(self.app.engine)
            self.assertEqual(self.kind(message), "ask_which_location")


@unittest.skipUnless(DATABASE.exists(), "revifood.db is not in place")
class RealDataTest(_Chat):
    def test_published_facts(self) -> None:
        self.assertGreater(len(self.service.search_restaurants("papa john")), 1)
        sushi = self.service.recommend_restaurants("al_rehab", "sushi_japanese")
        self.assertEqual(len(sushi.items), 4)
        catalog = self.app.engine.catalog
        self.assertFalse(catalog.has_cuisine("healthy", "al_rehab"))

    def test_every_area_and_cuisine_is_grounded_and_in_service_order(self) -> None:
        catalog = self.app.engine.catalog
        for area in catalog.locations():
            for food in catalog.cuisines(area.location_id):
                self.chat = ChatSession(self.app.engine)
                result = self.say(f"{food.display_name} in {area.display_name}")
                expected = self.service.recommend_restaurants(
                    area.location_id, food.cuisine_id, 3
                )
                self.assertEqual(
                    [p.place_id for p in result.facts.restaurants],
                    [i.restaurant.place_id for i in expected.items],
                    food.cuisine_id,
                )

    def test_arabic_brand_spellings(self) -> None:
        for spoken, brand in (("كنتاكي", "KFC"), ("هارديز", "Hardee"), ("بيتزا هت", "Pizza Hut")):
            self.chat = ChatSession(self.app.engine)
            result = self.say(f"إيه رأيك في {spoken}؟")
            self.assertEqual(result.kind.value, "ask_which_restaurant")
            self.assertIn(brand, result.facts.restaurants[0].title)

    def test_excerpts_are_exact_customer_text(self) -> None:
        result = self.say("sushi in rehab")
        for profile in result.facts.profiles:
            for review in profile.excerpts:
                shown = review_text(review)
                self.assertNotIn("<br", shown)
                stored = (review.text_raw or "").replace("<br>", "\n").strip()
                self.assertEqual(shown, stored)

    def test_praise_never_comes_from_an_unhappy_customer(self) -> None:
        """One trusted "positive" in the data is a 2-star food poisoning report."""
        result = self.say("Flippin Burger")
        for review in result.facts.profile.excerpts:
            self.assertGreater(review.original_rating, 2)
        complaints = self.say("any complaints?")
        self.assertGreater(complaints.facts.low_star, 0)
        self.assertIn("one or two stars", complaints.response.message)

    def test_anything_but_pizza(self) -> None:
        result = self.say("anything but pizza", "fifth settlement")
        self.assertNotIn("pizza", [p.cuisine_id for p in result.facts.restaurants])


if __name__ == "__main__":
    unittest.main()
