"""Dialogue behaviour, grounding, failures and integration with the contracts."""

from __future__ import annotations

import itertools
import sys
import unittest
from unittest import mock

from Milestone3 import chatbot, recommendation
from Milestone3.chatbot import (
    BackendNotReadyError,
    ChatSession,
    create_application,
    new_conversation,
)
from Milestone3.chatbot.adapters.mock import (
    RESTAURANTS,
    DemoRecommendationService,
)
from Milestone3.chatbot.evaluation.conversations import load, run
from Milestone3.chatbot.evidence import (
    SentimentSummary,
    filter_reviews,
    group_by_opinion,
    summarize,
    unique_texts,
)
from Milestone3.chatbot.responses import Facts, ReplyKind, TemplateResponder, find_violations
from Milestone3.contracts import (
    ChatbotResponse,
    ChatbotService,
    ErrorCode,
    RecommendationService,
    ResponseStatus,
    ReviewRecord,
    SentimentLabel,
    SentimentPrediction,
)
from Milestone3.tests.fixtures import MockRecommendationService


def session(service=None) -> ChatSession:
    return ChatSession(create_application("mock", recommendation=service).engine)


class DialogueTest(unittest.TestCase):
    def test_scripted_conversations(self) -> None:
        for conversation in load():
            for turn in run(conversation):
                with self.subTest(conversation["title"], message=turn.message):
                    self.assertEqual(turn.differences, [])

    def test_sessions_do_not_share_state(self) -> None:
        engine = create_application("mock").engine
        one, two = ChatSession(engine), ChatSession(engine)
        one.send("مشويات في الرحاب")
        self.assertIsNone(two.state.current_location_id)
        self.assertEqual(two.send("عنوانه").kind, ReplyKind.ASK_RESTAURANT)

    def test_input_state_is_never_modified(self) -> None:
        engine = create_application("mock").engine
        state = new_conversation("fixed")
        result = engine.converse("برجر في التجمع الخامس", state)
        self.assertEqual((state.turn_count, state.history), (0, ()))
        self.assertEqual(result.state.turn_count, 1)
        self.assertEqual(result.state.session_id, "fixed")

    def test_metadata_holds_scalars_only(self) -> None:
        chat = session()
        chat.send("برجر في التجمع الخامس")
        for value in chat.state.metadata.values():
            self.assertIsInstance(value, (str, int, float, bool, type(None)))

    def test_damaged_memory_is_survivable(self) -> None:
        from dataclasses import replace

        state = replace(new_conversation(), metadata={"chatbot_memory": "{broken"})
        result = create_application("mock").engine.converse("عنوانه", state)
        self.assertEqual(result.kind, ReplyKind.ASK_RESTAURANT)

    def test_another_never_repeats_a_restaurant(self) -> None:
        chat = session()
        seen: list[str] = []
        chat.send("رشحلي 2 برجر في التجمع الخامس")
        for _ in range(3):
            items = chat.send("كمان").response.recommendations.items
            seen += [i.restaurant.place_id for i in items]
        self.assertEqual(len(seen), len(set(seen)))

    def test_long_and_empty_messages(self) -> None:
        self.assertEqual(session().send("x" * 501).kind, ReplyKind.MESSAGE_TOO_LONG)
        for blank in ("", "  ", "؟؟", "🍕"):
            result = session().send(blank)
            self.assertEqual(result.response.status, ResponseStatus.INVALID_INPUT)


class GroundingTest(unittest.TestCase):
    def test_every_template_is_grounded(self) -> None:
        """Run varied chats in both languages and check each reply against its facts."""
        chats = [
            ["برجر في التجمع الخامس", "ريفيوهات أول واحد", "فيه شكاوي؟", "رقم 9", "كمان"],
            ["grills in fifth settlement", "reviews", "hours", "negative reviews", "menu"],
            ["italian in rehab", "details of the first one", "phone of number 2"],
            ["sushi in rehab", "food in maadi", "which areas?", "what cuisines?"],
            ["burgers in fifth settlement", "compare the first two", "why the first one?"],
            ["tell me about Nowhere Grill", "fifth settlement", "why?", "another one"],
            ["قارن بين Demo Trattoria وDemo Burger Lab", "analyze this review: good food"],
            ["reviews of مشويات الفحم", "الرحاب"],
            ["Demo Corner Kitchen", "Demo Cafe Nile hours", "reviews of Nowhere Place"],
        ]
        for messages in chats:
            chat = session()
            for message in messages:
                result = chat.send(message)
                reply = result.response.message
                self.assertEqual(find_violations(reply, result.facts), (), reply)

    def test_guard_catches_invented_facts(self) -> None:
        facts = Facts(ReplyKind.DETAILS, "en", restaurant=RESTAURANTS[0])
        self.assertEqual(find_violations("Rated 4.6 by 312 people", facts), ())
        self.assertTrue(find_violations("Rated 4.9", facts))
        self.assertTrue(find_violations("٤٫٩ نجوم", facts))
        self.assertTrue(find_violations("See https://fake.example/x", facts))
        self.assertTrue(find_violations("They say “best pasta in Egypt”", facts))

    def test_missing_contact_details_are_reported(self) -> None:
        chat = session()
        chat.send("burgers in fifth settlement")
        reply = chat.send("phone and address of the third one").response.message
        self.assertEqual(reply.count("not available in our data"), 2)

    def test_empty_result_makes_no_real_world_claim(self) -> None:
        result = session().send("burgers in al rehab")
        self.assertEqual(result.response.status, ResponseStatus.SUCCESS)
        self.assertEqual(result.response.recommendations.items, ())
        self.assertIn("Our data has no matching", result.response.message)
        self.assertIn("did not collect", result.response.message)

    def test_returns_only_what_exists(self) -> None:
        items = session().send("top 5 italian in rehab").response.recommendations.items
        self.assertEqual(len(items), 2)

    def test_unconfirmed_location_is_never_recommended(self) -> None:
        chat = session()
        shown = []
        for area in ("التجمع الخامس", "التجمع الأول", "الرحاب"):
            for option in chat.send(f"رشحلي 10 مطاعم في {area} أي حاجة").facts.restaurants:
                shown.append(option.title)
        self.assertNotIn("Demo Corner Kitchen", shown)

    def test_templates_cover_every_reply_kind_in_both_languages(self) -> None:
        for kind, language in itertools.product(ReplyKind, ("ar", "en")):
            if kind is ReplyKind.PROBLEM:
                continue
            self.assertTrue(hasattr(TemplateResponder, f"_{kind.value}"), kind)
            self.assertTrue(TemplateResponder().respond(Facts(kind, language)))


def review(n: int, stars: int, label=None, uncertain=False, text="text") -> ReviewRecord:
    prediction = (
        SentimentPrediction(text, label, uncertain=uncertain, model_id="m")
        if label
        else None
    )
    return ReviewRecord(
        f"r{n}", "p", original_rating=stars, text_raw=text, predicted_sentiment=prediction
    )


class EvidenceTest(unittest.TestCase):
    def test_neutral_and_uncertain_are_excluded(self) -> None:
        summary = summarize(
            [
                review(1, 5, SentimentLabel.POSITIVE),
                review(2, 5, SentimentLabel.POSITIVE),
                review(3, 1, SentimentLabel.NEGATIVE),
                review(4, 3, SentimentLabel.NEUTRAL),
                review(5, 1, SentimentLabel.NEGATIVE, uncertain=True),
                review(6, 1),
            ]
        )
        self.assertEqual((summary.positive, summary.negative), (2, 1))
        self.assertEqual((summary.trusted, summary.excluded), (3, 2))
        self.assertEqual((summary.positive_percent, summary.negative_percent), (67, 33))

    def test_no_percentages_below_three_trusted_reviews(self) -> None:
        summary = SentimentSummary.of(2, 0, 4)
        self.assertFalse(summary.enough)
        self.assertIsNone(summary.positive_percent)
        self.assertFalse(SentimentSummary.of(0, 0, 9).enough)

    def test_complaints_need_trusted_predictions(self) -> None:
        kept, basis = filter_reviews(
            [
                review(1, 1, SentimentLabel.NEGATIVE, uncertain=True),
                review(2, 2, SentimentLabel.NEGATIVE),
                review(3, 1, SentimentLabel.POSITIVE, text="the service was great"),
            ],
            "negative",
        )
        self.assertEqual(([r.review_id for r in kept], basis), (["r2"], "predictions"))

    def test_reviews_are_grouped_with_both_sides_first(self) -> None:
        good, bad = SentimentLabel.POSITIVE, SentimentLabel.NEGATIVE
        grouped = group_by_opinion(
            [
                review(1, 5, good),
                review(2, 5, good),
                review(3, 5, good),
                review(4, 1, good),  # contradicts its stars
                review(5, 1, bad),
                review(6, 1, bad, uncertain=True),
            ]
        )
        self.assertEqual(
            [r.review_id for r in grouped], ["r1", "r2", "r5", "r3", "r4", "r6"]
        )

    def test_filtered_reviews_never_contradict_their_stars(self) -> None:
        kept, _ = filter_reviews(
            [review(1, 1, SentimentLabel.POSITIVE), review(2, 5, SentimentLabel.POSITIVE)],
            "positive",
        )
        self.assertEqual([r.review_id for r in kept], ["r2"])

    def test_repeated_text_is_listed_once(self) -> None:
        kept = unique_texts([review(1, 5, text="Great"), review(2, 4, text="great")])
        self.assertEqual([r.review_id for r in kept], ["r1"])

    def test_stars_are_used_only_without_predictions(self) -> None:
        kept, basis = filter_reviews([review(1, 1), review(2, 5)], "negative")
        self.assertEqual(([r.review_id for r in kept], basis), (["r1"], "stars"))

    def test_dataset_reviews_never_trigger_live_inference(self) -> None:
        app = create_application("mock")
        app.engine._sentiment = mock.Mock()
        result = app.engine.converse(
            "reviews of مشويات الفحم التجريبي in fifth settlement", new_conversation()
        )
        self.assertEqual(result.kind, ReplyKind.REVIEWS)
        self.assertEqual(len(result.response.reviews), 5)
        app.engine._sentiment.predict_batch.assert_not_called()
        app.engine._sentiment.predict_sentiment.assert_not_called()

    def test_live_analysis_gets_the_raw_text(self) -> None:
        app = create_application("mock")
        app.engine._sentiment = mock.Mock()
        app.engine._sentiment.predict_sentiment.return_value = SentimentPrediction(
            "x", SentimentLabel.POSITIVE, uncertain=True
        )
        result = app.engine.converse(
            "Analyze this review: Goooood!! <3", new_conversation()
        )
        app.engine._sentiment.predict_sentiment.assert_called_once_with("Goooood!! <3")
        self.assertIn("excluded from reliable", result.response.message)


class FailureTest(unittest.TestCase):
    def failing(self, error: Exception):
        class Service(DemoRecommendationService):
            def recommend_restaurants(self, *args, **kwargs):
                raise error

        return session(Service()).send("برجر في التجمع الخامس").response

    def test_internal_errors_stay_internal(self) -> None:
        response = self.failing(RuntimeError("password=secret at db.py line 3"))
        self.assertEqual(response.status, ResponseStatus.INTERNAL_ERROR)
        self.assertEqual(response.error.code, ErrorCode.INTERNAL_ERROR)
        self.assertNotIn("secret", response.message + response.error.message)

    def test_unfinished_module_is_explained(self) -> None:
        response = self.failing(NotImplementedError("Eyad owns this"))
        self.assertEqual(response.status, ResponseStatus.NOT_IMPLEMENTED)
        self.assertNotIn("Eyad", response.message)

    def test_unknown_place_id(self) -> None:
        from Milestone3.chatbot.state import PlaceRef

        engine = create_application("mock").engine
        result = engine.open_restaurant(
            "details", PlaceRef("gone", "Gone"), "details", new_conversation()
        )
        self.assertEqual(result.response.status, ResponseStatus.NOT_FOUND)

    def setUp(self) -> None:
        import logging

        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)


class IntegrationTest(unittest.TestCase):
    """The same chatbot, wired to the modules' public functions."""

    def test_protocols(self) -> None:
        engine = create_application("mock").engine
        self.assertIsInstance(engine, ChatbotService)
        self.assertIsInstance(DemoRecommendationService(), RecommendationService)
        response = engine.process_message("hi", new_conversation())
        self.assertIsInstance(response, ChatbotResponse)

    def test_works_with_the_shared_fixture_service(self) -> None:
        chat = session(MockRecommendationService())
        result = chat.send("Find the best restaurant in Fifth Settlement")
        self.assertEqual(result.facts.restaurants[0].title, "Classic Rock Coffee Co")
        self.assertIn("29.99", str(chat.send("its map").facts.restaurant.latitude))
        self.assertEqual(chat.send("reviews").facts.profile.sentiment.positive, 1)

    def test_real_mode_never_falls_back_to_mock_data(self) -> None:
        stub = mock.Mock()
        stub.get_supported_locations.side_effect = NotImplementedError
        with mock.patch.object(
            recommendation, "get_service", return_value=stub
        ), self.assertRaises(BackendNotReadyError):
            create_application("real")

    def test_real_mode_does_not_import_the_sentiment_module(self) -> None:
        """Importing it loads torch, which most machines do not have."""
        with mock.patch.dict(sys.modules, {"Milestone3.sentiment": None}):
            app = create_application(
                "real", recommendation=DemoRecommendationService()
            )
            chat = ChatSession(app.engine)
            self.assertEqual(
                chat.send("burgers in fifth settlement").kind, ReplyKind.RECOMMENDATIONS
            )
            self.assertEqual(
                chat.send("analyze this review: nice").kind, ReplyKind.ANALYSIS_UNAVAILABLE
            )

    def test_real_mode_registers_no_mock_models(self) -> None:
        app = create_application("real", recommendation=DemoRecommendationService())
        self.assertFalse(any(spec.is_mock for spec in app.registry.specs()))

    def test_public_functions_are_unchanged(self) -> None:
        self.assertIn("process_message", chatbot.__all__)
        self.assertIn("understand_query", chatbot.__all__)


if __name__ == "__main__":
    unittest.main()
