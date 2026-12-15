"""Contract tests for all Milestone 3 public interfaces."""

from __future__ import annotations

import inspect
import unittest

from Milestone3 import chatbot, recommendation, sentiment
from Milestone3.contracts import (
    ChatbotService,
    ConversationState,
    IntentName,
    NLUResult,
    RecommendationService,
    RestaurantRecord,
    ResponseStatus,
    SentimentLabel,
    SentimentService,
)
from Milestone3.tests.fixtures import (
    MOCK_CONVERSATION_STATE,
    MOCK_RESTAURANT,
    MOCK_REVIEW,
    MockChatbotService,
    MockRecommendationService,
    MockSentimentService,
)


class ContractTest(unittest.TestCase):
    def test_mocks_match_runtime_protocols(self) -> None:
        self.assertIsInstance(MockSentimentService(), SentimentService)
        self.assertIsInstance(
            MockRecommendationService(), RecommendationService
        )
        self.assertIsInstance(
            MockChatbotService(MockRecommendationService()),
            ChatbotService,
        )

    def test_public_interface_signatures(self) -> None:
        self.assertEqual(
            list(inspect.signature(sentiment.predict_sentiment).parameters),
            ["text"],
        )
        self.assertEqual(
            list(inspect.signature(sentiment.predict_batch).parameters),
            ["texts"],
        )
        self.assertEqual(
            list(
                inspect.signature(
                    recommendation.recommend_restaurants
                ).parameters
            ),
            ["location_id", "cuisine_id", "top_k"],
        )
        self.assertEqual(
            list(
                inspect.signature(
                    recommendation.get_restaurant_details
                ).parameters
            ),
            ["place_id"],
        )
        self.assertEqual(
            list(
                inspect.signature(
                    recommendation.get_restaurant_reviews
                ).parameters
            ),
            ["place_id", "limit"],
        )
        self.assertEqual(
            list(
                inspect.signature(
                    recommendation.get_supported_locations
                ).parameters
            ),
            [],
        )
        self.assertEqual(
            list(
                inspect.signature(
                    recommendation.get_supported_cuisines
                ).parameters
            ),
            ["location_id"],
        )
        self.assertEqual(
            list(
                inspect.signature(
                    recommendation.search_restaurants
                ).parameters
            ),
            ["name", "location_id"],
        )
        self.assertEqual(
            list(inspect.signature(chatbot.understand_query).parameters),
            ["message", "conversation_state"],
        )
        self.assertEqual(
            list(inspect.signature(chatbot.process_message).parameters),
            ["message", "conversation_state"],
        )

    def test_public_stubs_are_not_implemented(self) -> None:
        with self.assertRaises(NotImplementedError):
            sentiment.predict_sentiment("good")
        with self.assertRaises(NotImplementedError):
            sentiment.predict_batch(["good"])
        with self.assertRaises(NotImplementedError):
            recommendation.recommend_restaurants("Fifth Settlement")
        with self.assertRaises(NotImplementedError):
            chatbot.process_message(
                "best pizza", MOCK_CONVERSATION_STATE
            )

    def test_sentiment_fixture_returns_typed_prediction(self) -> None:
        service = MockSentimentService()
        prediction = service.predict_sentiment("good")
        self.assertEqual(prediction.label, SentimentLabel.POSITIVE)
        self.assertEqual(prediction.input_text, "good")
        uncertain = service.predict_sentiment("unknown")
        self.assertTrue(uncertain.uncertain)
        self.assertEqual(uncertain.confidence, 0.60)
        self.assertEqual(
            service.predict_batch(["good", "bad"]),
            (
                service.predict_sentiment("good"),
                service.predict_sentiment("bad"),
            ),
        )

    def test_recommendation_fixture_preserves_ids_and_labels(self) -> None:
        service = MockRecommendationService()
        response = service.recommend_restaurants(
            "fifth_settlement", top_k=5
        )
        self.assertEqual(response.status, ResponseStatus.SUCCESS)
        self.assertEqual(
            response.items[0].restaurant.place_id,
            MOCK_RESTAURANT.place_id,
        )
        details = service.get_restaurant_details(
            MOCK_RESTAURANT.place_id
        )
        self.assertEqual(details.place_id, MOCK_RESTAURANT.place_id)
        reviews = service.get_restaurant_reviews(
            MOCK_RESTAURANT.place_id
        )
        self.assertEqual(reviews[0].review_id, MOCK_REVIEW.review_id)
        self.assertEqual(reviews[0].original_rating, 5)
        self.assertEqual(reviews[0].weak_label, SentimentLabel.POSITIVE)
        self.assertIsNone(reviews[0].human_label)

    def test_location_source_area_and_normalized_id_are_separate(self) -> None:
        unresolved = RestaurantRecord(
            place_id="fixture-unresolved",
            title="Unresolved fixture",
            source_area="Rehab/First Settlement",
            location_id=None,
        )
        self.assertEqual(
            unresolved.source_area, "Rehab/First Settlement"
        )
        self.assertIsNone(unresolved.location_id)

    def test_invalid_filter_empty_result_and_search_behavior(self) -> None:
        service = MockRecommendationService()
        invalid = service.recommend_restaurants(
            "fifth_settlement", top_k=0
        )
        self.assertEqual(invalid.status, ResponseStatus.INVALID_INPUT)
        self.assertIsNotNone(invalid.error)
        unsupported = service.recommend_restaurants(
            "unsupported_location"
        )
        self.assertEqual(unsupported.status, ResponseStatus.UNSUPPORTED)
        self.assertIsNotNone(unsupported.error)
        empty = service.recommend_restaurants("first_settlement")
        self.assertEqual(empty.status, ResponseStatus.SUCCESS)
        self.assertEqual(empty.items, ())
        self.assertEqual(
            service.search_restaurants("not a restaurant"), ()
        )

    def test_ambiguous_reference_contract_is_explicit(self) -> None:
        nlu = NLUResult(
            intent=IntentName.SEARCH,
            restaurant_name="Classic",
            ambiguities=("Classic Rock Coffee Co",),
        )
        self.assertEqual(nlu.ambiguities, ("Classic Rock Coffee Co",))

    def test_chatbot_fixture_uses_shared_contracts(self) -> None:
        service = MockChatbotService(MockRecommendationService())
        state = ConversationState(session_id="contract-test")
        response = service.process_message(
            "Find the best pizza in Fifth Settlement", state
        )
        self.assertEqual(response.status, ResponseStatus.SUCCESS)
        self.assertIsNotNone(response.recommendations)
        self.assertEqual(
            response.nlu.location_id, "fifth_settlement"
        )
        self.assertIsNone(response.nlu.cuisine_id)


if __name__ == "__main__":
    unittest.main()
