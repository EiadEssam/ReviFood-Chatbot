"""Shared deterministic mock fixtures with no external dependencies."""

from __future__ import annotations

from typing import Sequence

from ..contracts import (
    ChatbotResponse,
    ConversationState,
    CuisineOption,
    ErrorCode,
    ErrorDetail,
    GeoLocation,
    IntentName,
    InvalidInputError,
    LanguageCode,
    LocationOption,
    NLUResult,
    NotFoundError,
    RecommendationItem,
    RecommendationRequest,
    RecommendationResponse,
    RestaurantRecord,
    ReviewRecord,
    ResponseStatus,
    SentimentLabel,
    SentimentPrediction,
    SplitLabel,
    UnsupportedIdentifierError,
)


MOCK_RESTAURANT = RestaurantRecord(
    place_id="ChIJuwgTT4U9WBQR4pU0X2jBdJo",
    title="Classic Rock Coffee Co",
    category_name="Restaurant",
    categories=("Restaurant",),
    cuisine_id=None,
    address="Arabella Plaza Mall, Gamal Abdel Nasser, St, New Cairo 1",
    city="New Cairo 1",
    location=GeoLocation(latitude=29.991582, longitude=31.4330126),
    total_score=4.2,
    reviews_count=257,
    url="https://www.google.com/maps/search/?api=1&query=Classic%20Rock%20Coffee%20Co&query_place_id=ChIJuwgTT4U9WBQR4pU0X2jBdJo",
    permanently_closed=False,
    temporarily_closed=False,
    scraped_at="2026-10-25T18:11:10.838Z",
    source_file="Reviews fifth settlment.json",
    latitude=29.991582,
    longitude=31.4330126,
    source_area="Fifth Settlement",
    location_id="fifth_settlement",
)

MOCK_SENTIMENT_PREDICTION = SentimentPrediction(
    input_text="The food was good.",
    label=SentimentLabel.POSITIVE,
    confidence=0.90,
    probabilities={
        SentimentLabel.NEGATIVE: 0.05,
        SentimentLabel.NEUTRAL: 0.05,
        SentimentLabel.POSITIVE: 0.90,
    },
    model_id="mock-sentiment-v1",
    preprocessed_text="the food was good",
)

MOCK_REVIEW = ReviewRecord(
    review_id="Ci9DQUlRQUNvZENodHljRjlvT25rMFVHVTNaRzQzTkVSa1gyOWtUek5ETkROUVZtYxAB",
    place_id=MOCK_RESTAURANT.place_id,
    title=MOCK_RESTAURANT.title,
    source_area="Fifth Settlement",
    location_id="fifth_settlement",
    original_rating=5,
    published_at="2026-10-09T10:03:48.447Z",
    text_raw="The food was good.",
    text_clean="the food was good",
    text_emoji_text="the food was good",
    text_model="the food was good",
    text_final="the food was good",
    text_tfidf="the food was good",
    original_language="en",
    language=LanguageCode.EN,
    weak_label=SentimentLabel.POSITIVE,
    human_label=None,
    predicted_sentiment=MOCK_SENTIMENT_PREDICTION,
    has_elongation=False,
    n_words=4,
    n_tokens=4,
    is_duplicate=False,
    is_near_duplicate=False,
    usable=True,
    split=SplitLabel.TRAIN,
)

MOCK_LOCATION_OPTIONS = (
    LocationOption(
        "fifth_settlement",
        "Fifth Settlement",
        source_area="Fifth Settlement",
    ),
    LocationOption("first_settlement", "First Settlement"),
    LocationOption("al_rehab", "Al Rehab"),
)

MOCK_CUISINE_OPTIONS: tuple[CuisineOption, ...] = ()

MOCK_CONVERSATION_STATE = ConversationState(
    session_id="fixture-session",
    turn_count=0,
)


class MockSentimentService:
    def predict_sentiment(self, text: str) -> SentimentPrediction:
        if not isinstance(text, str) or not text.strip():
            raise InvalidInputError(
                ErrorCode.EMPTY_TEXT,
                "text must be a non-empty string",
                field="text",
            )
        normalized = text.strip().lower()
        if "bad" in normalized:
            label = SentimentLabel.NEGATIVE
            confidence = 0.90
        elif "good" in normalized:
            label = SentimentLabel.POSITIVE
            confidence = 0.90
        else:
            label = SentimentLabel.NEUTRAL
            confidence = 0.60
        if label == SentimentLabel.NEGATIVE:
            probabilities = {
                SentimentLabel.NEGATIVE: 0.90,
                SentimentLabel.NEUTRAL: 0.05,
                SentimentLabel.POSITIVE: 0.05,
            }
        elif label == SentimentLabel.POSITIVE:
            probabilities = {
                SentimentLabel.NEGATIVE: 0.05,
                SentimentLabel.NEUTRAL: 0.05,
                SentimentLabel.POSITIVE: 0.90,
            }
        else:
            probabilities = {
                SentimentLabel.NEGATIVE: 0.20,
                SentimentLabel.NEUTRAL: 0.60,
                SentimentLabel.POSITIVE: 0.20,
            }
        return SentimentPrediction(
            input_text=text,
            label=label,
            confidence=confidence,
            uncertain=label == SentimentLabel.NEUTRAL,
            probabilities=probabilities,
            model_id="mock-sentiment-v1",
            preprocessed_text=normalized,
        )

    def predict_batch(
        self, texts: Sequence[str]
    ) -> tuple[SentimentPrediction, ...]:
        if isinstance(texts, str):
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT,
                "texts must be a sequence of strings, not a string",
                field="texts",
            )
        return tuple(self.predict_sentiment(text) for text in texts)


class MockRecommendationService:
    def recommend_restaurants(
        self,
        location_id: str,
        cuisine_id: str | None = None,
        top_k: int = 5,
    ) -> RecommendationResponse:
        request = RecommendationRequest(location_id, cuisine_id, top_k)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            return RecommendationResponse(
                request=request,
                status=ResponseStatus.INVALID_INPUT,
                error=ErrorDetail(
                    code=ErrorCode.INVALID_INPUT,
                    message="top_k must be a positive integer",
                    field="top_k",
                    details={"top_k": top_k},
                ),
            )
        if location_id not in {
            option.location_id for option in MOCK_LOCATION_OPTIONS
        }:
            return RecommendationResponse(
                request=request,
                status=ResponseStatus.UNSUPPORTED,
                error=ErrorDetail(
                    code=ErrorCode.UNSUPPORTED_LOCATION,
                    message="Unsupported location_id",
                    field="location_id",
                    details={"location_id": location_id},
                ),
            )
        if cuisine_id is not None and cuisine_id not in {
            option.cuisine_id for option in MOCK_CUISINE_OPTIONS
        }:
            return RecommendationResponse(
                request=request,
                status=ResponseStatus.UNSUPPORTED,
                error=ErrorDetail(
                    code=ErrorCode.UNSUPPORTED_CUISINE,
                    message="Unsupported cuisine_id",
                    field="cuisine_id",
                    details={"cuisine_id": cuisine_id},
                ),
            )
        if location_id != "fifth_settlement":
            return RecommendationResponse(
                request=request,
                status=ResponseStatus.SUCCESS,
                items=(),
            )
        item = RecommendationItem(
            restaurant=MOCK_RESTAURANT,
            rank=1,
            score=1.0,
        )
        return RecommendationResponse(
            request=request,
            status=ResponseStatus.SUCCESS,
            items=(item,),
        )

    def get_restaurant_details(self, place_id: str) -> RestaurantRecord:
        if place_id != MOCK_RESTAURANT.place_id:
            raise NotFoundError(
                ErrorCode.PLACE_NOT_FOUND,
                "Unknown place_id",
                field="place_id",
                details={"place_id": place_id},
            )
        return MOCK_RESTAURANT

    def get_restaurant_reviews(
        self, place_id: str, limit: int | None = None
    ) -> tuple[ReviewRecord, ...]:
        if place_id != MOCK_RESTAURANT.place_id:
            raise NotFoundError(
                ErrorCode.PLACE_NOT_FOUND,
                "Unknown place_id",
                field="place_id",
                details={"place_id": place_id},
            )
        if limit is not None and (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 0
        ):
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT,
                "limit must be a non-negative integer or None",
                field="limit",
            )
        reviews = (MOCK_REVIEW,)
        if limit is None:
            return reviews
        return reviews[:limit]

    def get_supported_locations(self) -> tuple[LocationOption, ...]:
        return MOCK_LOCATION_OPTIONS

    def get_supported_cuisines(
        self, location_id: str | None = None
    ) -> tuple[CuisineOption, ...]:
        if location_id is not None and location_id not in {
            option.location_id for option in MOCK_LOCATION_OPTIONS
        }:
            raise UnsupportedIdentifierError(
                ErrorCode.UNSUPPORTED_LOCATION,
                "Unsupported location_id",
                field="location_id",
                details={"location_id": location_id},
            )
        return MOCK_CUISINE_OPTIONS

    def search_restaurants(
        self, name: str, location_id: str | None = None
    ) -> tuple[RestaurantRecord, ...]:
        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT,
                "name must be a non-empty string",
                field="name",
            )
        if location_id is not None and location_id not in {
            option.location_id for option in MOCK_LOCATION_OPTIONS
        }:
            raise UnsupportedIdentifierError(
                ErrorCode.UNSUPPORTED_LOCATION,
                "Unsupported location_id",
                field="location_id",
                details={"location_id": location_id},
            )
        if name.lower() in MOCK_RESTAURANT.title.lower():
            return (MOCK_RESTAURANT,)
        return ()


class MockChatbotService:
    def __init__(
        self, recommendation_service: MockRecommendationService
    ) -> None:
        self.recommendation_service = recommendation_service

    def understand_query(
        self, message: str, conversation_state: ConversationState
    ) -> NLUResult:
        del conversation_state
        if not isinstance(message, str) or not message.strip():
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT,
                "message must be a non-empty string",
                field="message",
            )
        normalized = message.lower()
        location_id = None
        if "fifth" in normalized:
            location_id = "fifth_settlement"
        elif "first settlement" in normalized:
            location_id = "first_settlement"
        elif "rehab" in normalized:
            location_id = "al_rehab"
        cuisine_id = None
        intent = (
            IntentName.RECOMMEND
            if any(
                word in normalized
                for word in ("recommend", "best", "find", "pizza")
            )
            else IntentName.UNKNOWN
        )
        missing = tuple(
            field
            for field in ("location_id", "cuisine_id")
            if (field == "location_id" and location_id is None)
            or (field == "cuisine_id" and cuisine_id is None)
        )
        return NLUResult(
            intent=intent,
            location_id=location_id,
            cuisine_id=cuisine_id,
            top_k=5,
            confidence=0.90,
            missing_fields=missing,
        )

    def process_message(
        self, message: str, conversation_state: ConversationState
    ) -> ChatbotResponse:
        nlu = self.understand_query(message, conversation_state)
        if nlu.intent != IntentName.RECOMMEND:
            return ChatbotResponse(
                status=ResponseStatus.INVALID_INPUT,
                message="The fixture could not classify this query.",
                nlu=nlu,
            )
        if nlu.location_id is None:
            return ChatbotResponse(
                status=ResponseStatus.INVALID_INPUT,
                message="Please provide a supported location.",
                nlu=nlu,
            )
        recommendations = self.recommendation_service.recommend_restaurants(
            location_id=nlu.location_id,
            cuisine_id=nlu.cuisine_id,
            top_k=nlu.top_k or 5,
        )
        return ChatbotResponse(
            status=ResponseStatus.SUCCESS,
            message="Here is a fixture recommendation.",
            nlu=nlu,
            recommendations=recommendations,
        )
