"""Stable public protocols for the three Milestone 3 owners."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from .models import (
    ChatbotResponse,
    ConversationState,
    CuisineOption,
    LocationOption,
    NLUResult,
    RecommendationResponse,
    RestaurantRecord,
    ReviewRecord,
    SentimentPrediction,
)


@runtime_checkable
class SentimentService(Protocol):
    def predict_sentiment(self, text: str) -> SentimentPrediction:
        ...

    def predict_batch(
        self, texts: Sequence[str]
    ) -> tuple[SentimentPrediction, ...]:
        ...


@runtime_checkable
class RecommendationService(Protocol):
    def recommend_restaurants(
        self,
        location_id: str,
        cuisine_id: str | None = None,
        top_k: int = 5,
    ) -> RecommendationResponse:
        ...

    def get_restaurant_details(self, place_id: str) -> RestaurantRecord:
        ...

    def get_restaurant_reviews(
        self, place_id: str, limit: int | None = None
    ) -> tuple[ReviewRecord, ...]:
        ...

    def get_supported_locations(self) -> tuple[LocationOption, ...]:
        ...

    def get_supported_cuisines(
        self, location_id: str | None = None
    ) -> tuple[CuisineOption, ...]:
        ...

    def search_restaurants(
        self, name: str, location_id: str | None = None
    ) -> tuple[RestaurantRecord, ...]:
        ...


@runtime_checkable
class ChatbotService(Protocol):
    def understand_query(
        self, message: str, conversation_state: ConversationState
    ) -> NLUResult:
        ...

    def process_message(
        self, message: str, conversation_state: ConversationState
    ) -> ChatbotResponse:
        ...
