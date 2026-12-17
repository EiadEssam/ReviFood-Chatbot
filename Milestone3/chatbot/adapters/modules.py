"""Wraps Eyad's and Yassin's public module functions as protocol objects.

Functions are looked up at call time, so nothing here changes when the stubs
are replaced by real implementations.
"""

from __future__ import annotations

from typing import Sequence

from ...contracts import (
    CuisineOption,
    LocationOption,
    RecommendationResponse,
    RestaurantRecord,
    ReviewRecord,
    SentimentPrediction,
)
from ..routing import BuildContext


class RecommendationModule:
    def recommend_restaurants(
        self, location_id: str, cuisine_id: str | None = None, top_k: int = 5
    ) -> RecommendationResponse:
        from ... import recommendation

        return recommendation.recommend_restaurants(location_id, cuisine_id, top_k)

    def get_restaurant_details(self, place_id: str) -> RestaurantRecord:
        from ... import recommendation

        return recommendation.get_restaurant_details(place_id)

    def get_restaurant_reviews(
        self, place_id: str, limit: int | None = None
    ) -> tuple[ReviewRecord, ...]:
        from ... import recommendation

        return recommendation.get_restaurant_reviews(place_id, limit)

    def get_supported_locations(self) -> tuple[LocationOption, ...]:
        from ... import recommendation

        return recommendation.get_supported_locations()

    def get_supported_cuisines(
        self, location_id: str | None = None
    ) -> tuple[CuisineOption, ...]:
        from ... import recommendation

        return recommendation.get_supported_cuisines(location_id)

    def search_restaurants(
        self, name: str, location_id: str | None = None
    ) -> tuple[RestaurantRecord, ...]:
        from ... import recommendation

        return recommendation.search_restaurants(name, location_id)


class SentimentModule:
    def predict_sentiment(self, text: str) -> SentimentPrediction:
        from ... import sentiment

        return sentiment.predict_sentiment(text)

    def predict_batch(self, texts: Sequence[str]) -> tuple[SentimentPrediction, ...]:
        from ... import sentiment

        return sentiment.predict_batch(texts)


def build_sentiment(context: BuildContext) -> SentimentModule:
    """Factory named in ``config/models.json``.

    The import happens here, on first use, because the sentiment module loads
    torch. Without torch or the weights, only live analysis is unavailable.
    """
    del context
    from ... import sentiment  # noqa: F401

    return SentimentModule()
