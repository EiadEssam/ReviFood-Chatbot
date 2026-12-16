"""Public recommendation interface owned by Eyad.

The six contract functions below use one shared
``SQLiteRecommendationService`` that reads
``Milestone3/recommendation/data/revifood.db`` (or the path in the
``REVIFOOD_DB`` environment variable). Build the database first:

    py -m Milestone3.recommendation.database.build_database

Code that wants another database or ranking setup can create its own
``SQLiteRecommendationService(db_path, config)``; it satisfies the shared
``RecommendationService`` protocol.
"""

from __future__ import annotations

from typing import Optional

from ..contracts import (
    CuisineOption,
    LocationOption,
    RecommendationResponse,
    RecommendationService,
    RestaurantRecord,
    ReviewRecord,
)
from .ranking import DEFAULT_CONFIG, RankingConfig
from .service import SQLiteRecommendationService

_default_service: Optional[SQLiteRecommendationService] = None


def get_service() -> SQLiteRecommendationService:
    """The shared service used by the module-level functions."""
    global _default_service
    if _default_service is None:
        _default_service = SQLiteRecommendationService()
    return _default_service


def recommend_restaurants(
    location_id: str,
    cuisine_id: str | None = None,
    top_k: int = 5,
) -> RecommendationResponse:
    return get_service().recommend_restaurants(location_id, cuisine_id, top_k)


def get_restaurant_details(place_id: str) -> RestaurantRecord:
    return get_service().get_restaurant_details(place_id)


def get_restaurant_reviews(
    place_id: str, limit: int | None = None
) -> tuple[ReviewRecord, ...]:
    return get_service().get_restaurant_reviews(place_id, limit)


def get_supported_locations() -> tuple[LocationOption, ...]:
    return get_service().get_supported_locations()


def get_supported_cuisines(
    location_id: str | None = None,
) -> tuple[CuisineOption, ...]:
    return get_service().get_supported_cuisines(location_id)


def search_restaurants(
    name: str, location_id: str | None = None
) -> tuple[RestaurantRecord, ...]:
    return get_service().search_restaurants(name, location_id)


__all__ = [
    "DEFAULT_CONFIG",
    "RankingConfig",
    "RecommendationService",
    "SQLiteRecommendationService",
    "get_service",
    "recommend_restaurants",
    "get_restaurant_details",
    "get_restaurant_reviews",
    "get_supported_locations",
    "get_supported_cuisines",
    "search_restaurants",
]
