"""Public recommendation interface owned by Eyad."""

from __future__ import annotations

from ..contracts import (
    CuisineOption,
    LocationOption,
    RecommendationResponse,
    RecommendationService,
    RestaurantRecord,
    ReviewRecord,
)


def recommend_restaurants(
    location_id: str,
    cuisine_id: str | None = None,
    top_k: int = 5,
) -> RecommendationResponse:
    raise NotImplementedError(
        "Eyad owns the recommendation implementation; use the shared mock "
        "fixture until feature/recommendation is integrated."
    )


def get_restaurant_details(place_id: str) -> RestaurantRecord:
    raise NotImplementedError(
        "Eyad owns the recommendation implementation; use the shared mock "
        "fixture until feature/recommendation is integrated."
    )


def get_restaurant_reviews(
    place_id: str, limit: int | None = None
) -> tuple[ReviewRecord, ...]:
    raise NotImplementedError(
        "Eyad owns the recommendation implementation; use the shared mock "
        "fixture until feature/recommendation is integrated."
    )


def get_supported_locations() -> tuple[LocationOption, ...]:
    raise NotImplementedError(
        "Eyad owns the recommendation implementation; use the shared mock "
        "fixture until feature/recommendation is integrated."
    )


def get_supported_cuisines(
    location_id: str | None = None,
) -> tuple[CuisineOption, ...]:
    raise NotImplementedError(
        "Eyad owns the recommendation implementation; use the shared mock "
        "fixture until feature/recommendation is integrated."
    )


def search_restaurants(
    name: str, location_id: str | None = None
) -> tuple[RestaurantRecord, ...]:
    raise NotImplementedError(
        "Eyad owns the recommendation implementation; use the shared mock "
        "fixture until feature/recommendation is integrated."
    )


__all__ = [
    "RecommendationService",
    "recommend_restaurants",
    "get_restaurant_details",
    "get_restaurant_reviews",
    "get_supported_locations",
    "get_supported_cuisines",
    "search_restaurants",
]
