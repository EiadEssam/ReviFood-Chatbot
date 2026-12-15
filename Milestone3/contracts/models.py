"""Strongly typed data contracts derived from the current repository data."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Mapping, Optional

from .status import ErrorDetail, ResponseStatus


class SentimentLabel(str, Enum):
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"


class LanguageCode(str, Enum):
    AR = "ar"
    EN = "en"
    MIXED = "mixed"
    ARABIZI = "arabizi"
    NONE = "none"
    OTHER = "other"


class SplitLabel(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    EXCLUDED = "excluded"


class IntentName(str, Enum):
    RECOMMEND = "recommend"
    DETAILS = "details"
    REVIEWS = "reviews"
    LOCATIONS = "locations"
    CUISINES = "cuisines"
    SEARCH = "search"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class GeoLocation:
    latitude: float
    longitude: float


@dataclass(frozen=True)
class ReviewsDistribution:
    one_star: Optional[int] = None
    two_star: Optional[int] = None
    three_star: Optional[int] = None
    four_star: Optional[int] = None
    five_star: Optional[int] = None


@dataclass(frozen=True)
class OpeningHoursEntry:
    day: str
    hours: str


@dataclass(frozen=True)
class PopularTimesEntry:
    hour: int
    occupancy_percent: int


@dataclass(frozen=True)
class RestaurantRecord:
    place_id: str
    title: str
    category_name: Optional[str] = None
    categories: tuple[str, ...] = ()
    cuisine_id: Optional[str] = None
    address: Optional[str] = None
    city: Optional[str] = None
    location: Optional[GeoLocation] = None
    total_score: Optional[float] = None
    reviews_count: Optional[int] = None
    reviews_distribution: Optional[ReviewsDistribution] = None
    price: Optional[str] = None
    phone: Optional[str] = None
    website: Optional[str] = None
    url: Optional[str] = None
    permanently_closed: Optional[bool] = None
    temporarily_closed: Optional[bool] = None
    located_in: Optional[str] = None
    opening_hours: tuple[OpeningHoursEntry, ...] = ()
    menu: Optional[str] = None
    popular_times_histogram: Mapping[
        str, tuple[PopularTimesEntry, ...]
    ] = field(default_factory=dict)
    scraped_at: Optional[str] = None
    neighborhood: Optional[str] = None
    street: Optional[str] = None
    description: Optional[str] = None
    source_file: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    has_menu: Optional[bool] = None
    has_opening_hours: Optional[bool] = None
    has_popular_times: Optional[bool] = None
    has_reviews_distribution: Optional[bool] = None
    source_area: Optional[str] = None
    location_id: Optional[str] = None


@dataclass(frozen=True)
class SentimentPrediction:
    input_text: str
    label: SentimentLabel
    confidence: Optional[float] = None
    uncertain: bool = False
    probabilities: Mapping[SentimentLabel, float] = field(default_factory=dict)
    model_id: Optional[str] = None
    preprocessed_text: Optional[str] = None


@dataclass(frozen=True)
class ReviewRecord:
    review_id: str
    place_id: str
    title: Optional[str] = None
    source_area: Optional[str] = None
    location_id: Optional[str] = None
    original_rating: Optional[int] = None
    published_at: Optional[str] = None
    text_raw: Optional[str] = None
    text_clean: Optional[str] = None
    text_emoji_text: Optional[str] = None
    text_model: Optional[str] = None
    text_final: Optional[str] = None
    text_tfidf: Optional[str] = None
    original_language: Optional[str] = None
    language: Optional[LanguageCode] = None
    weak_label: Optional[SentimentLabel] = None
    human_label: Optional[SentimentLabel] = None
    predicted_sentiment: Optional[SentimentPrediction] = None
    has_elongation: Optional[bool] = None
    n_words: Optional[int] = None
    n_tokens: Optional[int] = None
    is_duplicate: Optional[bool] = None
    is_near_duplicate: Optional[bool] = None
    usable: Optional[bool] = None
    split: Optional[SplitLabel] = None
    response_from_owner_text: Optional[str] = None
    text_translated: Optional[str] = None


@dataclass(frozen=True)
class LocationOption:
    location_id: str
    display_name: str
    source_area: Optional[str] = None


@dataclass(frozen=True)
class CuisineOption:
    cuisine_id: str
    display_name: str
    source_category_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class RecommendationRequest:
    location_id: str
    cuisine_id: Optional[str] = None
    top_k: int = 5


@dataclass(frozen=True)
class RecommendationItem:
    restaurant: RestaurantRecord
    rank: int
    score: float


@dataclass(frozen=True)
class RecommendationResponse:
    request: RecommendationRequest
    status: ResponseStatus
    items: tuple[RecommendationItem, ...] = ()
    error: Optional[ErrorDetail] = None


@dataclass(frozen=True)
class RestaurantDetailsResponse:
    place_id: str
    status: ResponseStatus
    restaurant: Optional[RestaurantRecord] = None
    error: Optional[ErrorDetail] = None


@dataclass(frozen=True)
class RestaurantReviewsResponse:
    place_id: str
    limit: Optional[int]
    status: ResponseStatus
    reviews: tuple[ReviewRecord, ...] = ()
    error: Optional[ErrorDetail] = None


@dataclass(frozen=True)
class RestaurantSearchResponse:
    name: str
    location_id: Optional[str]
    status: ResponseStatus
    restaurants: tuple[RestaurantRecord, ...] = ()
    error: Optional[ErrorDetail] = None


@dataclass(frozen=True)
class NLUResult:
    intent: IntentName
    location_id: Optional[str] = None
    cuisine_id: Optional[str] = None
    restaurant_name: Optional[str] = None
    top_k: Optional[int] = None
    confidence: Optional[float] = None
    missing_fields: tuple[str, ...] = ()
    ambiguities: tuple[str, ...] = ()
    status: ResponseStatus = ResponseStatus.SUCCESS
    error: Optional[ErrorDetail] = None


@dataclass(frozen=True)
class ConversationTurn:
    role: Literal["user", "assistant"]
    message: str
    nlu: Optional[NLUResult] = None
    status: Optional[ResponseStatus] = None


@dataclass(frozen=True)
class ConversationState:
    session_id: str
    history: tuple[ConversationTurn, ...] = ()
    current_location_id: Optional[str] = None
    current_cuisine_id: Optional[str] = None
    pending_intent: Optional[IntentName] = None
    turn_count: int = 0
    metadata: Mapping[str, str | int | float | bool | None] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class ChatbotResponse:
    status: ResponseStatus
    message: str
    nlu: NLUResult
    recommendations: Optional[RecommendationResponse] = None
    restaurant: Optional[RestaurantRecord] = None
    reviews: tuple[ReviewRecord, ...] = ()
    error: Optional[ErrorDetail] = None
