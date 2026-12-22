"""The only information a reply may be built from."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ...contracts import RestaurantRecord, ReviewRecord, SentimentPrediction
from ..evidence import PlaceProfile


class ReplyKind(str, Enum):
    GREETING = "greeting"
    THANKS = "thanks"
    HELP = "help"
    RESET = "reset"
    ASK_LOCATION = "ask_location"
    ASK_CUISINE = "ask_cuisine"
    ASK_WHICH_LOCATION = "ask_which_location"
    ASK_WHICH_CUISINE = "ask_which_cuisine"
    ASK_WHICH_RESTAURANT = "ask_which_restaurant"
    ASK_RESTAURANT = "ask_restaurant"
    OUT_OF_RANGE = "out_of_range"
    RECOMMENDATIONS = "recommendations"
    NO_MATCH = "no_match"
    NO_MORE = "no_more"
    DETAILS = "details"
    REVIEWS = "reviews"
    LOCATIONS = "locations"
    CUISINES = "cuisines"
    EXPLANATION = "explanation"
    ASK_COMPARISON = "ask_comparison"
    COMPARISON = "comparison"
    TEXT_ANALYSIS = "text_analysis"
    ANALYSIS_UNAVAILABLE = "analysis_unavailable"
    UNSUPPORTED_LOCATION = "unsupported_location"
    UNSUPPORTED_CUISINE = "unsupported_cuisine"
    NOT_UNDERSTOOD = "not_understood"
    UNSUPPORTED_SERVICE = "unsupported_service"
    EMPTY_MESSAGE = "empty_message"
    MESSAGE_TOO_LONG = "message_too_long"
    NOT_CONNECTED = "not_connected"
    DATA_UNAVAILABLE = "data_unavailable"
    PROBLEM = "problem"


@dataclass(frozen=True)
class Facts:
    """Everything a responder receives. It has no access to any service."""

    kind: ReplyKind
    language: str  # "ar" or "en"
    location: str | None = None  # display labels, already in the reply language
    cuisine: str | None = None
    options: tuple[str, ...] = ()
    mention: str | None = None  # the user's own wording, echoed back
    count: int | None = None
    restaurants: tuple[RestaurantRecord, ...] = ()
    restaurant: RestaurantRecord | None = None
    aspects: tuple[str, ...] = ()
    reviews: tuple[ReviewRecord, ...] = ()
    profiles: tuple[PlaceProfile, ...] = ()  # same order as ``restaurants``
    review_filter: str | None = None  # "negative" or "positive"
    filter_basis: str | None = None  # "predictions" or "stars"
    low_star: int = 0  # 1-2 star reviews added after the classified complaints
    unapplied_filters: tuple[str, ...] = ()
    unknown_name: str | None = None  # said once, when the lookup has just failed
    alternative_to: str | None = None  # later turns of the same fallback
    narrower: str | None = None  # "Koshary", filed inside the wider cuisine
    name_matched_food: bool = False
    other_area: bool = False
    further_down: bool = False  # these rank below restaurants already shown
    total: int | None = None  # all matches, when only some are listed
    prediction: SentimentPrediction | None = None

    @property
    def profile(self) -> PlaceProfile | None:
        return self.profiles[0] if self.profiles else None
