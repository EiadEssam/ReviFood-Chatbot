"""Invented demo data for development. None of these restaurants exist.

Behaviour (statuses, errors, validation) follows the shared fixtures. The
real restaurants are read from Eyad's database in real mode, never from here.
"""

from __future__ import annotations

from typing import Sequence

from ...contracts import (
    CuisineOption,
    ErrorCode,
    ErrorDetail,
    InvalidInputError,
    LocationOption,
    NotFoundError,
    OpeningHoursEntry,
    RecommendationItem,
    RecommendationRequest,
    RecommendationResponse,
    ResponseStatus,
    RestaurantRecord,
    ReviewRecord,
    SentimentLabel,
    SentimentPrediction,
    UnsupportedIdentifierError,
)
from ..nlu.text import tokenize
from ..routing import BuildContext

FIFTH, FIRST, REHAB = "fifth_settlement", "first_settlement", "al_rehab"

LOCATIONS = (
    LocationOption(FIFTH, "Fifth Settlement", source_area="Fifth Settlement"),
    LocationOption(FIRST, "First Settlement"),
    LocationOption(REHAB, "Al Rehab"),
)
# Identifiers, names and source categories follow Eyad's CUISINE_TAXONOMY.md.
CUISINES = (
    CuisineOption("egyptian", "Egyptian", ("Egyptian restaurant", "Koshari restaurant", "Falafel restaurant")),
    CuisineOption("grills", "Grills & BBQ", ("Barbecue restaurant", "Grill", "Kebab shop", "Steak house")),
    CuisineOption("seafood", "Seafood", ("Seafood restaurant", "Fish & chips restaurant")),
    CuisineOption("levantine", "Syrian & Lebanese", ("Syrian restaurant", "Lebanese restaurant")),
    CuisineOption("middle_eastern", "Middle Eastern", ("Middle Eastern restaurant", "Turkish restaurant")),
    CuisineOption("shawarma", "Shawarma", ("Shawarma restaurant",)),
    CuisineOption("pizza", "Pizza", ("Pizza restaurant", "Pizza Takeout")),
    CuisineOption("burgers", "Burgers", ("Hamburger restaurant",)),
    CuisineOption("chicken", "Chicken", ("Chicken restaurant",)),
    CuisineOption("sandwiches", "Sandwiches", ("Sandwich shop",)),
    CuisineOption("italian", "Italian", ("Italian restaurant", "Pasta shop")),
    CuisineOption("sushi_japanese", "Sushi & Japanese", ("Sushi restaurant", "Japanese restaurant")),
    CuisineOption("asian", "Asian", ("Asian restaurant", "Chinese restaurant", "Indian restaurant")),
    CuisineOption("international", "International", ("American restaurant", "Mexican restaurant")),
    CuisineOption("breakfast", "Breakfast & Brunch", ("Breakfast restaurant", "Brunch restaurant")),
    CuisineOption("desserts", "Desserts & Bakery", ("Bakery", "Dessert shop", "Ice cream shop")),
    CuisineOption("cafe", "Cafés", ("Cafe", "Coffee shop", "Juice shop")),
    CuisineOption("fast_food", "Fast food"),
)  # fmt: skip
_WEEK = ("Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday")


def _place(
    key: str, title: str, cuisine: str, location: str | None, **fields: object
) -> RestaurantRecord:
    area = "Fifth Settlement" if location == FIFTH else "Rehab/First Settlement"
    return RestaurantRecord(
        place_id=f"mock-{key}", title=title, cuisine_id=cuisine, location_id=location,
        source_area=area, source_file="mock", **fields,
    )  # fmt: skip


def _hours(text: str) -> tuple[OpeningHoursEntry, ...]:
    return tuple(OpeningHoursEntry(day, text) for day in _WEEK)


def _map(key: str) -> str:
    return f"https://example.com/demo-map/{key}"


# Listed in a fixed demo order. Ranking belongs to the recommendation module.
RESTAURANTS = (
    _place("trattoria", "Demo Trattoria Luna", "italian", REHAB,
           category_name="Italian restaurant", address="Demo Street 4, Al Rehab",
           total_score=4.6, reviews_count=312, phone="+20 100 000 0001",
           url=_map("trattoria"), website="https://example.com/trattoria",
           price="EGP 200-400", opening_hours=_hours("12 PM to 12 AM")),
    _place("pasta", "ركن الباستا التجريبي", "italian", REHAB,
           category_name="Italian restaurant", address="شارع تجريبي 9، الرحاب",
           total_score=4.3, reviews_count=88, url=_map("pasta")),
    _place("pizza-fifth", "Demo Pizza Yard", "pizza", FIFTH,
           category_name="Pizza restaurant", address="Demo Mall, Fifth Settlement",
           total_score=4.4, reviews_count=540, phone="+20 100 000 0003",
           url=_map("pizza-fifth"), opening_hours=_hours("1 PM to 2 AM")),
    _place("pasta-fifth", "Demo Pasta Garden", "italian", FIFTH,
           category_name="Italian restaurant", address="Demo Lane, Fifth Settlement",
           total_score=4.2, reviews_count=61, url=_map("pasta-fifth")),
    _place("grill-fifth", "مشويات الفحم التجريبي", "grills", FIFTH,
           category_name="Grill", address="شارع التسعين التجريبي، التجمع الخامس",
           total_score=4.5, reviews_count=1204, phone="+20 100 000 0004",
           url=_map("grill-fifth"), price="EGP 300-500",
           opening_hours=_hours("1 PM to 3 AM")),
    _place("grill-rehab", "مشويات الفحم التجريبي", "grills", REHAB,
           category_name="Grill", address="السوق التجريبي، الرحاب",
           total_score=4.1, reviews_count=230, url=_map("grill-rehab")),
    _place("fish", "Demo Fish Deck", "seafood", FIFTH,
           category_name="Seafood restaurant", address="Demo Square, Fifth Settlement",
           total_score=4.0, reviews_count=97, phone="+20 100 000 0006", url=_map("fish")),
    _place("burger-1", "Demo Burger Lab", "burgers", FIFTH,
           category_name="Hamburger restaurant", address="Demo Walk, Fifth Settlement",
           total_score=4.7, reviews_count=865, phone="+20 100 000 0007",
           url=_map("burger-1"), opening_hours=_hours("Open 24 hours")),
    _place("burger-2", "Demo Smash Corner", "burgers", FIFTH,
           category_name="Hamburger restaurant", address="Demo Park, Fifth Settlement",
           total_score=4.2, reviews_count=141, url=_map("burger-2")),
    _place("burger-3", "Demo Bun House", "burgers", FIFTH,
           category_name="Hamburger restaurant", url=_map("burger-3")),
    _place("koshary", "كشري التجربة", "egyptian", FIRST,
           category_name="Koshari restaurant", address="شارع تجريبي 2، التجمع الأول",
           total_score=4.4, reviews_count=410, phone="+20 100 000 0010",
           url=_map("koshary")),
    _place("cafe", "Demo Cafe Nile", "cafe", REHAB, category_name="Cafe",
           address="Demo Club Road, Al Rehab", total_score=3.9, reviews_count=52,
           url=_map("cafe"), temporarily_closed=True),
    # Location not resolved yet: searchable by name, never recommended by area.
    _place("unresolved", "Demo Corner Kitchen", "egyptian", None,
           category_name="Egyptian restaurant", total_score=4.0, reviews_count=33,
           url=_map("unresolved")),
)  # fmt: skip

_POS, _NEU, _NEG = (
    SentimentLabel.POSITIVE,
    SentimentLabel.NEUTRAL,
    SentimentLabel.NEGATIVE,
)


def _stored(text: str, label: SentimentLabel, confidence: float, unsure: bool):
    return SentimentPrediction(
        input_text=text, label=label, confidence=confidence, uncertain=unsure,
        model_id="mock-stored-predictions",
    )  # fmt: skip


def _reviews(
    key: str, *rows: tuple[int, str, SentimentLabel | None, bool]
) -> tuple[ReviewRecord, ...]:
    return tuple(
        ReviewRecord(
            review_id=f"mock-review-{key}-{n}",
            place_id=f"mock-{key}",
            original_rating=stars,
            published_at=f"2026-0{1 + n % 9}-15T12:00:00.000Z",
            text_raw=text,
            predicted_sentiment=(
                _stored(text, label, 0.55 if unsure else 0.92, unsure)
                if label is not None
                else None
            ),
        )
        for n, (stars, text, label, unsure) in enumerate(rows, 1)
    )


REVIEWS = {
    "mock-trattoria": _reviews(
        "trattoria",
        (5, "الباستا تحفة والخدمة سريعة [مراجعة تجريبية]", _POS, False),
        (5, "Great pizza and friendly staff [demo review]", _POS, False),
        (4, "المكان هادي والأكل حلو [مراجعة تجريبية]", _POS, False),
        (2, "We waited an hour for a cold pizza [demo review]", _NEG, False),
        (3, "عادي، مش وحش ومش مميز [مراجعة تجريبية]", _NEU, False),
        (3, "الأكل حلو بس السعر... مش عارف [مراجعة تجريبية]", _NEG, True),
    ),
    # No stored predictions: shows on-demand routing between sentiment models.
    "mock-grill-fifth": _reviews(
        "grill-fifth",
        (5, "الكباب ممتاز والريش طرية [مراجعة تجريبية]", None, False),
        (1, "الأكل وصل بارد وكان وحش [مراجعة تجريبية]", None, False),
        (5, "Really good kofta [demo review]", None, False),
        (2, "The salad was bad [demo review]", None, False),
        (4, "تجربة لطيفة [مراجعة تجريبية]", None, False),
    ),
    "mock-burger-1": _reviews(
        "burger-1",
        (5, "Good burger, worth it [demo review]", _POS, False),
        (4, "برجر جامد [مراجعة تجريبية]", _POS, False),
    ),
    "mock-koshary": _reviews(
        "koshary", (5, "أحسن كشري [مراجعة تجريبية]", _POS, False)
    ),
}


class DemoRecommendationService:
    """In-memory stand-in for Eyad's module with the same observable behaviour."""

    is_mock = True

    def __init__(self) -> None:
        self._places = {place.place_id: place for place in RESTAURANTS}

    def recommend_restaurants(
        self, location_id: str, cuisine_id: str | None = None, top_k: int = 5
    ) -> RecommendationResponse:
        request = RecommendationRequest(location_id, cuisine_id, top_k)

        def failed(
            status: ResponseStatus, code: ErrorCode, field: str
        ) -> RecommendationResponse:
            error = ErrorDetail(code, f"Invalid {field}", field)
            return RecommendationResponse(request, status, error=error)

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            return failed(ResponseStatus.INVALID_INPUT, ErrorCode.INVALID_INPUT, "top_k")
        if location_id not in {o.location_id for o in LOCATIONS}:
            return failed(
                ResponseStatus.UNSUPPORTED, ErrorCode.UNSUPPORTED_LOCATION, "location_id"
            )
        if cuisine_id is not None and cuisine_id not in {o.cuisine_id for o in CUISINES}:
            return failed(
                ResponseStatus.UNSUPPORTED, ErrorCode.UNSUPPORTED_CUISINE, "cuisine_id"
            )
        matches = [
            place
            for place in RESTAURANTS
            if place.location_id == location_id
            and cuisine_id in (None, place.cuisine_id)
        ][:top_k]
        return RecommendationResponse(
            request,
            ResponseStatus.SUCCESS,
            tuple(
                RecommendationItem(place, rank, 1.0 / rank)
                for rank, place in enumerate(matches, 1)
            ),
        )

    def get_restaurant_details(self, place_id: str) -> RestaurantRecord:
        if place_id not in self._places:
            raise NotFoundError(
                ErrorCode.PLACE_NOT_FOUND, "Unknown place_id", field="place_id"
            )
        return self._places[place_id]

    def get_restaurant_reviews(
        self, place_id: str, limit: int | None = None
    ) -> tuple[ReviewRecord, ...]:
        self.get_restaurant_details(place_id)
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 0
        ):
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT, "Invalid limit", field="limit"
            )
        return REVIEWS.get(place_id, ())[:limit]

    def get_supported_locations(self) -> tuple[LocationOption, ...]:
        return LOCATIONS

    def get_supported_cuisines(
        self, location_id: str | None = None
    ) -> tuple[CuisineOption, ...]:
        if location_id is None:
            return CUISINES
        self._check_location(location_id)
        present = {p.cuisine_id for p in RESTAURANTS if p.location_id == location_id}
        return tuple(o for o in CUISINES if o.cuisine_id in present)

    def search_restaurants(
        self, name: str, location_id: str | None = None
    ) -> tuple[RestaurantRecord, ...]:
        if not isinstance(name, str) or not name.strip():
            raise InvalidInputError(
                ErrorCode.INVALID_INPUT, "name must not be empty", field="name"
            )
        if location_id is not None:
            self._check_location(location_id)
        wanted = " ".join(t.norm for t in tokenize(name))
        return tuple(
            place
            for place in RESTAURANTS
            if wanted
            and wanted in " ".join(t.norm for t in tokenize(place.title))
            and location_id in (None, place.location_id)
        )

    @staticmethod
    def _check_location(location_id: str) -> None:
        if location_id not in {o.location_id for o in LOCATIONS}:
            raise UnsupportedIdentifierError(
                ErrorCode.UNSUPPORTED_LOCATION, "Unsupported location_id",
                field="location_id",
            )  # fmt: skip


class KeywordSentiment:
    """Tiny mock: enough to exercise routing, useless as a real model."""

    def __init__(self, model_id: str, positive: str, negative: str) -> None:
        self._model_id = model_id
        self._positive = positive.split()
        self._negative = negative.split()

    def predict_sentiment(self, text: str) -> SentimentPrediction:
        good = any(word in text for word in self._positive)
        bad = any(word in text for word in self._negative)
        label = _NEU if good == bad else _POS if good else _NEG
        return SentimentPrediction(
            input_text=text, label=label, confidence=0.5 if good == bad else 0.9,
            uncertain=good == bad, model_id=self._model_id,
        )  # fmt: skip

    def predict_batch(self, texts: Sequence[str]) -> tuple[SentimentPrediction, ...]:
        return tuple(self.predict_sentiment(text) for text in texts)


def build_arabic_sentiment(context: BuildContext) -> KeywordSentiment:
    del context
    return KeywordSentiment("mock-sentiment-ar", "ممتاز حلو تحفة جامد", "وحش بارد زبالة")


def build_shared_sentiment(context: BuildContext):  # noqa: ANN201
    """Reuses the team's fixture so behaviour matches the other branches."""
    del context
    from ...tests.fixtures import MockSentimentService

    return MockSentimentService()
