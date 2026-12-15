# Milestone 3 Integration Contract

## Source of truth

The contracts in `contracts/` are derived from the current repository files:

- `Milestone1/restaurants_metadata_clean.xlsx`
- `Milestone1/reviews_clean Yas.csv`
- `fifth-settlement-discovery.json`
- `Rehab-discovery.json`
- `Reviews fifth settlment.json`
- `Rehab_first settlment review.json`

No field or category is added merely to make the interface look complete.
Missing source values remain `None`. Empty collections are used only for
source collections that are genuinely absent or empty.

## Canonical identifiers

- `place_id` is the exact source `placeId`; it is case-sensitive and
  unchanged.
- `review_id` is the exact source `reviewId`; it is case-sensitive and
  unchanged.
- `source_area` is the exact source `area` label. The current cleaned
  dataset contains `Fifth Settlement` and the combined
  `Rehab/First Settlement` label.
- `location_id` is a normalized project identifier owned by Eyad:
  - `fifth_settlement`
  - `first_settlement`
  - `al_rehab`
- `category_name` is the exact raw source `categoryName`. It is not a
  normalized cuisine ID.
- `cuisine_id` is an Eyad-owned normalized taxonomy identifier. The
  taxonomy is not defined by the current dataset.

The source contains 90 exact cuisine labels. The full observed set is:

```text
American restaurant
Angler fish restaurant
Arab restaurant
Argentinian restaurant
Asian fusion restaurant
Asian restaurant
Authentic Japanese restaurant
Bakery
Bar
Barbecue restaurant
Bistro
Brasserie
Breakfast restaurant
Brunch restaurant
Buffet restaurant
Cafe
Cafeteria
Caterer
Chicken restaurant
Chicken shop
Chinese restaurant
Coffee roastery
Coffee shop
Coffee stand
Coffee store
Convenience store
Country food restaurant
Creperie
Delivery Restaurant
Dessert shop
Donut shop
East African restaurant
Eclectic restaurant
Egyptian restaurant
Falafel restaurant
Family restaurant
Fast food restaurant
Fine dining restaurant
Fish & chips restaurant
Fish store
Food court
French restaurant
Fusion restaurant
Gas station
Grill
Grocery store
Hamburger restaurant
Health food restaurant
Ice cream shop
Indian restaurant
Italian restaurant
Izakaya restaurant
Japanese confectionery shop
Japanese restaurant
Juice shop
Kebab shop
Kofta restaurant
Koshari restaurant
Lebanese restaurant
Lounge bar
Market
Mediterranean restaurant
Mexican restaurant
Middle Eastern restaurant
Nut store
Offal barbecue restaurant
Palestinian restaurant
Pancake restaurant
Patisserie
Pizza Takeout
Pizza restaurant
Ramen restaurant
Restaurant
Sandwich shop
Seafood donburi restaurant
Seafood market
Seafood restaurant
Shawarma restaurant
Shopping mall
Soup kitchen
Steak house
Sushi restaurant
Sushi takeaway
Syrian restaurant
Takeout Restaurant
Toast restaurant
Turkish restaurant
Western restaurant
Wok restaurant
Yemeni restaurant
```

Eyad owns the cuisine taxonomy and the mapping from raw `category_name` values
to normalized `cuisine_id` values. Ali must consume the same taxonomy through
`get_supported_cuisines(location_id)` and `recommend_restaurants`.

The source category list above is raw source evidence only. It must not be
treated as canonical cuisine IDs.

## Location resolution

The project intends to support Fifth Settlement, First Settlement, and Al Rehab.
The existing cleaned dataset has a combined `Rehab/First Settlement` source
area. That label cannot safely assign a restaurant to either First Settlement
or Al Rehab.

Eyad owns location resolution. Eyad may resolve a source area using a
documented restaurant-level evidence rule, such as coordinates and a verified
location gazetteer. Until a restaurant has a resolved normalized `location_id`,
it must remain `None`; the exact `source_area` is preserved.

No contract or fixture may infer `first_settlement` or `al_rehab` from the
combined `Rehab/First Settlement` label alone.

## Restaurant contract

`RestaurantRecord`:

- Required: `place_id: str`, `title: str`.
- Optional: `category_name: str | None`, `categories: tuple[str, ...]`,
  `cuisine_id: str | None`,
  `address: str | None`, `city: str | None`,
  `location: GeoLocation | None`, `total_score: float | None`,
  `reviews_count: int | None`,
  `reviews_distribution: ReviewsDistribution | None`,
  `price: str | None`, `phone: str | None`, `website: str | None`,
  `url: str | None`, `permanently_closed: bool | None`,
  `temporarily_closed: bool | None`, `located_in: str | None`,
  `opening_hours: tuple[OpeningHoursEntry, ...]`,
  `menu: str | None`,
  `popular_times_histogram: Mapping[str, tuple[PopularTimesEntry, ...]]`,
  `scraped_at: str | None`, `neighborhood: str | None`,
  `street: str | None`, `description: str | None`,
  `source_file: str | None`, `latitude: float | None`,
  `longitude: float | None`, `has_menu: bool | None`,
  `has_opening_hours: bool | None`,
  `has_popular_times: bool | None`,
  `has_reviews_distribution: bool | None`,
  `source_area: str | None`, `location_id: str | None`.

Source mapping:

| Source field | Contract field |
| --- | --- |
| `placeId` | `place_id` |
| `title` | `title` |
| `categoryName` | `category_name` |
| `categories` | `categories` |
| (Eyad taxonomy) | `cuisine_id` |
| `totalScore` | `total_score` |
| `reviewsCount` | `reviews_count` |
| `reviewsDistribution` | `reviews_distribution` |
| `permanentlyClosed` | `permanently_closed` |
| `temporarilyClosed` | `temporarily_closed` |
| `openingHours` | `opening_hours` |
| `popularTimesHistogram` | `popular_times_histogram` |
| `scrapedAt` | `scraped_at` |
| `source_file` | `source_file` |
| `area` | `source_area` |
| `has_menu` | `has_menu` |
| `has_opening_hours` | `has_opening_hours` |
| `has_popular_times` | `has_popular_times` |
| `has_reviews_distribution` | `has_reviews_distribution` |

All other source fields have the same snake_case name.

## Review contract

`ReviewRecord`:

- Required: `review_id: str`, `place_id: str`.
- Optional: `title`, `source_area`, `location_id`, `original_rating`,
  `published_at`,
  `text_raw`, `text_clean`, `text_emoji_text`, `text_model`, `text_final`,
  `text_tfidf`, `original_language`, `language`, `weak_label`,
  `human_label`, `predicted_sentiment`, `has_elongation`, `n_words`,
  `n_tokens`, `is_duplicate`, `is_near_duplicate`, `usable`, `split`,
  `response_from_owner_text`, `text_translated`.

Source mapping:

| Source field | Contract field |
| --- | --- |
| `reviewId` | `review_id` |
| `placeId` | `place_id` |
| `stars` | `original_rating` |
| `publishedAtDate` | `published_at` |
| `text` / `text_raw` | `text_raw` |
| `originalLanguage` | `original_language` |
| `sentiment` | `weak_label` |
| `textTranslated` | `text_translated` |
| `responseFromOwnerText` | `response_from_owner_text` |

The source `sentiment` column is a weak label, not a human label.
`human_label` does not exist in the main cleaned dataset and remains `None`.
`predicted_sentiment` is a separate `SentimentPrediction` object.

Milestone2 has two annotation-related files with different statuses:

- `neutral_train_only_candidates.csv` contains 83 AI-assisted suggested
  sentiment candidates. All rows are marked
  `candidate_needs_label_review`; 25 have `review_required=yes` and 58 have
  `review_required=no`. They are not independent human annotations.
- `final_test_error_analysis_25_confirmed.xlsx` contains 25 cases whose
  `Manual verification` column is `Confirmed`. It has no reviewer correction
  column values. Its sheet note says categories and explanations are
  AI-assisted proposals that must be validated manually before submission.
  It is a human-confirmed error-analysis annotation set, not an independent
  human sentiment label set.

The main cleaned dataset, the candidate CSV, and the error workbook therefore
do not provide a gold `human_label` column.

Weak label mapping:

- 1-2 stars -> `negative`
- 3 stars -> `neutral`
- 4-5 stars -> `positive`

Observed cleaned `language` values: `ar`, `en`, `mixed`, `arabizi`, `none`,
`other`. Observed cleaned `split` values: `train`, `val`, `test`, `excluded`.

## Sentiment prediction contract

`SentimentPrediction`:

- Required: `input_text: str`, `label: SentimentLabel`.
- Optional: `confidence: float | None`, `uncertain: bool`,
  `probabilities: Mapping[SentimentLabel, float]`,
  `model_id: str | None`, `preprocessed_text: str | None`.

Yassin owns preprocessing. The sentiment module must not require the
recommendation or chatbot modules.

`label` is always required. `uncertain=True` means the prediction is not
confident enough for an unconditional downstream decision; downstream
modules must not reinterpret it as a different label. `confidence=None`
means the model did not provide confidence, not that the label is missing.
The model owns the uncertainty threshold.

## Recommendation contract

`RecommendationRequest`:

- Required: `location_id: str`.
- Optional: `cuisine_id: str | None`.
- `top_k: int = 5`.

`RecommendationResponse`:

- `request: RecommendationRequest`
- `status: ResponseStatus`
- `items: tuple[RecommendationItem, ...]`
- `error: ErrorDetail | None`

Behavior:

- Invalid `top_k` returns `status=invalid_input` and an `ErrorDetail`.
- Unsupported `location_id` or `cuisine_id` returns
  `status=unsupported` and an `ErrorDetail`.
- A valid filter with no matching records returns `status=success` and an
  empty `items` tuple.
- `get_restaurant_details` raises `NotFoundError` for an unknown exact
  `place_id`.
- `get_restaurant_reviews` raises `NotFoundError` for an unknown exact
  `place_id`; a known place with no reviews returns an empty tuple.
- `search_restaurants` returns zero, one, or multiple exact/normalized
  matches. An empty tuple means no match. Multiple records mean ambiguity;
  the chatbot must ask for clarification rather than choosing silently.

Public interface:

```python
recommend_restaurants(location_id, cuisine_id=None, top_k=5)
get_restaurant_details(place_id)
get_restaurant_reviews(place_id, limit=None)
get_supported_locations()
get_supported_cuisines(location_id=None)
search_restaurants(name, location_id=None)
```

Output types:

- `recommend_restaurants` -> `RecommendationResponse`
- `get_restaurant_details` -> `RestaurantRecord`
- `get_restaurant_reviews` -> `tuple[ReviewRecord, ...]`
- `get_supported_locations` -> `tuple[LocationOption, ...]`
- `get_supported_cuisines` -> `tuple[CuisineOption, ...]`
- `search_restaurants` -> `tuple[RestaurantRecord, ...]`

## NLU and chatbot contract

`NLUResult` contains `intent`, optional location/cuisine/restaurant slots,
optional confidence, missing fields, ambiguities, status, and error.

`ConversationState` contains `session_id`, history, current location/cuisine,
pending intent, turn count, and metadata.

Public interface:

```python
understand_query(message, conversation_state)
process_message(message, conversation_state)
```

Output types:

- `understand_query` -> `NLUResult`
- `process_message` -> `ChatbotResponse`

The interface-level intent values are `recommend`, `details`, `reviews`,
`locations`, `cuisines`, `search`, and `unknown`. They are not dataset
categories.

## Status and error handling

`ResponseStatus` values:

- `success`
- `partial`
- `invalid_input`
- `unsupported`
- `not_found`
- `internal_error`
- `not_implemented`

`ErrorCode` values:

- `invalid_input`
- `empty_text`
- `unsupported_location`
- `unsupported_cuisine`
- `place_not_found`
- `review_not_found`
- `not_implemented`
- `internal_error`

`ErrorDetail` contains `code`, `message`, optional `field`, and optional
scalar details. Public module stubs raise `NotImplementedError`. Concrete
implementations should raise `InvalidInputError`,
`UnsupportedIdentifierError`, or `NotFoundError` for contract failures.

`recommend_restaurants` is the exception to direct-exception behavior:
invalid filters and unsupported identifiers are represented in
`RecommendationResponse.status` and `RecommendationResponse.error`.

## Integration expectations

- The foundation uses only the Python standard library.
- `contracts/` is shared and must not be changed by one owner without
  agreement from the others.
- The sentiment module owns all preprocessing.
- The recommendation module owns database access and ranking.
- The chatbot module owns NLU and conversation management.
- The chatbot depends on protocols, not concrete implementations.
- Feature branches must preserve these signatures and canonical identifiers.
- A feature branch must run the contract tests before integration.
