# Recommendation functions and ranking

The six functions of the shared `RecommendationService` contract, implemented on
`revifood.db`. Owner: Eyad.

## Use them

Build the database once (after every data change):

```
py -m Milestone3.recommendation.database.build_database
```

Then, from any module:

```python
from Milestone3 import recommendation as rec

response = rec.recommend_restaurants("fifth_settlement", "pizza", top_k=5)
for item in response.items:
    print(item.rank, item.restaurant.title, item.restaurant.total_score, item.restaurant.url)
```

The module-level functions share one `SQLiteRecommendationService`. To use another
database file, set the environment variable `REVIFOOD_DB`, or create
`SQLiteRecommendationService(db_path, config)` yourself; it satisfies the
`RecommendationService` protocol, so the chatbot can receive it in place of the mock.
The database is opened read-only and every call closes its connection.

## The six functions

| Function | Returns | Rules |
| --- | --- | --- |
| `recommend_restaurants(location_id, cuisine_id=None, top_k=5)` | `RecommendationResponse` | Never raises. Recommendable restaurants only, in that location, best first. `top_k` not a positive integer → `invalid_input`. Unknown location or cuisine ID → `unsupported`. Valid filter, no match → `success` with no items. Database problem → `internal_error`. |
| `get_restaurant_details(place_id)` | `RestaurantRecord` | Any restaurant, recommendable or not. Unknown ID → `NotFoundError`. |
| `get_restaurant_reviews(place_id, limit=None)` | `tuple[ReviewRecord, ...]` | Written reviews first, newest first, then rating-only reviews. Each review carries its stars, `weak_label`, `human_label` (human text label only) and `predicted_sentiment` (from the sentiment module) separately. Known place without reviews → `()`. Unknown ID → `NotFoundError`. |
| `get_supported_locations()` | `tuple[LocationOption, ...]` | `fifth_settlement`, `first_settlement`, `al_rehab`. |
| `get_supported_cuisines(location_id=None)` | `tuple[CuisineOption, ...]` | Only cuisines with at least one recommendable restaurant (in that location), in taxonomy order. Unknown location → `UnsupportedIdentifierError`. |
| `search_restaurants(name, location_id=None)` | `tuple[RestaurantRecord, ...]` | Every restaurant whose name contains the search text after normalization (case, accents, apostrophes, Arabic letter forms: أ/إ/آ → ا, ى → ي, ة → ه). Includes not-recommendable places. Several results = several branches or similar names: the chatbot asks which one. If nothing contains it, the closest names by Levenshtein distance are returned (5-7 letters: one mistake; 8 or more: two; same first letter). No match → `()`. Empty name → `InvalidInputError`. |

Filters:

- A location filter only matches restaurants whose `location_id` was resolved;
  the 37 unresolved restaurants never match a location, but can be found by name.
- `cuisine_id = "fast_food"` matches every fast-food place (`is_fast_food`), so
  McDonald's appears under both `burgers` and `fast_food`.
- Missing values stay `None`; nothing is guessed. `RestaurantRecord.city` shows
  the hand-corrected city when one exists.

Extra, outside the contract: `get_service().get_sentiment_summary(place_id)` gives
the trusted positive and negative review counts of one restaurant (for a reply
such as "most reviews are positive"), and `explain_ranking(location_id, cuisine_id)`
gives every candidate with the parts of its score.

## Ranking

Default method: **hybrid** (`ranking.py`, `RankingConfig`).

1. **Bayesian rating.** The Google rating is pulled towards a cautious prior so a
   place with few ratings cannot jump to the top:

   `bayes = (v × R + m × C) / (v + m)`

   R = Google rating, v = number of Google ratings, m = 100 (about the median
   number of ratings, 134), C = 4.0, the 25th-percentile rating of recommendable
   restaurants. With the plain mean (4.27) as C, a 3.6 from 8 ratings ranked above
   a 4.2 from 644 ratings; with the 25th percentile it does not.

2. **Sentiment (sentiment team rules).** Only *trusted* predictions count:
   positive or negative with `is_uncertain = 0`. Neutral and uncertain
   predictions are ignored. If a restaurant has at least 3 trusted reviews:

   - `p0 = (bayes − 1) / 4`: the share of positive reviews the rating implies;
   - `p = (positive + 2 × p0) / (trusted + 2)`: the observed share, smoothed towards p0;
   - `sentiment = 1 + 4 × p`: back on the 1–5 scale;
   - `score = 0.7 × bayes + 0.3 × sentiment`.

   Smoothing towards the place's own rating means sentiment moves a score only
   when the reviews disagree with the rating: mostly positive reviews raise it,
   negative ones lower it. With fewer than 3 trusted reviews the score is the
   Bayesian rating alone, so the original rating decides.

3. **Ties:** more Google ratings first, then title, then `place_id`.

`RecommendationItem.score` is this score rounded to 4 decimals, on the 1–5 scale.

### Settings

All in `RankingConfig`: `method` (`raw`, `bayesian`, `hybrid`), `prior_ratings`
(m = 100), `prior_quantile` (0.25), `sentiment_weight` (0.3), `min_trusted` (3),
`sentiment_prior_reviews` (2). The sentiment team proposed `min_trusted = 3`.

### Comparison

```
py -m Milestone3.recommendation.compare_rankings
```

runs every location × cuisine query with the raw rating, the Bayesian rating,
the hybrid (w = 0.3) and a hybrid with w = 0.5, and writes
`docs/RANKING_COMPARISON.md`: top-5 overlap between methods, how often they agree
on the first place, and example lists side by side.

Main findings on the current data (56 queries):

- Raw and Bayesian agree on the first restaurant in only 33 of 56 queries: the
  raw rating puts places with a 5.0 from a handful of ratings on top (for example
  four 5.0 places with 12–48 ratings head the Al Rehab list).
- Sentiment changes the order mostly inside the top 5 (Bayesian vs hybrid: 88%
  overlap, same first place in 45 of 56). Places with mixed reviews drop
  (Pizza '88, 3 positive / 3 negative, leaves the Fifth Settlement pizza top 5),
  and consistently praised places rise.
- 64% of the restaurants in the hybrid top lists have enough trusted reviews for
  sentiment to count; the others are ranked by their rating alone.

## Known limits

- Sentiment covers 299 of 536 recommendable restaurants (283 with ≥ 3 trusted
  reviews); the review collection targeted a subset of places.
- Prediction confidence is not calibrated (sentiment module note), so only the
  trusted/untrusted split is used, not the confidence value.
- Branches of a chain are separate restaurants, so two branches can both appear
  in one top 5 (for example the two Ibn Al Sham branches in Al Rehab).
- Location comes from Google data. "Pizza Hut | Americana Plaza Zayed" is listed
  in Fifth Settlement: its name says Zayed, but its coordinates and address are in
  New Cairo, so it was kept.
