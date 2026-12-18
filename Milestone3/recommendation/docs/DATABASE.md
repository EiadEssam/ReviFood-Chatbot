# Recommendation database

Owner: Eyad. The database holds every restaurant and every review the project has collected, in one SQLite file that the recommendation engine reads.

## Build it

From the repository root:

```powershell
python -m Milestone3.recommendation.database.build_database
```

This writes `Milestone3/recommendation/data/revifood.db` in about one second. The file is rebuilt from scratch on every run and is ignored by Git (`recommendation/.gitignore`); commit the scripts, not the database. Rebuilding from the same source files gives identical contents.

Options: `--root <repo root>` and `--out <path to .db>`.

### The same build in plain SQL

`database/build_steps.sql` does the same build as nine SQL steps, for reading, teaching and checking. Each step ends with a check query and its expected count. It needs the `sqlite3` command-line tool (it uses `readfile()` and `.import`, which exist only there). From the repository root:

```powershell
sqlite3 Milestone3/recommendation/data/revifood_sql.db ".read Milestone3/recommendation/database/build_steps.sql"
```

Start from a new file each time. Both builds give the same restaurants, reviews and labels; the Python build also parses the Google sub-ratings into JSON, stores popular times, and records file fingerprints.

Tests (synthetic data, no real reviews):

```powershell
python -m unittest discover -s Milestone3/recommendation/tests -t . -v
```

## What goes in

| Source file | Becomes | Rows read | Rows stored |
| --- | --- | ---: | ---: |
| `fifth-settlement-discovery.json` | restaurants (`source_area` = Fifth Settlement) | 290 | 282 (8 not restaurants) |
| `Rehab-discovery.json` | restaurants (`source_area` = Rehab/First Settlement) | 394 | 391 (3 not restaurants) |
| `Reviews fifth settlment.json` | reviews, with and without text | 2,240 | 2,180 (60 belong to removed places) |
| `Rehab_first settlment review.json` | reviews, with and without text | 3,880 | 3,880 |
| `enrichment_cleaned.csv` | new reviews from the Milestone 3 enrichment | 2,072 | 2,072 |
| `Milestone1/reviews_clean Yas.csv` | processed text for the original written reviews | 2,855 | 2,834 attached |
| `Milestone3/data/reviews_clean_relabeled.csv` | human text labels | 173 relabeled | 172 |
| `final_development.csv` | AI-assisted labels | 356 annotated | 356 |
| `Milestone2/neutral_train_only_candidates.csv` | AI-assisted labels | 83 | 61 (22 reviews are not in the database) |
| `Milestone3/recommendation/data/city_corrections.csv` | manual city corrections (`city_clean`) | 673 | only filled rows |
| `Milestone3/sentiment/sentiment_predictions.csv` | sentiment model predictions (`revifood-sentiment-v1`) | 4,487 | 4,470 (17 belong to removed places) |

Result: **673 restaurants (536 recommendable), 8,132 reviews** (4,906 with text, 3,226 star rating only), **589 extra labels**, **4,470 sentiment predictions** (3,867 trusted), 0 duplicate IDs, 0 reviews without a restaurant.

## Cleaning rules (team decision, 2026-12-15)

Raw values are never changed. Cleaning either leaves a place out or adds a column that says how it may be used.

**1. Places that are not restaurants are removed, with their reviews (11 places, 60 reviews).** Matched on the exact Google category: Gas station, Convenience store, Grocery store, Shopping mall, Market, Nut store, Fish store (2), Coffee roastery, Coffee store, Caterer. Places whose Google category is wrong but whose name shows a restaurant (two "Soup kitchen" places named مطعم, one "Seafood market" named مطعم) are kept.

**2. Some restaurants stay in the database but are never recommended.** Their reviews remain available. `is_recommendable = 0` and `exclusion_reason` gives the first matching reason:

| `exclusion_reason` | Rule | Restaurants |
| --- | --- | ---: |
| `closed` | permanently or temporarily closed | 0 |
| `food_court` | Google category "Food court" (a group of restaurants, not one) | 3 |
| `no_google_rating` | no Google rating or rating count | 42 |
| `too_few_ratings` | fewer than 5 Google ratings (`MIN_GOOGLE_RATINGS`) | 92 |

**3. Coordinates are kept as collected.** 28 places share Google's fallback point (30.008487, 31.428476); their coordinates are not reliable evidence of location.

**4. City is corrected by hand.** The raw `city` field has 18 spellings and some wrong values (for example "Nasr City" inside the Fifth Settlement cluster). `data/city_corrections.csv` lists the 20 restaurants whose city is not one of Google's three main values (New Cairo 1, Second New Cairo, New Cairo 3), with the city most common among the 7 nearest restaurants as a hint, plus address, mall, coordinates and Maps link; a value typed in its `city_clean` column goes to `restaurants.city_clean` on the next build. Blank cells are ignored.

**5. Cafés and chain branches are kept.** Whether cafés are a supported cuisine is decided in the cuisine taxonomy; ranking decides how branches of one chain appear.

The first two review files and the first two restaurant files are required; the build stops if one is missing and leaves the previous database in place. The other sources are optional and are skipped with a warning.

## Tables

| Table | One row per | Key | Purpose |
| --- | --- | --- | --- |
| `restaurants` | Google Maps place | `place_id` | Facts the chatbot may show: name, category, address, coordinates, Google rating and rating count, star distribution, price, phone, Maps link, opening hours, closed flags |
| `reviews` | Google review | `review_id` | Stars, date, raw text, owner reply, Google sub-ratings (Food / Service / Atmosphere), processed text and Milestone 1 split |
| `review_labels` | label from a non-star source | (`review_id`, `label_source`) | Human and AI-assisted sentiment labels, each tagged with its type and source |
| `sentiment_predictions` | model prediction | (`review_id`, `model_version`) | Predictions from the sentiment module: label, confidence, `is_uncertain`, model version |
| `cuisines` | supported cuisine | `cuisine_id` | The cuisine list: English and Arabic display names and the raw Google categories mapped to each |
| `source_files` | source file read | `source_key` | What was read, how many rows were kept or skipped, and a SHA-256 fingerprint of the exact file |

The view `restaurant_sentiment` counts, per restaurant and model version, the *trusted* predictions (positive or negative with `is_uncertain = 0`) and the excluded ones (neutral or uncertain). The ranking reads it (see `RECOMMENDATION.md`).

`restaurants` also carries the cleaning columns `is_recommendable`, `exclusion_reason` and `city_clean` (see Cleaning rules). `restaurants.location_id` and `location_evidence` are filled by location resolution (`database/locations.py`, see `LOCATION_RESOLUTION.md`). `restaurants.cuisine_id` and `cuisine_evidence` are filled by the cuisine taxonomy (`database/cuisines.py`, see `CUISINE_TAXONOMY.md`), and the `cuisines` table holds the 19 supported cuisines.

## Merge rules

1. **Identifiers are never changed.** `place_id` is the exact source `placeId`; `review_id` is the exact source `reviewId`.
2. **No duplicates, nothing overwritten.** `place_id` and `review_id` are primary keys. When a review ID is already stored, the later source is skipped and counted. Original reviews are loaded first, so the enrichment can never replace an original review.
3. **Every review belongs to a known restaurant.** A review whose `place_id` is not among the restaurants is skipped and counted; a foreign-key check runs after every build.
4. **Raw values are kept as collected.** `source_area` is the exact area label, `category_name` the exact Google category, `text_raw` the review text exactly as Google returned it. Missing values are NULL.
5. **Four kinds of sentiment stay separate:**
   - `original_rating`: the stars;
   - `weak_label`: derived from stars for every review with one rule (1-2 negative, 3 neutral, 4-5 positive);
   - `review_labels`: labels read from text, each marked `human` or `ai_assisted`;
   - `sentiment_predictions`: model outputs, each with its model version.
6. **Predictions are joined on `review_id` and `place_id`.** A prediction is stored only when its review is in the database and belongs to the same place, its label is negative / neutral / positive, and `is_uncertain` is 0 or 1. Anything else is skipped and counted in `source_files.notes`. Predictions never change stars, weak labels or text labels.
7. **No reviewer identity is stored.** Reviewer names, IDs, profile links, photos and review links are dropped.

## Data quality

Check the database after every build:

```
py -m Milestone3.recommendation.database.quality_check
```

33 checks across six dimensions (completeness, validity, consistency, uniqueness,
plausibility, coverage), each with a severity:

- **error**: breaks the chatbot or a team rule (for example a rating outside 1-5, a closed
  place that is recommendable, a prediction joined to the wrong place). Must be 0; the
  script exits with code 1 otherwise.
- **warning**: doubtful information could reach a user (duplicate listings, mangled phone
  numbers, missing area or cuisine). Review each one; `--strict` also fails on these.
- **info**: cosmetic or expected (title formatting, branches, `<br>` in review text).

Output: `docs/DATA_QUALITY_REPORT.md` (summary, completeness per field, examples) and
`data/quality_issues.csv` (every flagged row with its ID; generated, not committed).
To fix a warning, change the matching manual CSV (`location_manual.csv`,
`cuisine_manual.csv`, `city_corrections.csv`) or the build rule, rebuild, and run the
checks again. Raw values in the database are never edited by hand.

## Known gaps

- **Only 307 of 673 restaurants have reviews in the database** (305 with written reviews). The review collections targeted a subset of restaurants; the others can be ranked only by their Google rating and rating count.
- **The enrichment brings written reviews only.** Its 331 rating-only reviews and 261 reviews of 3 held-out test restaurants were removed by the sentiment pipeline before `enrichment_cleaned.csv` was written, so they are not here. Adding the raw enrichment exports would bring them in.
- **42 restaurants have no Google rating** (`total_score` and `reviews_count` are NULL); they are not recommendable.
- **Not every written review has a prediction.** The sentiment module scored the 4,487 usable reviews; 436 written reviews marked unusable or duplicate in Milestone 1 have none. 299 of the 536 recommendable restaurants have at least one trusted prediction, 283 have at least 3.
- **AI-assisted labels are not human labels.** In `final_development.csv` the `human_label` column holds annotations marked `annotation_provenance = ai_assisted`; they are stored as `ai_assisted`.
