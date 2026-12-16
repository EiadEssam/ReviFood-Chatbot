-- REVI_FOOD recommendation database (owner: Eyad).
-- Built by build_database.py from the source files; never edited by hand.
-- Identifiers are the exact source values: placeId -> place_id, reviewId -> review_id.

PRAGMA foreign_keys = ON;

-- One row per source file read during a build: what was read and what was kept.
CREATE TABLE source_files (
    source_key      TEXT PRIMARY KEY,   -- short name used in other tables
    path            TEXT NOT NULL,      -- path relative to the repository root
    sha256          TEXT NOT NULL,      -- fingerprint of the exact file that was read
    rows_read       INTEGER NOT NULL,
    rows_inserted   INTEGER NOT NULL,
    rows_skipped    INTEGER NOT NULL,
    notes           TEXT
);

-- The normalized cuisine list (cuisine taxonomy, cuisines.py).
CREATE TABLE cuisines (
    cuisine_id              TEXT PRIMARY KEY,
    display_name            TEXT NOT NULL,
    display_name_ar         TEXT NOT NULL,
    source_category_names   TEXT NOT NULL,  -- JSON list of the raw Google categories mapped to it
    sort_order              INTEGER NOT NULL
);

-- One row per Google Maps place (restaurant branch).
CREATE TABLE restaurants (
    place_id                TEXT PRIMARY KEY,
    title                   TEXT NOT NULL,
    category_name           TEXT,           -- exact raw Google category (not a cuisine id)
    categories_json         TEXT,           -- all raw Google categories, JSON list
    address                 TEXT,
    street                  TEXT,
    neighborhood            TEXT,
    city                    TEXT,
    postal_code             TEXT,
    plus_code               TEXT,
    located_in              TEXT,           -- e.g. the mall it is inside
    latitude                REAL,
    longitude               REAL,
    total_score             REAL,           -- Google rating (1-5), NULL when missing
    reviews_count           INTEGER,        -- number of Google ratings, NULL when missing
    one_star                INTEGER,        -- Google rating distribution
    two_star                INTEGER,
    three_star              INTEGER,
    four_star               INTEGER,
    five_star               INTEGER,
    price                   TEXT,
    phone                   TEXT,
    website                 TEXT,
    url                     TEXT,           -- Google Maps link
    menu                    TEXT,
    description             TEXT,
    permanently_closed      INTEGER,        -- 0/1, NULL when missing
    temporarily_closed      INTEGER,
    opening_hours_json      TEXT,           -- JSON list of {day, hours}
    popular_times_json      TEXT,           -- JSON {day: [{hour, occupancy_percent}]}
    reviews_tags_json       TEXT,           -- Google review keywords with counts, JSON
    additional_info_json    TEXT,           -- service options, amenities, JSON
    scraped_at              TEXT,
    source_area             TEXT NOT NULL,  -- exact source area label
    source_file             TEXT NOT NULL REFERENCES source_files(source_key),
    city_clean              TEXT,           -- manual correction of city (data/city_corrections.csv); NULL = not reviewed
    is_recommendable        INTEGER NOT NULL DEFAULT 1,  -- 0 = never shown in recommendations (reviews still available)
    exclusion_reason        TEXT,           -- why is_recommendable = 0: food_court, no_google_rating, too_few_ratings, closed
    location_id             TEXT,           -- fifth_settlement / first_settlement / al_rehab; NULL = unresolved (locations.py)
    location_evidence       TEXT,           -- why: text, search_area, nearby_restaurants, or the reason it is unresolved
    cuisine_id              TEXT REFERENCES cuisines(cuisine_id),  -- normalized cuisine (cuisines.py); NULL = not mapped
    cuisine_evidence        TEXT,           -- why: category, name, secondary_category, fast_food, or why it is NULL
    is_fast_food            INTEGER         -- 1 = fast-food place, whatever its cuisine (Google category or chain)
);

-- One row per Google review, with or without text.
CREATE TABLE reviews (
    review_id                   TEXT PRIMARY KEY,
    place_id                    TEXT NOT NULL REFERENCES restaurants(place_id),
    original_rating             INTEGER,        -- stars 1-5
    weak_label                  TEXT,           -- from stars: 1-2 negative, 3 neutral, 4-5 positive
    published_at                TEXT,
    has_text                    INTEGER NOT NULL,
    text_raw                    TEXT,
    original_language           TEXT,           -- language reported by Google
    text_translated             TEXT,
    response_from_owner_text    TEXT,
    likes_count                 INTEGER,
    review_origin               TEXT,
    visited_in                  TEXT,
    detailed_rating_json        TEXT,           -- Google sub-ratings (Food / Service / Atmosphere)
    review_context_json         TEXT,           -- e.g. meal type, price per person
    -- processed text from the shared preprocessing pipeline (NULL when not processed)
    text_clean                  TEXT,
    text_emoji_text             TEXT,
    text_model                  TEXT,
    text_final                  TEXT,
    text_tfidf                  TEXT,
    language                    TEXT,           -- pipeline language tag: ar, en, mixed, arabizi, none, other
    has_elongation              INTEGER,
    n_words                     INTEGER,
    n_tokens                    INTEGER,
    is_duplicate                INTEGER,
    is_near_duplicate           INTEGER,
    usable                      INTEGER,
    split                       TEXT,           -- train / val / test / excluded (Milestone 1 split)
    data_source                 TEXT NOT NULL,  -- which collection the review came from
    source_file                 TEXT NOT NULL REFERENCES source_files(source_key),
    processed_from              TEXT REFERENCES source_files(source_key)
);

-- Sentiment labels that did not come from stars, kept with their provenance.
-- A review can have several labels from different sources; none overwrites another.
CREATE TABLE review_labels (
    review_id       TEXT NOT NULL REFERENCES reviews(review_id),
    label           TEXT NOT NULL CHECK (label IN ('negative', 'neutral', 'positive', 'unclear')),
    label_type      TEXT NOT NULL CHECK (label_type IN ('human', 'ai_assisted')),
    label_source    TEXT NOT NULL REFERENCES source_files(source_key),
    confidence      TEXT,           -- annotator confidence when recorded (sure / unsure)
    notes           TEXT,
    PRIMARY KEY (review_id, label_source)
);

-- Model predictions from the sentiment module (empty until Yassin delivers them).
CREATE TABLE sentiment_predictions (
    review_id       TEXT NOT NULL REFERENCES reviews(review_id),
    place_id        TEXT NOT NULL REFERENCES restaurants(place_id),
    sentiment_label TEXT NOT NULL CHECK (sentiment_label IN ('negative', 'neutral', 'positive')),
    confidence      REAL,
    is_uncertain    INTEGER NOT NULL DEFAULT 0,
    p_negative      REAL,
    p_neutral       REAL,
    p_positive      REAL,
    model_version   TEXT NOT NULL,
    imported_at     TEXT NOT NULL,
    PRIMARY KEY (review_id, model_version)
);

CREATE INDEX idx_reviews_place ON reviews(place_id);
CREATE INDEX idx_restaurants_area ON restaurants(source_area);
CREATE INDEX idx_restaurants_location ON restaurants(location_id);
CREATE INDEX idx_restaurants_cuisine ON restaurants(cuisine_id);
CREATE INDEX idx_restaurants_recommendable ON restaurants(is_recommendable);
CREATE INDEX idx_predictions_place ON sentiment_predictions(place_id);

-- Per restaurant and model version: the predictions the ranking may use.
-- Trusted = positive or negative with is_uncertain = 0 (sentiment team rule);
-- neutral and uncertain predictions are counted but never used for ranking.
CREATE VIEW restaurant_sentiment AS
SELECT
    place_id,
    model_version,
    SUM(is_uncertain = 0 AND sentiment_label = 'positive') AS trusted_positive,
    SUM(is_uncertain = 0 AND sentiment_label = 'negative') AS trusted_negative,
    SUM(is_uncertain = 0 AND sentiment_label IN ('positive', 'negative')) AS trusted_reviews,
    SUM(NOT (is_uncertain = 0 AND sentiment_label IN ('positive', 'negative'))) AS excluded_predictions,
    COUNT(*) AS predictions
FROM sentiment_predictions
GROUP BY place_id, model_version;
