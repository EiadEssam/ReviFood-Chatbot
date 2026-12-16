-- =====================================================================
-- REVI_FOOD database, built step by step in plain SQL (SQLite).
--
-- Same result as build_database.py, written out so each step can be run
-- and checked on its own. Run it from the repository root (the Project
-- folder) with the sqlite3 command-line tool:
--
--     sqlite3 Milestone3/recommendation/data/revifood_sql.db
--
-- then paste one step at a time, or run everything at once:
--
--     sqlite3 Milestone3/recommendation/data/revifood_sql.db ".read Milestone3/recommendation/database/build_steps.sql"
--
-- Start from an empty database file: delete revifood_sql.db first if it exists.
-- Lines starting with a dot (.read, .import, .mode) are sqlite3 tool commands,
-- not SQL; they only work in the sqlite3 tool.
-- =====================================================================


-- ---------------------------------------------------------------------
-- STEP 1. Create the empty tables
-- ---------------------------------------------------------------------
.read Milestone3/recommendation/database/schema.sql


-- ---------------------------------------------------------------------
-- STEP 2. Register the source files
-- Every restaurant and review row records which file it came from, so
-- the files must be listed first (the foreign keys require it).
-- ---------------------------------------------------------------------
INSERT INTO source_files (source_key, path, sha256, rows_read, rows_inserted, rows_skipped, notes) VALUES
 ('discovery_fifth_settlement',         'fifth-settlement-discovery.json',    '', 0, 0, 0, 'Google Maps places, Fifth Settlement'),
 ('discovery_rehab_first_settlement',   'Rehab-discovery.json',               '', 0, 0, 0, 'Google Maps places, Rehab/First Settlement'),
 ('reviews_raw_fifth_settlement',       'Reviews fifth settlment.json',       '', 0, 0, 0, 'Original review collection'),
 ('reviews_raw_rehab_first_settlement', 'Rehab_first settlment review.json',  '', 0, 0, 0, 'Original review collection'),
 ('reviews_enrichment_cleaned',         'enrichment_cleaned.csv',             '', 0, 0, 0, 'Milestone 3 enrichment, cleaned'),
 ('milestone1_reviews_clean',           'Milestone1/reviews_clean Yas.csv',   '', 0, 0, 0, 'Milestone 1 processed text'),
 ('labels_text_relabel',                'Milestone3/data/reviews_clean_relabeled.csv', '', 0, 0, 0, 'Human text labels'),
 ('labels_final_development',           'final_development.csv',              '', 0, 0, 0, 'AI-assisted labels'),
 ('labels_neutral_candidates',          'Milestone2/neutral_train_only_candidates.csv', '', 0, 0, 0, 'AI-assisted labels'),
 ('city_corrections',                   'Milestone3/recommendation/data/city_corrections.csv', '', 0, 0, 0, 'Manual city corrections');


-- ---------------------------------------------------------------------
-- STEP 3. Load the restaurants from the two discovery files
-- Places whose Google category is not a restaurant are left out (team
-- decision): their category is listed in the WHERE clause at the end.
-- readfile() reads the whole JSON file; json_each() turns its list into
-- one row per place; json_extract() pulls out each field. NULLIF(x, '')
-- turns an empty text field into a real NULL.
-- ---------------------------------------------------------------------
INSERT OR IGNORE INTO restaurants (
    place_id, title, category_name, categories_json, address, street, neighborhood,
    city, postal_code, plus_code, located_in, latitude, longitude, total_score,
    reviews_count, one_star, two_star, three_star, four_star, five_star, price,
    phone, website, url, menu, description, permanently_closed, temporarily_closed,
    opening_hours_json, reviews_tags_json, additional_info_json, scraped_at,
    source_area, source_file)
SELECT
    json_extract(p.value, '$.placeId'),
    NULLIF(json_extract(p.value, '$.title'), ''),
    NULLIF(json_extract(p.value, '$.categoryName'), ''),
    json_extract(p.value, '$.categories'),
    NULLIF(json_extract(p.value, '$.address'), ''),
    NULLIF(json_extract(p.value, '$.street'), ''),
    NULLIF(json_extract(p.value, '$.neighborhood'), ''),
    NULLIF(json_extract(p.value, '$.city'), ''),
    NULLIF(json_extract(p.value, '$.postalCode'), ''),
    NULLIF(json_extract(p.value, '$.plusCode'), ''),
    NULLIF(json_extract(p.value, '$.locatedIn'), ''),
    json_extract(p.value, '$.location.lat'),
    json_extract(p.value, '$.location.lng'),
    json_extract(p.value, '$.totalScore'),
    json_extract(p.value, '$.reviewsCount'),
    json_extract(p.value, '$.reviewsDistribution.oneStar'),
    json_extract(p.value, '$.reviewsDistribution.twoStar'),
    json_extract(p.value, '$.reviewsDistribution.threeStar'),
    json_extract(p.value, '$.reviewsDistribution.fourStar'),
    json_extract(p.value, '$.reviewsDistribution.fiveStar'),
    NULLIF(json_extract(p.value, '$.price'), ''),
    NULLIF(json_extract(p.value, '$.phone'), ''),
    NULLIF(json_extract(p.value, '$.website'), ''),
    NULLIF(json_extract(p.value, '$.url'), ''),
    NULLIF(json_extract(p.value, '$.menu'), ''),
    NULLIF(json_extract(p.value, '$.description'), ''),
    json_extract(p.value, '$.permanentlyClosed'),
    json_extract(p.value, '$.temporarilyClosed'),
    NULLIF(json_extract(p.value, '$.openingHours'), '[]'),
    NULLIF(json_extract(p.value, '$.reviewsTags'), '[]'),
    NULLIF(json_extract(p.value, '$.additionalInfo'), '{}'),
    NULLIF(json_extract(p.value, '$.scrapedAt'), ''),
    f.source_area,
    f.source_key
FROM (SELECT 'fifth-settlement-discovery.json' AS path, 'Fifth Settlement' AS source_area,
             'discovery_fifth_settlement' AS source_key
      UNION ALL
      SELECT 'Rehab-discovery.json', 'Rehab/First Settlement', 'discovery_rehab_first_settlement') AS f,
     json_each(CAST(readfile(f.path) AS TEXT)) AS p
WHERE json_extract(p.value, '$.placeId') IS NOT NULL
  AND COALESCE(json_extract(p.value, '$.categoryName'), '') NOT IN (
      'Gas station', 'Convenience store', 'Grocery store', 'Shopping mall', 'Market',
      'Nut store', 'Fish store', 'Coffee roastery', 'Coffee store', 'Caterer');

-- Check: expect 673 (684 places minus 11 that are not restaurants)
SELECT 'restaurants', COUNT(*) FROM restaurants;


-- ---------------------------------------------------------------------
-- STEP 3b. Mark restaurants that must never be recommended
-- They stay in the database with their reviews. The first matching reason
-- wins: closed, food court, no Google rating, fewer than 5 Google ratings.
-- ---------------------------------------------------------------------
UPDATE restaurants SET is_recommendable = 0, exclusion_reason = 'closed'
 WHERE is_recommendable = 1 AND (permanently_closed = 1 OR temporarily_closed = 1);
UPDATE restaurants SET is_recommendable = 0, exclusion_reason = 'food_court'
 WHERE is_recommendable = 1 AND category_name = 'Food court';
UPDATE restaurants SET is_recommendable = 0, exclusion_reason = 'no_google_rating'
 WHERE is_recommendable = 1 AND (total_score IS NULL OR reviews_count IS NULL);
UPDATE restaurants SET is_recommendable = 0, exclusion_reason = 'too_few_ratings'
 WHERE is_recommendable = 1 AND reviews_count < 5;

-- Check: expect 536 recommendable; 3 food_court, 42 no_google_rating, 92 too_few_ratings
SELECT 'recommendable', COUNT(*) FROM restaurants WHERE is_recommendable = 1;
SELECT exclusion_reason, COUNT(*) FROM restaurants WHERE is_recommendable = 0 GROUP BY exclusion_reason;


-- ---------------------------------------------------------------------
-- STEP 3c. Apply the manual city corrections (city_clean), if filled in
-- The raw city column is never changed.
-- ---------------------------------------------------------------------
.import --csv Milestone3/recommendation/data/city_corrections.csv stg_city

UPDATE restaurants SET city_clean = TRIM(s.city_clean)
FROM stg_city AS s
WHERE restaurants.place_id = s.place_id AND TRIM(s.city_clean) <> '';

SELECT 'restaurants with city_clean', COUNT(*) FROM restaurants WHERE city_clean IS NOT NULL;


-- ---------------------------------------------------------------------
-- STEP 4. Load the original reviews from the two raw review files
-- In these files every value is text, and a missing value is the word
-- 'None', so NULLIF(..., 'None') turns it into a real NULL.
-- The weak label comes from the stars: 1-2 negative, 3 neutral, 4-5 positive.
-- Reviewer names and IDs are not selected, so they never enter the database.
-- ---------------------------------------------------------------------
INSERT OR IGNORE INTO reviews (
    review_id, place_id, original_rating, weak_label, published_at, has_text, text_raw,
    original_language, text_translated, response_from_owner_text, likes_count,
    review_origin, visited_in, detailed_rating_json, review_context_json,
    data_source, source_file)
SELECT
    json_extract(r.value, '$.reviewId'),
    json_extract(r.value, '$.placeId'),
    CAST(json_extract(r.value, '$.stars') AS INTEGER),
    CASE WHEN CAST(json_extract(r.value, '$.stars') AS INTEGER) <= 2 THEN 'negative'
         WHEN CAST(json_extract(r.value, '$.stars') AS INTEGER) = 3  THEN 'neutral'
         ELSE 'positive' END,
    NULLIF(json_extract(r.value, '$.publishedAtDate'), 'None'),
    NULLIF(json_extract(r.value, '$.text'), 'None') IS NOT NULL,
    NULLIF(json_extract(r.value, '$.text'), 'None'),
    NULLIF(json_extract(r.value, '$.originalLanguage'), 'None'),
    NULLIF(json_extract(r.value, '$.textTranslated'), 'None'),
    NULLIF(json_extract(r.value, '$.responseFromOwnerText'), 'None'),
    CAST(NULLIF(json_extract(r.value, '$.likesCount'), 'None') AS INTEGER),
    NULLIF(json_extract(r.value, '$.reviewOrigin'), 'None'),
    NULLIF(json_extract(r.value, '$.visitedIn'), 'None'),
    NULLIF(json_extract(r.value, '$.reviewDetailedRating'), '{}'),   -- kept as the source text
    NULLIF(json_extract(r.value, '$.reviewContext'), '{}'),
    'milestone1_collection',
    f.source_key
FROM (SELECT 'Reviews fifth settlment.json' AS path, 'reviews_raw_fifth_settlement' AS source_key
      UNION ALL
      SELECT 'Rehab_first settlment review.json', 'reviews_raw_rehab_first_settlement') AS f,
     json_each(CAST(readfile(f.path) AS TEXT)) AS r
WHERE json_extract(r.value, '$.placeId') IN (SELECT place_id FROM restaurants);

-- Reviews of the 11 removed places are skipped by the WHERE clause.
-- Check: expect 6060 reviews, 2834 with text
SELECT 'original reviews', COUNT(*), SUM(has_text) FROM reviews;


-- ---------------------------------------------------------------------
-- STEP 5. Load the enrichment reviews
-- .import reads the CSV into a temporary "staging" table (all columns as
-- text). INSERT OR IGNORE then copies the rows in: a review_id that is
-- already stored is skipped, so an original review is never replaced.
-- ---------------------------------------------------------------------
.import --csv enrichment_cleaned.csv stg_enrichment

INSERT OR IGNORE INTO reviews (
    review_id, place_id, original_rating, weak_label, published_at, has_text, text_raw,
    original_language, text_translated, response_from_owner_text,
    text_clean, text_emoji_text, text_model, text_final, text_tfidf, language,
    has_elongation, n_words, n_tokens, is_duplicate, is_near_duplicate, usable,
    data_source, source_file, processed_from)
SELECT
    review_id, place_id, CAST(stars AS INTEGER),
    CASE WHEN CAST(stars AS INTEGER) <= 2 THEN 'negative'
         WHEN CAST(stars AS INTEGER) = 3  THEN 'neutral' ELSE 'positive' END,
    NULLIF(published_at, ''), NULLIF(text_raw, '') IS NOT NULL, NULLIF(text_raw, ''),
    NULLIF(original_language, ''), NULLIF(text_translated, ''), NULLIF(response_from_owner_text, ''),
    NULLIF(text_clean, ''), NULLIF(text_emoji_text, ''), NULLIF(text_model, ''),
    NULLIF(text_final, ''), NULLIF(text_tfidf, ''), NULLIF(detected_language, ''),
    has_elongation = 'True', CAST(n_words AS INTEGER), CAST(n_tokens AS INTEGER),
    is_exact_duplicate = 'True', is_near_duplicate = 'True', usable = 'True',
    'milestone3_enrichment', 'reviews_enrichment_cleaned', 'reviews_enrichment_cleaned'
FROM stg_enrichment
WHERE place_id IN (SELECT place_id FROM restaurants);

-- Check: expect 8132 reviews in total, 2072 from the enrichment
SELECT 'all reviews', COUNT(*), SUM(data_source = 'milestone3_enrichment') FROM reviews;


-- ---------------------------------------------------------------------
-- STEP 6. Attach the Milestone 1 processed text to the original reviews
-- UPDATE ... FROM matches the cleaned CSV to stored reviews by review_id.
-- ---------------------------------------------------------------------
.import --csv "Milestone1/reviews_clean Yas.csv" stg_m1_clean

UPDATE reviews SET
    text_clean = NULLIF(s.text_clean, ''),
    text_emoji_text = NULLIF(s.text_emoji_text, ''),
    text_model = NULLIF(s.text_model, ''),
    text_final = NULLIF(s.text_final, ''),
    text_tfidf = NULLIF(s.text_tfidf, ''),
    language = NULLIF(s.language, ''),
    has_elongation = s.has_elongation = 'True',
    n_words = CAST(s.n_words AS INTEGER),
    n_tokens = CAST(s.n_tokens AS INTEGER),
    is_duplicate = s.is_duplicate = 'True',
    is_near_duplicate = s.is_near_duplicate = 'True',
    usable = s.usable = 'True',
    split = NULLIF(s.split, ''),
    processed_from = 'milestone1_reviews_clean'
FROM stg_m1_clean AS s
WHERE reviews.review_id = s.reviewId AND reviews.processed_from IS NULL;

-- Check: expect 4906 processed reviews (2834 original + 2072 enrichment)
SELECT 'processed reviews', COUNT(*) FROM reviews WHERE processed_from IS NOT NULL;


-- ---------------------------------------------------------------------
-- STEP 7. Load the extra sentiment labels, each with its type
-- Only labels for reviews already in the database are kept.
-- ---------------------------------------------------------------------
.import --csv Milestone3/data/reviews_clean_relabeled.csv stg_relabel
.import --csv final_development.csv stg_final_dev
.import --csv Milestone2/neutral_train_only_candidates.csv stg_candidates

-- 7a. Human text labels (your relabeling)
INSERT OR IGNORE INTO review_labels (review_id, label, label_type, label_source, confidence, notes)
SELECT reviewId, label_text, 'human', 'labels_text_relabel',
       NULLIF(label_confidence, ''), NULLIF(label_notes, '')
FROM stg_relabel
WHERE relabeled = 'True' AND label_text <> ''
  AND reviewId IN (SELECT review_id FROM reviews);

-- 7b. AI-assisted labels from final_development.csv
INSERT OR IGNORE INTO review_labels (review_id, label, label_type, label_source, notes)
SELECT review_id, human_label, 'ai_assisted', 'labels_final_development',
       NULLIF(label_source || CASE WHEN annotation_notes <> '' THEN '; ' || annotation_notes ELSE '' END, '')
FROM stg_final_dev
WHERE annotation_provenance = 'ai_assisted' AND human_label <> ''
  AND review_id IN (SELECT review_id FROM reviews);

-- 7c. AI-assisted labels for the extra 3-star reviews
INSERT OR IGNORE INTO review_labels (review_id, label, label_type, label_source, notes)
SELECT reviewId, suggested_sentiment, 'ai_assisted', 'labels_neutral_candidates',
       NULLIF(annotation_source, '')
FROM stg_candidates
WHERE suggested_sentiment <> ''
  AND reviewId IN (SELECT review_id FROM reviews);

-- Check: expect 172 human and 417 AI-assisted labels
SELECT 'labels', label_type, COUNT(*) FROM review_labels GROUP BY label_type;


-- ---------------------------------------------------------------------
-- STEP 8. Remove the staging tables and record the row counts
-- ---------------------------------------------------------------------
DROP TABLE stg_enrichment;
DROP TABLE stg_m1_clean;
DROP TABLE stg_relabel;
DROP TABLE stg_final_dev;
DROP TABLE stg_candidates;
DROP TABLE stg_city;

UPDATE source_files SET rows_inserted = (SELECT COUNT(*) FROM restaurants WHERE source_file = source_files.source_key)
 WHERE source_key LIKE 'discovery_%';
UPDATE source_files SET rows_inserted = (SELECT COUNT(*) FROM reviews WHERE source_file = source_files.source_key)
 WHERE source_key LIKE 'reviews_%';
UPDATE source_files SET rows_inserted = (SELECT COUNT(*) FROM reviews WHERE processed_from = 'milestone1_reviews_clean')
 WHERE source_key = 'milestone1_reviews_clean';
UPDATE source_files SET rows_inserted = (SELECT COUNT(*) FROM review_labels WHERE label_source = source_files.source_key)
 WHERE source_key LIKE 'labels_%';
UPDATE source_files SET rows_inserted = (SELECT COUNT(*) FROM restaurants WHERE city_clean IS NOT NULL)
 WHERE source_key = 'city_corrections';

-- Reclaim the space the staging tables used (keeps the file small)
VACUUM;


-- ---------------------------------------------------------------------
-- NOTE. Location resolution (location_id, location_evidence) and the
-- cuisine taxonomy (cuisine_id, cuisine_evidence, the cuisines table) are not
-- done here: they are done in Python (database/locations.py and
-- database/cuisines.py) by the official build. In this SQL-only database
-- those columns stay NULL and the cuisines table stays empty. The sentiment
-- predictions (sentiment_predictions table) are also imported by the Python
-- build only, so recommendations should always use the Python-built file.
-- ---------------------------------------------------------------------


-- ---------------------------------------------------------------------
-- STEP 9. Final checks
-- ---------------------------------------------------------------------
-- Duplicate review IDs (expect 0 rows; the primary key makes duplicates impossible)
SELECT review_id, COUNT(*) FROM reviews GROUP BY review_id HAVING COUNT(*) > 1;
-- Reviews whose restaurant is missing (expect no rows)
PRAGMA foreign_key_check;
-- Summary
SELECT 'restaurants', COUNT(*) FROM restaurants
UNION ALL SELECT 'recommendable restaurants', SUM(is_recommendable) FROM restaurants
UNION ALL SELECT 'reviews', COUNT(*) FROM reviews
UNION ALL SELECT 'reviews with text', SUM(has_text) FROM reviews
UNION ALL SELECT 'restaurants with reviews', COUNT(DISTINCT place_id) FROM reviews
UNION ALL SELECT 'extra labels', COUNT(*) FROM review_labels;
