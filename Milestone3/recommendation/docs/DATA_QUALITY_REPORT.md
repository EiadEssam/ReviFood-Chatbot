# Data quality report

Database: 673 restaurants (536 recommendable), 8,132 reviews (4,906 written), 4,470 predictions, 589 labels.

| Severity | Checks | Passed | Failed |
|---|---:|---:|---:|
| error | 14 | 14 | 0 |
| warning | 11 | 4 | 7 |
| info | 8 | 2 | 6 |

Error = breaks the chatbot or a team rule (must be 0). Warning = doubtful information could reach a user. Info = cosmetic or expected.

## Checks

| ID | Dimension | Severity | Check | Rows | Result | Fix |
|---|---|---|---|---:|---|---|
| R01 | completeness | error | Required fields present (place_id, title, source_area, url) | 0 / 673 | pass | Fix the source row or drop it in build_database.py |
| R02 | validity | error | Rating 1-5 and rating count present together | 0 / 673 | pass | Check the source file; never edit ratings by hand |
| R03 | consistency | error | Star distribution adds up to the rating count and matches the rating | 0 / 673 | pass | Re-scrape the place |
| R04 | validity | error | Coordinates present and inside New Cairo | 0 / 673 | pass | Remove the place or correct the source coordinate |
| R05 | consistency | error | Closed places are not recommendable | 0 / 673 | pass | Check apply_recommendability |
| R06 | consistency | error | is_recommendable and exclusion_reason agree; >= 5 ratings | 0 / 673 | pass | Check apply_recommendability |
| R07 | validity | error | location_id and cuisine_id are known IDs | 0 / 673 | pass | Fix the manual CSVs or the taxonomy |
| R08 | validity | error | JSON columns parse | 0 / 673 | pass | Fix parse_structure for that column |
| R09 | uniqueness | warning | No duplicate listing (same name within 100 m) | 4 / 673 | review | Keep the listing with ratings; mark the other not recommendable (duplicate) |
| R10 | coverage | warning | Recommendable places have an area | 32 / 536 | review | Add them to location_manual.csv |
| R11 | coverage | warning | Recommendable places have a cuisine | 35 / 536 | review | Add them to cuisine_manual.csv |
| R12 | consistency | warning | Google category agrees with the cuisine | 1 / 673 | review | Check the name rule that overrode the category; add to cuisine_manual.csv if wrong |
| R13 | consistency | warning | City text agrees with the resolved area | 2 / 673 | review | Check the place on the map; fix location_manual.csv or city_corrections.csv |
| R14 | plausibility | warning | City is in New Cairo | 0 / 673 | pass | Look up the address; add a city_corrections.csv row |
| R15 | plausibility | warning | Coordinates are not a shared fallback point | 28 / 673 | review | Area comes from text or manual rows; do not use these coordinates for distance |
| R16 | validity | warning | Phone is a valid Egyptian mobile or landline | 32 / 673 | review | Hotlines: show the 5-digit number (e.g. 19066), not the +20 form; other bad numbers: hide |
| R17 | validity | warning | Price format E£min–max or E£n+ | 0 / 673 | pass | Parse into price_min / price_max if prices are used |
| R18 | uniqueness | info | Same name in several places (branches) | 27 / 673 | review | Expected; the chatbot asks which branch |
| R19 | validity | info | Title formatting (mixed scripts, separators, branch in name) | 159 / 673 | review | Keep title raw; derive a display name if needed |
| R20 | validity | info | Raw city spelling is common (>= 5 uses) | 0 / 673 | pass | Use location_id for areas, not city |
| R21 | validity | info | Neighborhood and postal code are real values | 162 / 673 | review | Do not show neighborhood or postal_code to users |
| V01 | consistency | error | Every review belongs to a stored restaurant | 0 / 8,132 | pass | Check the foreign-key load order |
| V02 | validity | error | Stars 1-5 and weak_label follows the star rule | 0 / 8,132 | pass | Check weak_label_from_stars |
| V03 | consistency | error | has_text matches the text | 0 / 8,132 | pass | Check clean_value / has_text in load_reviews |
| V04 | plausibility | error | Dates readable, 2010 to today | 0 / 8,132 | pass | Check the source date format |
| V05 | plausibility | error | Stored reviews <= Google rating count | 0 / 673 | pass | Check for duplicated reviews or a wrong place_id |
| V06 | uniqueness | warning | No repeated text (4+ words) within one restaurant | 0 / 8,132 | pass | Keep one copy for sentiment statistics (is_duplicate) |
| V07 | validity | info | No HTML in text | 561 / 8,132 | review | Chatbot replaces <br> with a line break; text_raw stays as collected |
| V08 | validity | info | Language detected for written reviews | 25 / 8,132 | review | Expected for emoji-only or very short text |
| P01 | consistency | error | Prediction joins its review on review_id and place_id; valid label | 0 / 4,470 | pass | Check load_predictions |
| P02 | consistency | warning | Text labels only on written reviews | 0 / 589 | pass | Check the label source file |
| P03 | coverage | info | Usable written reviews have a prediction | 0 / 4,906 | pass | Ask the sentiment module to score them |
| P04 | coverage | info | Recommendable places have >= 3 trusted reviews | 253 / 536 | review | Expected: ranking falls back to the rating |

## Field completeness (restaurants)

| Group | Field | Filled | Recommendable filled |
|---|---|---:|---:|
| shown to users | `title` | 100% | 100% |
| shown to users | `total_score` | 94% | 100% |
| shown to users | `reviews_count` | 94% | 100% |
| shown to users | `url` | 100% | 100% |
| shown to users | `address` | 100% | 100% |
| shown to users | `phone` | 75% | 82% |
| shown to users | `price` | 52% | 65% |
| shown to users | `opening_hours_json` | 78% | 87% |
| shown to users | `website` | 41% | 47% |
| shown to users | `menu` | 12% | 15% |
| used for matching | `location_id` | 95% | 94% |
| used for matching | `cuisine_id` | 92% | 93% |
| used for matching | `latitude` | 100% | 100% |
| used for matching | `category_name` | 100% | 100% |
| raw address parts | `city` | 100% | 100% |
| raw address parts | `street` | 95% | 94% |
| raw address parts | `neighborhood` | 10% | 10% |
| raw address parts | `postal_code` | 49% | 52% |
| raw address parts | `plus_code` | 66% | 72% |

## Examples of failed checks

Up to 5 rows per check; all rows are in `data/quality_issues.csv`.

### R09 No duplicate listing (same name within 100 m) (4)

- بيتزا وفطائر الامير: same name as ChIJ13gFQAA9WBQRIYnVIcnyytw 25 m away (ratings 1 vs None) (`ChIJlTR3YAA9WBQRZIKmceYo_CY`)
- بيتزا وفطائر الامير: same name as ChIJ13gFQAA9WBQRIYnVIcnyytw 1 m away (ratings 1 vs None) (`ChIJUS0SPQA9WBQR4mYKVN52QNE`)
- بيتزا وفطائر الامير: same name as ChIJlTR3YAA9WBQRZIKmceYo_CY 26 m away (ratings None vs None) (`ChIJUS0SPQA9WBQR4mYKVN52QNE`)
- أسماك الأندلس: same name as ChIJ-0oRz3M9WBQRO-dvAZ_B19U 16 m away (ratings 518 vs None) (`ChIJ71nWHQA9WBQRLB3WE83BvEk`)

### R10 Recommendable places have an area (32)

- كبابجي صلاح كفتة: no area (too_few_nearby_restaurants) (`ChIJR3Yuhv4ZWBQRmXIhsGDygGs`)
- Dun Grill: no area (too_few_nearby_restaurants) (`ChIJ0Z1wGQAZWBQRdJXgtULi11o`)
- Tipsty New Cairo: no area (too_few_nearby_restaurants) (`ChIJD-g2adgZWBQRqYyiJhS_vKU`)
- Greeko Restaurant: no area (too_few_nearby_restaurants) (`ChIJjc2vZZQXWBQR0SOcJP9RprE`)
- Stuffit: no area (too_few_nearby_restaurants) (`ChIJt49kLAAZWBQRvBCkVjkrBus`)

### R11 Recommendable places have a cuisine (35)

- مطعم الراعى: no cuisine (category 'Family restaurant', generic_category) (`ChIJ2fTx7Ys9WBQRPzxJsiZeg1I`)
- Yumex,tagammo 5: no cuisine (category 'Restaurant', generic_category) (`ChIJ2-Y0URI9WBQRk-nzIaL-g7I`)
- Eureka Cafe & Restaurant.: no cuisine (category 'Restaurant', generic_category) (`ChIJ907IPMZAWBQR-J0vtijgX-s`)
- Nom Nom Station: no cuisine (category 'Restaurant', generic_category) (`ChIJU3GBRv49WBQR14H3B2HIpGo`)
- Beit ward: no cuisine (category 'Restaurant', generic_category) (`ChIJafmWuwI9WBQRcLs-49M8yS4`)

### R12 Google category agrees with the cuisine (1)

- Golden fish restaurant-جولدت فيش: category 'Seafood donburi restaurant' but cuisine sushi_japanese (category) (`ChIJWfzyldcZWBQR8CyZRdrcDW8`)

### R13 City text agrees with the resolved area (2)

- Sedra: city 'Rehab/First Settlement' but area fifth_settlement (text) (`ChIJmfsu58IiWBQRUbF6ZyMDwYo`)
- كشري افندينا: city 'Rehab/First Settlement' but area fifth_settlement (text) (`ChIJN0ESricjWBQRgVk0Qd7iLS0`)

### R15 Coordinates are not a shared fallback point (28)

- مطعم حدوته مصريه: shares coordinate (30.00849, 31.42848) with 27 other places (`ChIJH2_0YwA9WBQRRUvy3m-Tb7E`)
- Shawerma Om El sham: shares coordinate (30.00849, 31.42848) with 27 other places (`ChIJ0TBJA_09WBQRQCFkRGxvz3k`)
- مطعم البحار: shares coordinate (30.00849, 31.42848) with 27 other places (`ChIJ_____8M8WBQR2PppuW0pWlI`)
- مطعم سمك التجمع الخامس: shares coordinate (30.00849, 31.42848) with 27 other places (`ChIJJUAqEQA9WBQR4uFq41PKzSg`)
- الحلقة الماكولات البحريه: shares coordinate (30.00849, 31.42848) with 27 other places (`ChIJgzdxAcE8WBQR7OHFWI4pdQs`)

### R16 Phone is a valid Egyptian mobile or landline (32)

- مطعم الراعى: phone '+20 2017292' looks like hotline 17292 with a wrong prefix (`ChIJ2fTx7Ys9WBQRPzxJsiZeg1I`)
- Garnell Sushi & Poke / Square One: phone '+20 2015247' looks like hotline 15247 with a wrong prefix (`ChIJh3U28YY9WBQRAJJUSYeIWgI`)
- Hardee's / El Hamd Truck New Cairo: phone '+20 0219066' looks like hotline 19066 with a wrong prefix (`ChIJdVFjEZU8WBQRiPSVXm7a3GM`)
- Pizza Hut / Total New Cairo: phone '+20 0219000' looks like hotline 19000 with a wrong prefix (`ChIJe3knNsk8WBQRwEiE7SH2bjg`)
- Street306 5th settelement - شارع ٣٠٦ التجمع: phone '+20 0215306' looks like hotline 15306 with a wrong prefix (`ChIJs2PGltk9WBQRuZblb2i5NW4`)

### R18 Same name in several places (branches) (27)

- بيتزا وفطائر الامير: one of 3 places named 'بيتزا وفطائر الامير' (`ChIJ13gFQAA9WBQRIYnVIcnyytw`)
- بيتزا وفطائر الامير: one of 3 places named 'بيتزا وفطائر الامير' (`ChIJlTR3YAA9WBQRZIKmceYo_CY`)
- بيتزا وفطائر الامير: one of 3 places named 'بيتزا وفطائر الامير' (`ChIJUS0SPQA9WBQR4mYKVN52QNE`)
- Papa Johns Pizza: one of 6 places named 'Papa Johns Pizza' (`ChIJL-mIbpU8WBQRpkkmUV-A7tM`)
- Papa Johns Pizza: one of 6 places named 'Papa Johns Pizza' (`ChIJ_YM6eygZWBQRQRtjaNOqjy4`)

### R19 Title formatting (mixed scripts, separators, branch in name) (159)

- Domino's Pizza دومينوز بيتزا: Arabic and English in one name (`ChIJ7Y5GUVw9WBQReOrBnghZvO8`)
- San Marino Pizza & Pasta New Cairo: branch or place inside the name (`ChIJKWiWwPk9WBQR34tRF22HHRk`)
- منقوشة لبنان (Manoushet Lebnan): Arabic and English in one name (`ChIJMbJBexc9WBQRIa0zz2TM-zc`)
- كشرى سيد حنفى - التجمع الخامس: separator (/ or -); branch or place inside the name (`ChIJf0e7q7o9WBQRJ1Y70s1-8jA`)
- Kofttna - كـُفتتنا: Arabic and English in one name; separator (/ or -) (`ChIJ2Rx9RgA9WBQRcWdK-Jy25Hs`)

### R21 Neighborhood and postal code are real values (162)

- Kofttna - كـُفتتنا: postal code '4722125' (`ChIJ2Rx9RgA9WBQRcWdK-Jy25Hs`)
- مطعم الراعى: postal code '4722240' (`ChIJ2fTx7Ys9WBQRPzxJsiZeg1I`)
- سونستا البان و فطائر: postal code '4723112' (`ChIJq-S7UQA9WBQRCvyVYDIf51c`)
- Akleh - أكله: neighborhood 'St' (`ChIJd10eaAY9WBQRpEK5bqj4g7o`)
- كبدة ومخ الشرقاوي: postal code '4722620' (`ChIJJ89TPgA9WBQRSe5oJUSBxPc`)

### V07 No HTML in text (561)

- عز المنوفى Ezz Elmnofy: text contains <br> or HTML (`ChdDSUhNMG9nS0VJQ0FnSUR6c2ZDRzFnRRAB`)
- عز المنوفى Ezz Elmnofy: text contains <br> or HTML (`ChdDSUhNMG9nS0VJQ0FnSUM4NW9DYjFnRRAB`)
- عز المنوفى Ezz Elmnofy: text contains <br> or HTML (`ChZDSUhNMG9nS0VJQ0FnSUM0Z2JtbVZnEAE`)
- عز المنوفى Ezz Elmnofy: text contains <br> or HTML (`ChdDSUhNMG9nS0VJQ0FnSUNMMjQtTHJBRRAB`)
- عز المنوفى Ezz Elmnofy: text contains <br> or HTML (`Ci9DQUlRQUNvZENodHljRjlvT20xUmNteExiRFpSYWtwd1MyaEphalZFU2pNNGRsRRAB`)

### V08 Language detected for written reviews (25)

- Don Eatery Arabella: language 'other' (`Ci9DQUlRQUNvZENodHljRjlvT2xKc2NuaGpibkpaVG1FeGVHcHZYM1p1WlhWclgyYxAB`)
- Dahab Restaurant: language 'none' (`Ci9DQUlRQUNvZENodHljRjlvT2xRNVJVRnpVM04yWWpaYUxWbzVXRzR5WVVzM1NYYxAB`)
- Chicken Kokio: language 'other' (`Ci9DQUlRQUNvZENodHljRjlvT21WcVJFTm9iRlF3Wm10TFJuTmtVVXR2TVRSR1ptYxAB`)
- The Coffeeshop Company, Zamalek: language 'none' (`Ci9DQUlRQUNvZENodHljRjlvT2toWWExcFVNbmN0UTNSeWFHRmZUVXczUkRselJWRRAB`)
- The Coffeeshop Company, Zamalek: language 'none' (`ChZDSUhNMG9nS0VJQ0FnTURvOXRQQWNnEAE`)

### P04 Recommendable places have >= 3 trusted reviews (253)

- pizza 88: 0 trusted reviews (`ChIJ5f22KAA9WBQR0kwXXlcbW4U`)
- ربع شواية: 0 trusted reviews (`ChIJMZnrIls9WBQRA7AeyWqEa0o`)
- Kofttna - كـُفتتنا: 0 trusted reviews (`ChIJ2Rx9RgA9WBQRcWdK-Jy25Hs`)
- Burger 999: 0 trusted reviews (`ChIJrc9mWwA9WBQRcBalu9CpgyE`)
- مطعم الأصيل الدمشقي التجمع الخامس: 0 trusted reviews (`ChIJedlnPpU8WBQRyfh8TsPT560`)

