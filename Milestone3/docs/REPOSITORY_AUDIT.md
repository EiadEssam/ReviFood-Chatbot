# Repository Audit

## Branch and worktree

- Current branch: `develop`.
- Existing feature branches `feature/sentiment`, `feature/recommendation`,
  and `feature/chatbot` currently point to the same commit as `develop`.
- A pre-existing worktree deletion of
  `Milestone2/REVI_FOOD Milestone 2 - Report .pdf` was not changed.
- No Milestone 1 or Milestone 2 file was modified by this foundation.

## Observed source data

| Source | Observed rows |
| --- | ---: |
| `fifth-settlement-discovery.json` | 290 |
| `Rehab-discovery.json` | 394 |
| `Reviews fifth settlment.json` | 2,240 |
| `Rehab_first settlment review.json` | 3,880 |
| `Milestone1/restaurants_metadata_clean.xlsx` | 684 |
| `Milestone1/reviews_clean Yas.csv` | 2,855 |

The counts above supersede older values in `CLAUDE.md` for the discovery
files. The raw discovery JSON contains 290 Fifth Settlement records and 394
Rehab/First Settlement records.

## Restaurant findings

- The cleaned restaurant workbook has 684 rows and 32 source/derived columns.
- Canonical restaurant identifier: source `placeId`, exposed as `place_id`.
- The workbook has exactly two source area labels:
  - `Fifth Settlement`
  - `Rehab/First Settlement`
- The workbook contains 90 exact raw `categoryName` values. They are
  case-sensitive source categories, not canonical cuisine IDs.
- Raw discovery files have one missing `categoryName` each. Milestone 1
  filled those two values in the cleaned workbook.
- `totalScore`, `reviewsCount`, and `reviewsDistribution` are missing for
  42 rows in the workbook.
- `phone`, `website`, `locatedIn`, `menu`, `neighborhood`, and
  `description` have source omissions.
- `location` is nested `{lat, lng}`. The workbook also stores derived
  `latitude` and `longitude`.

## Review findings

- Raw review files contain 6,120 rows. Written text is present in 1,029
  Fifth Settlement reviews and 1,826 Rehab/First Settlement reviews.
- Raw review identifiers are unique in each file.
- `stars` and `publishedAtDate` are present for all raw rows.
- `originalLanguage` is missing for most rows.
- The cleaned CSV has 2,855 rows and exactly 21 columns.
- `sentiment` in the cleaned CSV is a weak label derived from stars:
  1-2 -> negative, 3 -> neutral, 4-5 -> positive.
- Milestone 2 uses this weak label as `actual_sentiment` for test errors.
  It is not an independent human label.
- No independent human sentiment label column exists in the main cleaned
  dataset or the annotation-related Milestone2 files.
- `predicted_sentiment` is not a source field; it is a separate output
  contract.
- The current cleaned CSV has no missing values in its 21 columns.

## Ambiguities

- `categoryName` is noisy and includes non-cuisine labels such as `Cafe`,
  `Bakery`, `Gas station`, `Shopping mall`, and `Restaurant`.
- The source does not define a canonical cuisine taxonomy. Eyad owns the
  normalized taxonomy and raw-category mapping. Ali consumes it through the
  shared interfaces.
- The source does not define normalized location IDs. This foundation uses
  `fifth_settlement`, `first_settlement`, and `al_rehab` as project-level
  normalized IDs, while preserving exact `source_area`.
- The combined `Rehab/First Settlement` source area is unresolved. It must
  not be assigned to either First Settlement or Al Rehab without
  restaurant-level evidence.
- `human_label` is absent from the main cleaned dataset and remains `None`.
- `neutral_train_only_candidates.csv` has 83 AI-assisted candidates, all
  marked `candidate_needs_label_review`; 25 are `review_required=yes` and
  58 are `review_required=no`. They are not independent human labels.
- `final_test_error_analysis_25_confirmed.xlsx` has 25 cases with
  `Manual verification=Confirmed`, but no reviewer correction values. Its
  sheet note says categories and explanations are AI-assisted proposals.
  It is a human-confirmed error-analysis set, not an independent gold label
  set.
- `predicted_sentiment` must never overwrite `weak_label` or
  `original_rating`.
