# Enrichment sentiment annotation guidelines

## Task

Assign one human label to each review:

- `positive`
- `negative`
- `neutral`
- `unclear`

Use the review text only. Do not use the weak-label reference file while
annotating.

## Label definitions

- `positive`: the overall review expresses satisfaction or approval.
- `negative`: the overall review expresses dissatisfaction or disapproval.
- `neutral`: the review is mixed, factual, or neither clearly positive nor
  negative.
- `unclear`: the text is insufficient, contradictory without a clear overall
  sentiment, or cannot be reliably classified.

## Procedure

1. Read `text_raw` exactly as provided.
2. Judge the overall sentiment, not individual words.
3. For mixed reviews, choose the dominant overall impression.
4. Use `unclear` only when the review cannot be classified reliably.
5. Enter the label in `human_label`.
6. Add a short reason in `annotation_notes`.

Do not edit `review_id`, `place_id`, `text_raw`, provenance, or
`selection_reason`.
