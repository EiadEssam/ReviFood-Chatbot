# REVI_FOOD - Sentiment Module

## Architecture

- Arabic: MARBERT
- English, Mixed, Arabizi: XLM-R
- Verification: TF-IDF + Logistic Regression
- Reliability policy: E9d
- Confidence threshold: 0.97
- Model version: revifood-sentiment-v1
- Local CPU inference with cached models

## Ranking Eligibility

Use a prediction only when:
- sentiment_label is positive or negative
- is_uncertain equals 0

The production reliability gate also requires model
agreement and Transformer confidence >= 0.97.

Neutral and uncertain reviews must be excluded.
If reliable sentiment evidence is insufficient,
fall back to the original restaurant rating.

A minimum of 3 trusted reviews per restaurant
is proposed, pending ranking-team approval.

## Public API

from Milestone3.sentiment import predict_sentiment
from Milestone3.sentiment import predict_batch

Both APIs preserve the existing shared contracts.

## Database Export

File: sentiment_predictions.csv

Columns:
- review_id
- place_id
- sentiment_label
- confidence
- is_uncertain
- model_version

Join using review_id and place_id.
Do not replace existing restaurant IDs.
Do not assume that every restaurant has sentiment data.

## Production Results

- Total predictions: 4487
- Restaurants represented: 308
- Trusted positive: 2301
- Trusted negative: 1582
- Excluded predictions: 604
- Coverage: 86.54%
- Failed predictions: 0
- Duplicate IDs: 0
- ID mismatches: 0
- Trusted neutral predictions: 0

Restaurant coverage:
- At least 1 trusted review: 304
- At least 3 trusted reviews: 286
- At least 5 trusted reviews: 239

## Evaluation

Original held-out test (377 reviews):

- Accuracy: 88.33%
- Macro F1: 64.32%
- Neutral F1: 11.43%

E9d exploratory OOF development evaluation:

- Selective Binary Macro F1: 97.42%
- Accepted Accuracy: 97.17%
- Coverage: 86.60%
- Overall Three-Class Macro F1: 60.68%
- Neutral Leakage Rate: 42.31%

## Installation

Install Milestone3/requirements.txt using Python
compatible with the pinned dependencies.

Extract sentiment_deployment_v1.zip into:

Milestone3/sentiment/final_models/

Model artifacts are distributed separately from Git.

## Run Offline Export

From the repository root:

python -m Milestone3.sentiment.export_sentiment_predictions

Smoke test:

python -m Milestone3.sentiment.export_sentiment_predictions --limit 10

The exporter supports checkpoint-based resumption.

## Limitations

- Confidence scores are not calibrated.
- Neutral classification remains weak.
- E9d has no new independent validation set.
- OOF selective metrics are not full-dataset test metrics.
- Production coverage is not production accuracy.
- Original labels are based on weak star-rating supervision.
- Additional annotations were AI-assisted.
- Mixed and Arabizi evaluation samples are limited.
- Sentiment should supplement restaurant ranking,
  not replace original ratings.
- Full integration requires agreement with the
  database, ranking and chatbot team members.

## E10 - Final Architecture Evaluation

Evaluation of the deployed E9d architecture on the
previous held-out dataset of 377 reviews.

### Results

| Metric | E7d | E9d |
|---|---:|---:|
| Accepted Accuracy | 88.33% | 94.70% |
| Selective Binary Macro F1 | 90.77% | 95.16% |
| Coverage | 100.00% | 85.15% |
| Overall Accuracy | 88.33% | 80.64% |
| Overall Three-Class Macro F1 | 64.32% | 59.62% |
| Positive Precision | 96.58% | 99.04% |
| Negative Precision | 80.15% | 86.73% |
| Neutral Leakage | 91.30% | 39.13% |
| Incorrect Accepted Predictions | 44 | 17 |

### E9d Final Results

- Total test reviews: 377
- Accepted predictions: 321
- Correct accepted predictions: 304
- Incorrect accepted predictions: 17
- Excluded predictions: 56
- Reduction in accepted errors: 61.36%
- Reduction in neutral leakage: 57.14%

### Language Performance

- Arabic accepted accuracy: 97.83%
- English accepted accuracy: 90.08%
- Arabic coverage: 88.46%
- English coverage: 80.86%

### Evaluation Limitations

- Retrospective evaluation on the previous held-out set.
- Stored predictions were evaluated without fresh inference.
- Ground truth is based on weak star-rating labels.
- The reliability policy was selected after observing
  the previous held-out results.
- Confidence scores are not calibrated.
- Model agreement cannot be independently verified
  from the exported CSV alone.
- Neutral classification remains a limitation.
- Sentiment accuracy is not overall chatbot accuracy.

### Reproduce Evaluation

Install pandas==2.2.3 in addition to the existing dependencies.

Required files:
- held_out_test.csv
- sentiment_predictions.csv
- evaluate_e10.py

Run from the repository root:

python Milestone3/sentiment/evaluate_e10.py

Detailed results: e10_metrics.json
