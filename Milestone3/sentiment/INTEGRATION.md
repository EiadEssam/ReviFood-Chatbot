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
