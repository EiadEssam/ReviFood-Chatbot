# Milestone 3 Agent Rules

## Scope

- Work only inside `Milestone3/`.
- Do not modify or overwrite `Milestone1/` or `Milestone2/`.
- Do not commit, push, merge, or switch branches automatically.
- The current branch is `develop`.
- Do not add raw customer review text, personal data, credentials, or model
  artifacts.

## Foundation boundaries

- No model training.
- No LLM.
- No database implementation.
- No ranking algorithm implementation.
- No chatbot implementation.
- Public module functions are intentional `NotImplementedError` stubs until
  each owner integrates their feature branch.

## Ownership

- Yassin owns `sentiment/`.
- Eyad owns `recommendation/`.
- Ali owns `chatbot/`.
- `contracts/` is shared. Contract changes require all three owners.

## Development rules

- Preserve original `placeId` as `place_id` and original `reviewId` as
  `review_id`.
- Preserve exact `source_area` and raw `category_name` values.
- Use normalized `location_id` values only after Eyad's location resolution.
- Let Eyad own the cuisine taxonomy and raw-category mapping.
- Let Ali consume that taxonomy only through shared interfaces.
- Keep `original_rating`, `weak_label`, `human_label`, and
  `predicted_sentiment` separate.
- Represent missing values with `None`; do not use `NaN` in contracts.
- Keep sentiment preprocessing inside Yassin's sentiment module.
- Use `tests/fixtures.py` for independent development.
- Do not introduce third-party dependencies without an agreed manifest
  change.

## Validation

From the repository root:

```powershell
python -m unittest discover -s Milestone3/tests -p "test_*.py" -v
```

All contract tests must pass before a feature branch integrates into
`develop`.
