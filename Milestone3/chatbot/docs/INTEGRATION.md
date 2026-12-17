# Integration and requests

## What the chatbot calls

The six contract functions, plus two extras on Eyad's service object: `get_sentiment_summary` and `explain_ranking`. If a service lacks the extras, statistics are counted from the reviews and explanations lose the ranking position. The chatbot never opens the database, ranks restaurants or changes a prediction.

## Adding a model

A model performs a task. Add one entry to `config/models.json`; no chatbot code changes.

| Task | Method | Returns |
| --- | --- | --- |
| `nlu` | `understand_query(message, conversation_state)` | `NLUResult` |
| `sentiment` | `predict_batch(texts)` | one `SentimentPrediction` per text |
| `response` | `respond(facts)` | reply text in `facts.language` |

```json
{
  "id": "marbert-nlu",
  "task": "nlu",
  "factory": "Milestone3.chatbot.nlu.marbert:build",
  "modes": ["real"],
  "languages": ["ar", "mixed"],
  "priority": 50,
  "owner": "Ali"
}
```

`factory` points to a function `build(context)` that returns the model. It loads on first use. The default router tries models for the message's language first, then by priority, and falls back if one fails. Replace it with `app.gateway.set_router(my_router, task="nlu")`, where `my_router` has `select(context, candidates)`.

Memory, validation and grounding sit outside the models, so a new NLU model only has to understand one message.

## Requests for Yassin

1. **Import cost.** `Milestone3/sentiment/__init__.py` imports torch immediately, so even `from Milestone3 import sentiment` fails without it, and so does the shared `test_contracts.py`. Please import torch and transformers inside the functions that need them.
2. **Trusted labels that contradict the stars.** 12 of 2,286 trusted positives have one or two stars, and 23 of 1,581 trusted negatives have four or five. One trusted positive, for Flippin Burger, reports food poisoning. The chatbot keeps the official counts but does not showcase such reviews as examples.

## Requests for Eyad

1. **Photos.** If the team agrees to use them, add `image_url` to the database and, with all three owners, to `RestaurantRecord`. The interface already shows it when present.
2. **Arabic cuisine names.** `display_name_ar` is in the database but not in `CuisineOption`. The chatbot keeps its own copy of the 19 names.
3. **Close spellings.** `search_restaurants` needs an exact part of the title, so "Flipin Burger" is treated as unknown. Suggestions for near matches would help.

## Requests for the whole team

1. **State in the response.** `ChatbotResponse` cannot carry the updated `ConversationState`. Multi-turn callers use `converse()`, which returns both. An optional field would remove the difference.
2. **Streamlit.** `AGENTS.md` asks for agreement on new packages. It is listed only in `chatbot/requirements.txt`.
