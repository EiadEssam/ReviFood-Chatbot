# Handover report

## Implemented and tested

Conversation flows, unknown-restaurant fallback, integration with the real database, stored sentiment under the reliability rules, explanations, comparisons, English and Arabic, safe failures.

| Suite | Result |
| --- | --- |
| Chatbot | 111 tests: 108 pass, 3 need Streamlit |
| of which on the real database | 32 pass |
| Scripted conversations (demo data) | 42 of 42 turns |
| Recommendation module | 91 pass |
| Shared contract tests | 8 pass, with stand-ins for torch, transformers and emoji |

## Implemented, not yet verified

- **The interface in real Streamlit.** It was driven through a stand-in that imitates Streamlit's page structure, with real data. Run it once, then run the chatbot tests with Streamlit installed.
- **Live sentiment.** "Analyze this review: ..." uses Yassin's models. Only the "unavailable" path was tested with the real module.
- **The other tests in `Milestone3/tests`.** They belong to the sentiment module and need its packages.
- **The reference screenshot.** It was not available; the design follows the written brief.

## Files outside `Milestone3/chatbot/`

| File | Change | Reason |
| --- | --- | --- |
| `.streamlit/config.toml` | New | Streamlit reads its theme only from here |
| `Milestone3/tests/test_contracts.py` | Removed `test_public_stubs_are_not_implemented` | It required the chatbot to be unfinished; Eyad removed the same check for the other modules |

## Known limitations

- One request per message: "its reviews and phone number" answers one of them.
- Price, distance, delivery, opening status and setting cannot be filtered, and the reply says so.
- Complaints are not grouped by topic, because aspect-level sentiment does not exist.
- Misspelled restaurant names count as unknown.
- Photos and brand logos are not shown: the data has no photos, and logos need permission. Local illustrations are used and described as such.
- Fonts load from Google. Offline, system fonts are used.

## Next steps

1. Run the app and compare it with the reference screenshot.
2. Ask five people for ten queries each and report that score.
3. Agree on the requests in `INTEGRATION.md`.
4. Open the pull request into `develop`.
