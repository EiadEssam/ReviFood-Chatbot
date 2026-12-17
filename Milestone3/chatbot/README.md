# Revifood chatbot and interface

Understands food requests in English, Egyptian Arabic, mixed text and Arabizi, keeps the conversation going, and answers only from the team's data.

## Run it

Use a checkout that already includes the recommendation module. Put
`revifood.db` in `Milestone3/recommendation/data/` (or set `REVIFOOD_DB`
to its path). Do not commit the local database.

From the repository root, using your Python environment (Python 3.10+):

```powershell
py -m pip install -r Milestone3/chatbot/requirements.txt
$env:REVIFOOD_MODE = "real"
$env:REVIFOOD_NLU = "e4c"
py -m streamlit run Milestone3/chatbot/app.py
```

E4c uses local Ollama (`qwen3.5:4b`) only for selected recommendation
modifiers. Ordinary requests use deterministic rules. Install the model if
needed with `ollama pull qwen3.5:4b`. Ollama is optional for ordinary rules;
semantic repair attempts may wait for the existing transport timeout (15 s)
when it is unavailable. E4c can clarify instead of guessing on supported
exclusion failures. Use `$env:REVIFOOD_NLU = "rules"` and restart the app
for the baseline. Unset `REVIFOOD_NLU` before reproducing research runs.
Mock mode always uses rules. See [final NLU handover](docs/NLU_FINAL.md).

Without the database, the app says the data is unavailable. To develop with invented restaurants instead, run `$env:REVIFOOD_MODE = "mock"` first; the page then shows a "DEMO DATA" banner.

`py -m Milestone3.chatbot` starts a terminal chat that needs no installation.

## Test it

```powershell
py -m unittest discover -s Milestone3/chatbot/tests -t . -v
py -m Milestone3.chatbot.evaluation.nlu_eval
py -m Milestone3.chatbot.evaluation.real_conversations
```

Check the skip count: tests are skipped when the database or Streamlit is missing.

## Where things are

| Path | Purpose |
| --- | --- |
| `app.py`, `ui/` | Interface: page, components, styles, wording, illustrations |
| `engine.py` | Orchestration and conversation flows |
| `nlu/` | Vocabulary, rule model, cues, conversation context |
| `catalog.py` | Connects user wording to Eyad's identifiers |
| `references.py` | Finds the restaurant the user means |
| `evidence.py` | Yassin's reliability rules, statistics, review excerpts |
| `state.py` | Conversation memory inside the shared `ConversationState` |
| `responses/` | Facts, templates, grounding guard |
| `routing/`, `config/models.json` | Registry and router for any number of models |
| `adapters/` | Real module wrappers and invented demo data |
| `tests/test_acceptance.py` | Scenarios T01 to T32 on the real database |

Documents: [audit](docs/AUDIT.md), [architecture and defence](docs/ARCHITECTURE.md), [integration and requests](docs/INTEGRATION.md), [handover](docs/HANDOVER.md), [real conversations](docs/REAL_DATA_CONVERSATIONS.md).
