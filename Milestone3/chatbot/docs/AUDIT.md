# Audit and gap analysis

State found on 17 December 2026, before this round of work: `feature/recommendation` at `2a0af5b` (already containing `feature/sentiment` at `bb4f1af`) plus Ali's unpushed first chatbot version.

| Area | Found | Result now |
| --- | --- | --- |
| Recommendation module | Implemented and verified: 91 of 91 tests pass, real data loads | Used as is |
| Stored sentiment | Implemented and verified through `get_sentiment_summary` | Used as is |
| Live sentiment | Implemented, not verified here: needs torch and the weights | Optional, loaded on first use |
| NLU, state, clarification | Partial: built on a placeholder cuisine list | Rebuilt on the 19 published cuisines |
| Real mode | **Incorrect**: imported the sentiment module at startup, so it failed without torch | Fixed and tested |
| Sentiment statistics | **Incorrect**: counted neutral as its own group and sent unscored reviews to live models | Follow the reliability rules |
| Unknown restaurant | Partial: only said "not found" | Full fallback flow |
| "Why?", comparison, alternatives | Missing | Implemented |
| Arabic brand names | Missing: "كنتاكي" finds nothing because the data says "KFC" | Second search with the English spelling |
| Interface | Earlier design, did not match the brief | Rebuilt |
| Real-data tests | Missing | 32 tests on `revifood.db` |

Blockers: none for the chatbot. Outside its control: no restaurant photos, no aspect-level sentiment and no distances in the data.
