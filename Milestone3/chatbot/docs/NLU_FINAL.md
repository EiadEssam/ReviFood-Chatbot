# NLU final handover — E4c

## Runtime

The existing composition root enables E4c for real mode when
`REVIFOOD_NLU=e4c`. Streamlit, CLI and package entry points share that root.
The default without this flag remains E0.2 for reproducible research and
rollback. Mock mode remains deterministic. Restart the process after
changing the flag. No UI redesign or shared contract change is required.

The Streamlit application caches the engine. A small runtime adapter creates
an E4c worker per parse to avoid sharing growing research event lists and
per-worker outage flags across users. This changes the outage retry lifetime:
a subsequent request can try Ollama again. The E4c repair logic is unchanged.
The existing 15-second transport timeout is retained.

## Reported local evaluation

| Suite | E4b | E4c |
|---|---:|---:|
| Exposed 100-scenario regression | 76/100 | 100/100 |
| Fresh AI-authored smoke test | 11/20 | 20/20 |
| Regression turns | 166/190 | 190/190 |
| Fresh smoke turns | 28/37 | 37/37 |

E4c repaired 24 exposed scenarios and nine fresh smoke scenarios with no
observed regressions. P95 was 98.8 ms on regression and 88.6 ms on fresh smoke.
Only one LLM call was made across these 227 E4c turns. The simulated transport
outage passed five checks. These are results of the evaluation runner, not a
measurement of Streamlit or a new test of the runtime adapter. The exposed
100 cases informed development, and the new 20 were AI-authored, not an
independent human benchmark. No universal 100% accuracy claim is justified.

## Manual acceptance

Launch real Streamlit mode with the flag above. Try spontaneous Arabic,
English and Arabizi requests, follow-up phone/address questions, alternative
recommendations, exclusions, and reset. Check real restaurant identities,
no fabricated contact information, and preservation of the user's context.
Try an unsupported service request. If Ollama is unavailable, check that
ordinary requests still work and ambiguous exclusion requests clarify.

## Scope and limits

E4c uses rules plus a narrow local semantic modifier classifier, not an
open-ended LLM chatbot. Complex mixed exclusions and references may still
fail. The shared recommendation, ranking, sentiment, contracts and local
SQLite file are unchanged by this integration. No git operation is needed to
apply this patch. Review the local diff before any commit.
