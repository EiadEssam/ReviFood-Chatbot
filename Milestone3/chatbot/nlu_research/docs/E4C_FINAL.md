# E4c: practical finishing patch

Opt-in extension of E4b. Existing engine hook, state, contracts, database, ranking, sentiment, E4b code and its hashes remain unchanged. No dependencies added. The existing E4b Qwen transport/schema remains in use for the narrow recommendation repair task; E4c adds conservative deterministic guards for common language and context failures, not a general LLM parser. No benchmark ID or answer lookup is used at runtime.

Run from the repository root, after extracting into `Milestone3/chatbot`:

```powershell
& $python "$root\experiments\run_final_e4c.py" --run-id e4c_final_v1
```

This compares E4b and E4c on the exposed 100-scenario regression suite and on 20 newly authored smoke scenarios (37 turns). Separate reports are saved. A simulated transport outage checks safe clarification, context retention and the next request; it does not stop the local Ollama server. Warmups are excluded from turn latency. The original eight frozen source hashes are checked before running. Results are never overwritten. Run IDs must be new.

Validation during patch creation: Python compilation, frozen hash checks, diagnostic parsing using checkpoint RuleBasedNLU, Cues, Contextualizer and actual SQLite cuisine metadata with a minimal substitute for unavailable shared contract definitions and recommendation service; simulated transport success and failure assertions. These are not an actual full-engine or Ollama run. The fresh cases are AI-authored and are not independently human-validated. The 100-case set was used for development of E4c and is not an independent final benchmark.

Limitations: heuristic semantic patterns, complex mixed positive/negative cuisines, explicit name/reference ambiguities, location changes in complex requests, generic unsupported-service response, no new free-form generation. E4c remains opt-in for evaluation; the UI/default application has not been switched to it. Only integrate after checking the paired results and regression IDs. No commit, merge, or change to the sentiment/recommendation packages.
