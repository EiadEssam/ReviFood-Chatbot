# REVI_FOOD Milestone 3 Foundation

This directory is the shared engineering foundation for Milestone 3. It is
contract-only: it does not train models, connect to a database, rank
restaurants, or implement a chatbot.

## Structure

- `contracts/`: shared dataclasses, enums, exceptions, and protocols.
- `sentiment/`: Yassin's public interface; currently a documented stub.
- `recommendation/`: Eyad's public interface; currently a documented stub.
- `chatbot/`: Ali's public interface; currently a documented stub.
- `tests/fixtures.py`: deterministic mock data and mock services.
- `tests/test_contracts.py`: standard-library contract tests.
- `docs/`: repository audit and integration planning.
- `INTEGRATION_CONTRACT.md`: exact schemas, identifiers, interfaces, and
  error behavior.
- `AGENTS.md`: rules for the three feature branches.

## Run tests

From the repository root:

```powershell
python -m unittest discover -s Milestone3/tests -p "test_*.py" -v
```

The foundation uses only the Python standard library. `requirements.txt` is
therefore intentionally dependency-free.

## Ownership

- Yassin: `sentiment/` and sentiment preprocessing/model integration.
- Eyad: `recommendation/` and database/retrieval/ranking integration.
- Ali: `chatbot/` and NLU/conversation/UI integration.

The shared contracts are owned jointly. Changes to a contract require
agreement from all three owners before integration.
