# Integration Plan

## Branch flow

1. Start from `develop`.
2. Create or update the owner's feature branch.
3. Keep work inside `Milestone3/<owner-module>/` except for agreed shared
   contract changes.
4. Use `Milestone3/tests/fixtures.py` to develop without waiting for the
   other modules.
5. Run the contract tests from the repository root.
6. Open a pull request into `develop`; do not merge or push automatically.

## Integration order

1. Agree on shared contract changes in `Milestone3/contracts/`.
2. Integrate Yassin's sentiment implementation.
3. Integrate Eyad's recommendation implementation.
4. Integrate Ali's chatbot implementation.

The chatbot should depend on the recommendation protocol, not on a concrete
database or ranking implementation.

## Required checks

```powershell
python -m unittest discover -s Milestone3/tests -p "test_*.py" -v
```

The feature branch must preserve the public signatures documented in
`INTEGRATION_CONTRACT.md`. Any signature change requires a coordinated
contract update and test update.
