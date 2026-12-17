"""Scores the routed NLU on labelled queries.

Run from the repository root: python -m Milestone3.chatbot.evaluation.nlu_eval
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ...contracts import NLUResult
from ..bootstrap import create_application
from ..nlu.cues import Cues, read_cues
from ..nlu.text import normalize_word
from ..state import new_conversation

DEVELOPMENT = Path(__file__).with_name("nlu_cases.json")
HELD_OUT = Path(__file__).with_name("nlu_heldout.json")


@dataclass
class Score:
    total: int = 0
    intent: int = 0
    exact: int = 0
    failures: list[str] = field(default_factory=list)


def check(case: dict, result: NLUResult, cues: Cues) -> list[str]:
    """Compare every slot; return a list of differences."""
    got = {
        "i": result.intent.value if not case.get("act") else None,
        "act": "compare" if cues.compare else "explain" if cues.explain else None,
        "l": result.location_id,
        "c": result.cuisine_id,
        "k": result.top_k,
        "n": result.restaurant_name,
        "e": result.error.code.value if result.error else None,
        "a": result.missing_fields[0] if result.ambiguities else None,
    }
    differences = []
    for key, value in got.items():
        wanted = case.get(key)
        if key == "n":
            if wanted is None:
                continue  # an unasked-for name guess is resolved by the search step
            value, wanted = _plain(value), _plain(wanted)
        if value != wanted:
            differences.append(f"{key}: expected {wanted!r}, got {value!r}")
    return differences


def _plain(text: str | None) -> str | None:
    return None if text is None else " ".join(normalize_word(w) for w in text.split())


def evaluate(path: Path = DEVELOPMENT) -> dict[str, Score]:
    engine = create_application("mock").engine
    scores: dict[str, Score] = defaultdict(Score)
    for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        message = case["q"]
        result = engine.understand_query(message, new_conversation())
        differences = check(case, result, read_cues(message))
        for group in (case["g"], "all"):
            score = scores[group]
            score.total += 1
            score.intent += not any(d.startswith(("i:", "act:")) for d in differences)
            score.exact += not differences
            if differences and group != "all":
                score.failures.append(f"{case['q']}  ->  {'; '.join(differences)}")
    return dict(scores)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    for title, path in (("Development set", DEVELOPMENT), ("Held-out set", HELD_OUT)):
        print(f"\n{title}")
        report(evaluate(path))


def report(scores: dict[str, Score]) -> None:
    print(f"{'group':<10}{'queries':>8}{'intent':>10}{'all slots':>11}")
    for group, score in scores.items():
        intent, exact = score.intent / score.total, score.exact / score.total
        print(f"{group:<10}{score.total:>8}{intent:>10.1%}{exact:>11.1%}")
    for score in scores.values():
        for failure in score.failures:
            print("  ", failure)


if __name__ == "__main__":
    main()
