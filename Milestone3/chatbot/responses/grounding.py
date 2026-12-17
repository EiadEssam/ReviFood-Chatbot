"""Checks a generated reply against the facts it was given.

Templates are safe by construction. This guard exists for the models the team
may add later: a reply containing a number, link, or quotation that is not in
the facts is rejected and the template is used instead.

Known limit: it cannot judge free-form opinions such as "people love it", nor
an unquoted invented name. A generative model still needs human evaluation.
"""

from __future__ import annotations

import dataclasses
import re
from enum import Enum
from typing import Any, Iterator, Mapping

from ..nlu.text import normalize_word
from .facts import Facts

_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"'»”)]+", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:[.,:٫]\d+)*")
_QUOTE = re.compile(r"[\"“«]([^\"”»]{3,})[\"”»]")


def find_violations(text: str, facts: Facts) -> tuple[str, ...]:
    """Return every unsupported number, link or quotation; empty means grounded."""
    evidence = [str(value) for value in _leaves(facts)]
    violations = []

    for url in _URL.findall(text):
        if not any(url.rstrip(".,،") in value for value in evidence):
            violations.append(f"link: {url}")
    remaining = _URL.sub(" ", text)

    allowed = set()
    for value in evidence:
        allowed.update(_numbers(value))
    for size in (facts.options, facts.restaurants, facts.reviews, facts.profiles):
        allowed.update(str(n) for n in range(1, len(size) + 1))
    for number in _numbers(remaining):
        if number not in allowed:
            violations.append(f"number: {number}")

    corpus = [_squash(value) for value in evidence]
    for quote in _QUOTE.findall(remaining):
        wanted = _squash(quote.rstrip("….").strip())
        if wanted and not any(wanted in value for value in corpus):
            violations.append(f"quotation: {quote[:40]}")
    return tuple(violations)


def _leaves(value: Any) -> Iterator[Any]:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, Enum):
        yield value.value
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            yield from _leaves(getattr(value, field.name))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _leaves(key)
            yield from _leaves(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _numbers(text: str) -> set[str]:
    ascii_text = "".join(
        normalize_word(c) if c.isdigit() and not c.isascii() else c for c in text
    )
    plain = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", ascii_text)  # 2,130 -> 2130
    return {n.replace("٫", ".") for n in _NUMBER.findall(plain)}


def _squash(text: str) -> str:
    return " ".join(re.sub(r"<br\s*/?>", " ", text).split()).casefold()
