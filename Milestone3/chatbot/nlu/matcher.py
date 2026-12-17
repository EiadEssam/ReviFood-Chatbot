"""Phrase matching over tokens: exact, spelling-folded, then fuzzy."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Iterable, Sequence

from .text import Token, fold_latin, tokenize

_LATIN_ARTICLES = frozenset({"el", "al", "il", "the"})
FUZZY_THRESHOLD = 0.84
FUZZY_MIN_LENGTH = 5


@dataclass(frozen=True)
class Span:
    start: int
    end: int  # exclusive token index
    value: Any

    def covers(self, index: int) -> bool:
        return self.start <= index < self.end


class PhraseMatcher:
    """Finds known phrases; the longest phrase wins and spans never overlap."""

    def __init__(
        self,
        entries: Iterable[tuple[str, Any]],
        *,
        fuzzy: bool = False,
        strict: bool = False,
        possessive: bool = False,
        fold: bool = True,
    ) -> None:
        self._fuzzy = fuzzy
        self._strict = strict
        self._possessive = possessive
        self._fold = fold
        prepared: dict[tuple[str, ...], Any] = {}
        for phrase, value in entries:
            words = []
            for token in tokenize(phrase):
                if token.norm in _LATIN_ARTICLES:
                    continue
                word = token.norm
                if not strict and word.startswith("ال") and len(word) >= 5:
                    word = word[2:]
                words.append(word)
            if words:
                prepared.setdefault(tuple(words), value)
        self._entries = sorted(prepared.items(), key=lambda item: -len(item[0]))

    def find(self, tokens: Sequence[Token], taken: Iterable[int] = ()) -> list[Span]:
        used = set(taken)
        spans = self._scan(tokens, used, fuzzy=False)
        if self._fuzzy:
            spans += self._scan(tokens, used, fuzzy=True)
        return sorted(spans, key=lambda span: span.start)

    def _scan(
        self, tokens: Sequence[Token], used: set[int], *, fuzzy: bool
    ) -> list[Span]:
        spans = []
        for words, value in self._entries:
            for start in range(len(tokens)):
                end = self._match_at(tokens, start, words, used, fuzzy)
                if end is not None:
                    spans.append(Span(start, end, value))
                    used.update(range(start, end))
        return spans

    def _match_at(
        self,
        tokens: Sequence[Token],
        start: int,
        words: tuple[str, ...],
        used: set[int],
        fuzzy: bool,
    ) -> int | None:
        position = start
        for number, word in enumerate(words):
            while (
                number
                and position < len(tokens)
                and tokens[position].norm in _LATIN_ARTICLES
            ):
                position += 1
            if position >= len(tokens) or position in used:
                return None
            if not self._same(word, tokens[position], fuzzy):
                return None
            position += 1
        return position

    def _same(self, word: str, token: Token, fuzzy: bool) -> bool:
        if self._strict:
            return word == token.norm  # otherwise "the" would fold into "they"
        if word in token.forms:
            return True
        if self._possessive and word in token.owned_forms:
            return True
        folded = None if token.is_arabic else fold_latin(word)
        if self._fold and folded and len(word) >= 3 and folded in token.folds:
            return True
        if not fuzzy or len(word) < FUZZY_MIN_LENGTH:
            return False
        left, options = (word, token.forms) if token.is_arabic else (folded, token.folds)
        return any(
            len(option) >= FUZZY_MIN_LENGTH
            and option[0] == left[0]
            and SequenceMatcher(None, left, option).ratio() >= FUZZY_THRESHOLD
            for option in options
        )
