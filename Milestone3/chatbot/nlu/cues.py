"""Message-level cues shared by the rule NLU and the dialogue manager.

The shared ``NLUResult`` has no slot for "the second one", "another one" or
"its phone number". These cues are read here, once, so that they work the same
way whichever NLU model the router picks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from . import lexicon as lx
from .matcher import PhraseMatcher, Span
from .text import Token, tokenize

_ASPECT_ORDER = tuple(lx.ASPECTS)


def _single(phrases: tuple[str, ...], **options: bool) -> PhraseMatcher:
    return PhraseMatcher(((phrase, True) for phrase in phrases), **options)


_STATIC_LOCATIONS = PhraseMatcher(
    [(a, k) for k, aliases in lx.LOCATION_ALIASES.items() for a in aliases], fuzzy=True
)
_THE_RESTAURANT = re.compile(
    r"\b(the|el|al)[\s-]+(restaurant|place|mat3am|matam)\b|(?<!\w)(المطعم|المكان)(?!\w)",
    re.IGNORECASE,
)
_MORE = _single(lx.MORE, strict=True)
_ANY = _single(lx.ANY_CUISINE, strict=True)
_RESET = _single(lx.RESET)
_PRONOUNS = _single(lx.PRONOUNS, strict=True)
_NEGATIVE = _single(lx.NEGATIVE_WORDS)
_POSITIVE = _single(lx.POSITIVE_WORDS)
_ORDINALS = PhraseMatcher([(a, n) for n, names in lx.ORDINALS.items() for a in names])
_ASPECTS = PhraseMatcher(
    [(a, key) for key, aliases in lx.ASPECTS.items() for a in aliases], possessive=True
)
_REVIEWS = _single(lx.REVIEW_WORDS, possessive=True)
_FILTERS = PhraseMatcher(
    [(a, key) for key, aliases in lx.UNAPPLIED_FILTERS.items() for a in aliases]
)
NEGATION = _single(lx.NEGATIONS)
DIRECT_NEGATION = _single(lx.DIRECT_NEGATIONS, strict=True)
COMPARE = _single(lx.COMPARE, possessive=True)
EXPLAIN = _single(lx.EXPLAIN)
_BOTH = _single(lx.BOTH, strict=True)
_UNSURE = _single(lx.UNSURE)
_GREETING = _single(lx.GREETINGS)
_THANKS = _single(lx.THANKS)
_HELP = _single(lx.HELP)
_COUNTED = frozenset(
    "مطعم مطاعم اماكن مكان اختيارات اقتراحات ترشيحات restaurants places options "
    "spots recommendations mat3am mata3em cafes كافيهات".split()
)
_COUNT_LEAD = frozenset(
    t.norm
    for phrase in lx.RECOMMEND_STRONG + lx.SUPERLATIVES + ("هات", "هاتلي", "اديني", "give", "me", "show")
    for t in tokenize(phrase)
)
_NUMBER_LEAD = frozenset({"رقم", "نمره", "number", "no", "option", "raqam", "rakam"})
MAX_RESULTS = 10


@dataclass(frozen=True)
class Cues:
    ordinals: tuple[int, ...] = ()  # 1-based; -1 means "the last one"
    pronoun: bool = False
    more: bool = False
    any_cuisine: bool = False
    plain_no: bool = False
    reset: bool = False
    greeting: bool = False
    thanks: bool = False
    help: bool = False
    aspects: tuple[str, ...] = ()
    review_filter: str | None = None  # "negative", "positive" or None
    unapplied_filters: tuple[str, ...] = ()
    count: int | None = None
    unsure: bool = False  # "I don't know"
    compare: bool = False
    explain: bool = False
    both: bool = False  # "these two"
    service: bool = False  # asks for something we do not offer: order, book, pay
    rejects: tuple[str, ...] = ()  # cuisine ids ruled out; set by the engine

    @property
    def ordinal(self) -> int | None:
        return self.ordinals[0] if self.ordinals else None

    @property
    def refers_to_restaurant(self) -> bool:
        return self.ordinal is not None or self.pronoun


def covered(spans: list[Span]) -> set[int]:
    return {i for span in spans for i in range(span.start, span.end)}


def read_cues(message: str, tokens: tuple[Token, ...] | None = None) -> Cues:
    tokens = tokenize(message) if tokens is None else tokens
    # "التجمع الأول" must not read as "the first one".
    places = covered(_STATIC_LOCATIONS.find(tokens))
    more_spans = _MORE.find(tokens, places)
    used = places | covered(more_spans)
    count, count_at = _read_count(tokens, used)
    if count_at is not None:
        used = used | {count_at}
    ordinals = _read_ordinals(message, tokens, used)
    # "التاني" is the second one; a bare "تاني" asks for another.
    again = [t.norm for t in tokens] in (["تاني"], ["تانيه"])
    if again:
        ordinals = ()

    aspects = {span.value for span in _ASPECTS.find(tokens, used)}
    if "phone" in aspects and _is_ordinal_number_only(tokens):
        aspects.discard("phone")
    owned = any(
        token.owned_forms & _OWNABLE for i, token in enumerate(tokens) if i not in used
    )
    negative = bool(_NEGATIVE.find(tokens, used))
    positive = bool(_POSITIVE.find(tokens, used))
    return Cues(
        ordinals=ordinals,
        pronoun=owned
        or bool(_PRONOUNS.find(tokens, used))
        or bool(_THE_RESTAURANT.search(message)),
        more=again or bool(more_spans),
        any_cuisine=bool(
            _ANY.find(tokens, places | covered(more_spans))
        ) and not (
            more_spans
            and all(t.norm != "cuisine" for t in tokens)
            and [t.norm for t in tokens] in (
                ["any", "other", "places"],
                ["any", "other", "options"],
                ["any", "other", "restaurants"],
                ["any", "more", "options"],
            )
        ),
        plain_no=" ".join(t.norm for t in tokens) in lx.PLAIN_NO,
        reset=bool(_RESET.find(tokens, places)),
        greeting=bool(_GREETING.find(tokens)),
        thanks=bool(_THANKS.find(tokens)),
        help=bool(_HELP.find(tokens)),
        aspects=tuple(a for a in _ASPECT_ORDER if a in aspects),
        review_filter=(
            None if negative == positive else "negative" if negative else "positive"
        ),
        unapplied_filters=tuple(
            dict.fromkeys(span.value for span in _FILTERS.find(tokens))
        ),
        count=count,
        unsure=bool(_UNSURE.find(tokens)),
        compare=bool(COMPARE.find(tokens)),
        explain=bool(EXPLAIN.find(tokens)) and not more_spans,  # "بديل ليه"
        both=bool(_BOTH.find(tokens)),
    )


def _ownable() -> frozenset[str]:
    words = [w for aliases in lx.ASPECTS.values() for w in aliases]
    words += list(lx.REVIEW_WORDS) + list(lx.NEGATIVE_WORDS)
    return frozenset(
        t.norm for word in words for t in tokenize(word) if t.is_arabic
    ) - {"الناس"}


_OWNABLE = _ownable()


def _read_count(
    tokens: tuple[Token, ...], used: set[int]
) -> tuple[int | None, int | None]:
    for i, token in enumerate(tokens):
        if i in used:
            continue
        if token.norm in ("مطعمين", "مكانين"):
            return 2, i
        spoken = lx.NUMBER_WORDS.get(token.norm)
        if spoken is None and not token.norm.isdigit():
            continue
        value = spoken or int(token.norm[:4])
        after = tokens[i + 1] if i + 1 < len(tokens) else None
        before = tokens[i - 1] if i else None
        counted = after is not None and after.forms & _COUNTED
        led = before is not None and before.forms & _COUNT_LEAD
        numbered = before is not None and before.forms & _NUMBER_LEAD
        if (counted or led) and not numbered:
            return max(1, min(value, MAX_RESULTS)), i
    return None, None


def _read_ordinals(
    message: str, tokens: tuple[Token, ...], used: set[int]
) -> tuple[int, ...]:
    spans = _ORDINALS.find(tokens, used)
    if spans:
        return tuple(dict.fromkeys(span.value for span in spans))
    hashed = re.search(r"#\s*(\d{1,2})\b", message)
    if hashed:
        return (int(hashed.group(1)),)
    for i, token in enumerate(tokens):
        if i in used or not token.norm.isdigit() or len(token.norm) > 2:
            continue
        if len(tokens) == 1 or (i and tokens[i - 1].forms & _NUMBER_LEAD):
            return (int(token.norm),)
    return ()


def _is_ordinal_number_only(tokens: tuple[Token, ...]) -> bool:
    """True for "رقم 2" (item number two) as opposed to a phone number request."""
    leads = [i for i, t in enumerate(tokens) if t.forms & _NUMBER_LEAD]
    return bool(leads) and all(
        i + 1 < len(tokens) and tokens[i + 1].norm.isdigit() for i in leads
    )
