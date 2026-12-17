"""Query-side text handling.

Used for user *queries* only. Review text is never touched here: the sentiment
module owns review preprocessing.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import cached_property

from ...contracts import LanguageCode

_TOKEN = re.compile(r"(?:[^\W_]|[ً-ٰٟ'’])+")
_ARABIC = re.compile(r"[ء-ي]")
_LATIN = re.compile(r"[a-z]", re.IGNORECASE)
_ORDINAL_DIGIT = re.compile(r"^\d+(st|nd|rd|th)?$", re.IGNORECASE)
_ARABIZI_WORD = re.compile(r"^(?=.*[a-z])(?=.*[235679])[a-z235679]+$", re.IGNORECASE)
_ARABIZI_VOCABULARY = frozenset(
    "ayez awez ayz 3ayz fen feen fein wala akl matam mat3am mataem rasha7ly "
    "rashahly momken eh kwayes kwayesa helw gamb gambi ana fe fi fel tagamo3 "
    "tagamoa khames awel tany nefsy gaan shokran ezayak salam ahlan mawa3eed "
    "enwan raqam haga wareny hatly delwa2ty fih feh kol ya3ni mesh msh law sama7t taba3 bta3 bta3o btaa3 betaa3 ay aywa kaman".split()
)

_ARTICLES = ("وال", "فال", "بال", "كال", "لل", "ال")
_CLITICS = ("و", "ف", "ب", "ل", "ك")
_POSSESSIVES = ("هم", "ها", "ه")
_ARABIZI_DIGITS = {"5": "kh", "7": "h", "3": "a", "2": "", "6": "t", "9": "s"}
_FOLD = str.maketrans({"e": "i", "y": "i", "o": "u", "q": "k"})


def normalize_word(word: str) -> str:
    """Lower-case, strip diacritics, unify Arabic letter variants and digits."""
    word = unicodedata.normalize("NFKD", word)
    word = "".join(c for c in word if not unicodedata.combining(c))
    word = re.sub("['’ـ]", "", word).lower()
    word = word.replace("ى", "ي").replace("ة", "ه").replace("ٱ", "ا")
    word = "".join(
        str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c
        for c in word
    )
    return re.sub(r"([^\d])\1{2,}", r"\1", word)


def fold_latin(word: str) -> str:
    """Map spelling variants of one Arabizi/English word to one form.

    Example: "5ames", "khames" and "khamis" all fold to "khamis".
    """
    if not _ORDINAL_DIGIT.match(word):
        word = "".join(_ARABIZI_DIGITS.get(c, c) for c in word)
    return re.sub(r"(.)\1+", r"\1", word.translate(_FOLD))


@dataclass(frozen=True)
class Token:
    raw: str
    norm: str
    start: int
    end: int

    @cached_property
    def is_arabic(self) -> bool:
        return bool(_ARABIC.search(self.norm))

    @cached_property
    def forms(self) -> frozenset[str]:
        """The word itself plus versions without attached articles or prepositions."""
        forms = {self.norm}
        if self.is_arabic:
            for prefix in _ARTICLES:
                rest = self.norm[len(prefix) :]
                if self.norm.startswith(prefix) and len(rest) >= 3:
                    forms.add(rest)
            for prefix in _CLITICS:
                rest = self.norm[1:]
                shortest = 2 if prefix == "و" else 3  # "ومش" -> "مش"
                if self.norm.startswith(prefix) and len(rest) >= shortest:
                    forms.add(rest)
        elif self.norm[:2] in ("el", "al", "il") and len(self.norm) >= 6:
            forms.add(self.norm[2:])
        return frozenset(forms)

    @cached_property
    def owned_forms(self) -> frozenset[str]:
        """Forms left after removing a possessive ending (عنوانه -> عنوان)."""
        if not self.is_arabic:
            return frozenset()
        return frozenset(
            form[: -len(ending)]
            for form in self.forms
            for ending in _POSSESSIVES
            if form.endswith(ending) and len(form) - len(ending) >= 3
        )

    @cached_property
    def folds(self) -> frozenset[str]:
        if self.is_arabic:
            return frozenset()
        return frozenset(fold_latin(form) for form in self.forms)


def tokenize(text: str) -> tuple[Token, ...]:
    tokens = []
    for match in _TOKEN.finditer(text.replace("ـ", "ـ")):
        norm = normalize_word(match.group())
        if norm:
            tokens.append(Token(match.group(), norm, match.start(), match.end()))
    return tuple(tokens)


def detect_language(text: str) -> LanguageCode:
    """Cheap script and vocabulary based language identification."""
    has_arabic = bool(_ARABIC.search(text))
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9']+", text) if _LATIN.search(w)]
    if has_arabic:
        return LanguageCode.MIXED if words else LanguageCode.AR
    if not words:
        return LanguageCode.OTHER if re.search(r"[^\W\d_]", text) else LanguageCode.NONE
    arabizi = sum(
        1
        for w in words
        if w in _ARABIZI_VOCABULARY
        or (_ARABIZI_WORD.match(w) and not _ORDINAL_DIGIT.match(w))
    )
    return LanguageCode.ARABIZI if arabizi else LanguageCode.EN
