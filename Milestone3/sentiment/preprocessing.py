"""Reusable text preprocessing extracted from the Milestone 1 notebook."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Sequence
import unicodedata

import emoji as _emoji


URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
PHONE_RE = re.compile(r"(\+?\d[\d\s\-]{8,}\d)")
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2B06\u2764]"
)
CURLY = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
ALLOWED_PUNCT = set(".,!?;:'\"-()/%&+؟،؛")

DIAC_TATWEEL = re.compile(r"[\u064B-\u0652\u0670\u0640]")
REPEAT_RE = re.compile(r"([^\W\d_])\1{2,}")

AR_RE = re.compile(r"[\u0600-\u06FF]")
LA_RE = re.compile(r"[A-Za-z]")
ARABIZI_WORDS = {
    "mesh",
    "msh",
    "kteer",
    "ktir",
    "gamed",
    "gameel",
    "helw",
    "7elw",
    "wallahi",
    "yasta",
    "ya3ny",
    "3ala",
    "feh",
    "elly",
    "tamam",
    "ezzay",
    "keda",
    "kda",
    "3aref",
    "3shan",
    "3ashan",
}
ARABIZI_TOKEN = re.compile(
    r"^(?:[A-Za-z]+[23567 89][A-Za-z]*|[23567 89][A-Za-z]+)$".replace(
        " ", ""
    )
)
ORDINAL = re.compile(r"^\d+(st|nd|rd|th)$", re.I)

TOKEN_RE = re.compile(r"[\u0600-\u06FF]+|[A-Za-z\u00C0-\u024F0-9_']+")
EN_STOP = set(
    "a an the and or but of to in on at for with is are was were be been "
    "am it its this that these those i me my we our you your he she they "
    "them their there here as by from so very just also".split()
)
AR_STOP = set("في من علي الي عن ان انا هو هي هم ده دي دا ديه كان كانت و ف ب ل ك لي لو او ثم كل".split())
KEEP_NEG = set(
    "not no never nor don't didn't doesn't isn't wasn't can't won't dont "
    "cant wont مش مو ما لا غير بدون ولا لم لن ليس".split()
)
STOP = (EN_STOP | AR_STOP) - KEEP_NEG


@dataclass(frozen=True)
class PreprocessedText:
    text_raw: str
    text_src: str
    text_clean: str
    text_emoji_text: str
    text_model: str
    text_final: str
    text_tfidf: str
    language: str
    has_elongation: bool
    n_words: int
    n_tokens: int
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class PreprocessedReview(PreprocessedText):
    owner_reply_copy: bool


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        try:
            return bytes(value).decode("utf-8")
        except (UnicodeError, ValueError):
            return ""
    return ""


def strip_translation(text: Any, text_translated: Any = None) -> str:
    """Remove an appended machine translation using the notebook's rules."""
    source = _coerce_text(text)
    translated = _coerce_text(text_translated)
    if translated and len(translated.strip()) >= 20:
        index = source.find(translated.strip()[:40])
        if index > 0:
            return source[:index].strip()

    for match in re.finditer(r"\n\s*\n", source):
        head = source[: match.start()]
        tail = source[match.end() :]
        arabic_head = len(AR_RE.findall(head))
        latin_tail = len(LA_RE.findall(tail))
        arabic_tail = len(AR_RE.findall(tail))
        latin_head = len(LA_RE.findall(head))
        if (
            arabic_head >= 20
            and latin_tail >= 40
            and arabic_tail <= 0.1 * latin_tail
            and latin_head <= 0.2 * arabic_head
        ):
            return head.strip()
    return source


def remove_noise(text: Any) -> str:
    source = _coerce_text(text)
    source = URL_RE.sub(" ", source)
    source = PHONE_RE.sub(" ", source)
    source = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufe0f]", "", source)
    source = source.translate(CURLY)
    source = "".join(
        character
        if (
            unicodedata.category(character)[0] in "LNM"
            or character.isspace()
            or character in ALLOWED_PUNCT
            or EMOJI_RE.match(character)
        )
        else " "
        for character in source
    )
    return re.sub(r"\s+", " ", source).strip()


def is_owner_reply_copy(text: Any, reply: Any) -> bool:
    source = _coerce_text(text)
    owner_reply = _coerce_text(reply)
    return bool(owner_reply.strip() and source.strip() == owner_reply.strip())


def normalize_arabic(text: Any, ta_marbuta: bool = False) -> str:
    source = _coerce_text(text)
    source = DIAC_TATWEEL.sub("", source)
    source = re.sub("[أإآ]", "ا", source)
    source = source.replace("ى", "ي")
    if ta_marbuta:
        source = source.replace("ة", "ه")
    return source


def reduce_repeats(text: Any) -> str:
    source = _coerce_text(text)
    source = re.sub(r"([\u0600-\u06FF])\1{2,}", r"\1", source)
    return re.sub(r"([A-Za-z])\1{2,}", r"\1\1", source)


def has_elongation(text: Any) -> bool:
    return bool(REPEAT_RE.search(_coerce_text(text)))


def emoji_to_text(text: Any) -> str:
    source = _coerce_text(text)
    if _emoji is None:
        raise RuntimeError(
            "emoji==2.2.0 is required for deterministic preprocessing"
        )
    source = _emoji.demojize(source, delimiters=(" ", " "))
    return re.sub(r"\s+", " ", source).strip()


def arabizi_flag(text: Any) -> bool:
    source = _coerce_text(text)
    tokens = re.findall(r"[A-Za-z0-9']+", source)
    hits = sum(
        1
        for token in tokens
        if not ORDINAL.match(token)
        and (
            (len(token) >= 4 and ARABIZI_TOKEN.match(token))
            or token.lower() in ARABIZI_WORDS
        )
    )
    return (
        hits >= 1
        and hits / max(len(tokens), 1) >= 0.15
        and not AR_RE.search(source)
    )


def detect_language(text: Any) -> str:
    source = _coerce_text(text)
    arabic = len(AR_RE.findall(source))
    latin = len(LA_RE.findall(source))
    other = sum(
        1
        for character in source
        if character.isalpha()
        and not AR_RE.match(character)
        and not LA_RE.match(character)
    )
    if arabic + latin + other == 0:
        return "none"
    if other > arabic + latin:
        return "other"
    arabic_ratio = arabic / (arabic + latin)
    if arabic_ratio >= 0.8:
        return "ar"
    if arabic_ratio <= 0.2:
        return "arabizi" if arabizi_flag(source) else "en"
    return "mixed"


def clean_text(text: Any, ta_marbuta: bool = False) -> str:
    source = remove_noise(text)
    source = normalize_arabic(source, ta_marbuta)
    return reduce_repeats(source)


def tokenize(text: Any) -> tuple[str, ...]:
    return tuple(TOKEN_RE.findall(_coerce_text(text)))


def to_tfidf_text(tokens: Sequence[str], fallback: Any) -> str:
    kept = [token for token in tokens if token not in STOP]
    return " ".join(kept) if kept else _coerce_text(fallback)


def make_final(text: Any) -> str:
    source = _coerce_text(text)
    source = re.sub(r"[^\w\s]|[\u060c\u061b\u061f_]", " ", source.lower())
    return re.sub(r"\s+", " ", source).strip()


def preprocess_text(
    text: Any,
    text_translated: Any = None,
    ta_marbuta: bool = False,
) -> PreprocessedText:
    """Run the notebook text pipeline without pandas or network access."""
    text_raw = _coerce_text(text)
    text_src = strip_translation(text_raw, text_translated)
    text_clean = clean_text(text_src, ta_marbuta)
    text_emoji_text = emoji_to_text(text_clean)
    text_model = text_emoji_text.lower()
    tokens = tokenize(text_model)
    return PreprocessedText(
        text_raw=text_raw,
        text_src=text_src,
        text_clean=text_clean,
        text_emoji_text=text_emoji_text,
        text_model=text_model,
        text_final=make_final(text_model),
        text_tfidf=to_tfidf_text(tokens, text_model),
        language=detect_language(text_src),
        has_elongation=has_elongation(text_src),
        n_words=len(text_clean.split()),
        n_tokens=len(tokens),
        tokens=tokens,
    )


def preprocess_review(
    text: Any,
    text_translated: Any = None,
    response_from_owner_text: Any = None,
    ta_marbuta: bool = False,
) -> PreprocessedReview:
    """Run the text pipeline and preserve the notebook owner-reply flag."""
    text_raw = _coerce_text(text)
    processed = preprocess_text(
        text_raw,
        text_translated=text_translated,
        ta_marbuta=ta_marbuta,
    )
    return PreprocessedReview(
        text_raw=processed.text_raw,
        text_src=processed.text_src,
        text_clean=processed.text_clean,
        text_emoji_text=processed.text_emoji_text,
        text_model=processed.text_model,
        text_final=processed.text_final,
        text_tfidf=processed.text_tfidf,
        language=processed.language,
        has_elongation=processed.has_elongation,
        n_words=processed.n_words,
        n_tokens=processed.n_tokens,
        tokens=processed.tokens,
        owner_reply_copy=is_owner_reply_copy(
            text_raw, response_from_owner_text
        ),
    )


def flag_exact_duplicates(cleaned_texts: Sequence[Any]) -> tuple[bool, ...]:
    """Flag every occurrence after the first exact cleaned-text match."""
    seen: set[str] = set()
    flags: list[bool] = []
    for text in cleaned_texts:
        cleaned = _coerce_text(text)
        flags.append(cleaned in seen)
        seen.add(cleaned)
    return tuple(flags)


def _char_wb_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    ngrams: list[str] = []
    for word in text.split():
        padded = f" {word} "
        for size in range(min_n, max_n + 1):
            ngrams.extend(
                padded[index : index + size]
                for index in range(len(padded) - size + 1)
            )
    return ngrams


def _tfidf_vector(text: str) -> dict[str, float]:
    counts = Counter(_char_wb_ngrams(text))
    return dict(counts)


def flag_near_duplicates(
    text_models: Sequence[Any],
    threshold: float = 0.90,
) -> tuple[bool, ...]:
    """Pure-standard-library char n-gram near-duplicate flags."""
    vectors = [_tfidf_vector(_coerce_text(text)) for text in text_models]
    document_frequency: Counter[str] = Counter()
    for vector in vectors:
        document_frequency.update(vector.keys())

    document_count = len(vectors)
    weighted: list[dict[str, float]] = []
    norms: list[float] = []
    for vector in vectors:
        row = {
            gram: count
            * (
                math.log(
                    (1 + document_count) / (1 + document_frequency[gram])
                )
                + 1.0
            )
            for gram, count in vector.items()
        }
        norm = math.sqrt(sum(value * value for value in row.values()))
        weighted.append(row)
        norms.append(norm)

    flags = [False] * document_count
    for later in range(document_count):
        if norms[later] == 0.0:
            continue
        for earlier in range(later):
            if norms[earlier] == 0.0:
                continue
            dot = sum(
                value * weighted[earlier].get(gram, 0.0)
                for gram, value in weighted[later].items()
            )
            similarity = dot / (norms[later] * norms[earlier])
            if similarity >= threshold:
                flags[later] = True
                break
    return tuple(flags)


def near_duplicate_matches(
    text_models: Sequence[Any],
    reference_text_models: Sequence[Any],
    threshold: float = 0.90,
) -> tuple[bool, ...]:
    """Return whether each text matches any reference text."""
    reference_vectors = [
        _tfidf_vector(_coerce_text(text))
        for text in reference_text_models
    ]
    candidate_vectors = [
        _tfidf_vector(_coerce_text(text))
        for text in text_models
    ]
    document_frequency: Counter[str] = Counter()
    for vector in reference_vectors + candidate_vectors:
        document_frequency.update(vector.keys())

    document_count = len(reference_vectors) + len(candidate_vectors)

    def weighted(vector: dict[str, float]) -> tuple[dict[str, float], float]:
        row = {
            gram: count
            * (
                math.log(
                    (1 + document_count)
                    / (1 + document_frequency[gram])
                )
                + 1.0
            )
            for gram, count in vector.items()
        }
        norm = math.sqrt(sum(value * value for value in row.values()))
        return row, norm

    reference_weighted = [
        weighted(vector) for vector in reference_vectors
    ]
    candidate_weighted = [
        weighted(vector) for vector in candidate_vectors
    ]

    matches: list[bool] = []
    for candidate, candidate_norm in candidate_weighted:
        matched = False
        if candidate_norm != 0.0:
            for reference, reference_norm in reference_weighted:
                if reference_norm == 0.0:
                    continue
                dot = sum(
                    value * reference.get(gram, 0.0)
                    for gram, value in candidate.items()
                )
                similarity = dot / (candidate_norm * reference_norm)
                if similarity >= threshold:
                    matched = True
                    break
        matches.append(matched)
    return tuple(matches)


__all__ = [
    "PreprocessedReview",
    "PreprocessedText",
    "arabizi_flag",
    "clean_text",
    "detect_language",
    "emoji_to_text",
    "flag_exact_duplicates",
    "flag_near_duplicates",
    "has_elongation",
    "is_owner_reply_copy",
    "make_final",
    "near_duplicate_matches",
    "normalize_arabic",
    "preprocess_review",
    "preprocess_text",
    "reduce_repeats",
    "remove_noise",
    "strip_translation",
    "to_tfidf_text",
    "tokenize",
]
