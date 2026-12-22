"""Pure functions that turn facts into safe HTML. Nothing here imports Streamlit.

Every value from the data is escaped, only http(s) links are rendered, and
restaurant names and reviews keep their original wording.
"""

from __future__ import annotations

import re
from html import escape
from urllib.parse import urlsplit

from ...contracts import RestaurantRecord, ReviewRecord
from ..evidence import PlaceProfile, SentimentSummary, is_trusted, review_text
from ..responses.templates import day_name, reasons
from .art import art_class
from .strings import text


def _line(html: str) -> str:
    """One line per block: a blank line would end an HTML block in Markdown."""
    return re.sub(r"\s*\n\s*", "", html)


def _safe(value: object) -> str:
    cleaned = escape(str(value).strip(), quote=True)
    return re.sub(r"(?:\r?\n)+", "<br>", cleaned)


def _data(value: object) -> str:
    """Text from the data, isolated so English and Arabic do not reorder each other."""
    return f"<bdi>{_safe(value)}</bdi>"


def safe_url(url: str | None) -> str | None:
    if not url:
        return None
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    return escape(url.strip(), quote=True)


def _link(url: str | None, label: str) -> str | None:
    target = safe_url(url)
    if target is None:
        return None
    return f'<a href="{target}" target="_blank" rel="noopener noreferrer">{escape(label)}</a>'


# Page furniture ---------------------------------------------------------------


def brand(language: str) -> str:
    return (
        '<div class="rv-brand"><div class="rv-mark" dir="ltr">Revi<span>food</span></div>'
        f'<span class="rv-ai">{text("ai", language)}</span></div>'
    )


def hero(language: str) -> str:
    script = f"rv-is-{language}"
    return _line(
        f"""<div class="rv-hero {script}">
        <div class="rv-title" role="heading" aria-level="1">{text("hero_1", language)}
        <br><em>{text("hero_2", language)}</em></div>
        <p class="rv-tagline">{text("tagline", language)}</p></div>"""
    )


def mock_banner(language: str) -> str:
    return f'<div class="rv-mock" role="note">{text("mock_banner", language)}</div>'


def note(message: str) -> str:
    return f'<p class="rv-note">{_safe(message)}</p>'


def user_message(message: str) -> str:
    return f'<div class="rv-user"><div dir="auto">{_safe(message)}</div></div>'


def bot_message(message: str, language: str) -> str:
    # Fixed direction: an Arabic reply may start with an English restaurant name.
    direction = "rtl" if language == "ar" else "ltr"
    return f'<div class="rv-bot" dir="{direction}">{_safe(message)}</div>'


def typing(label: str, language: str) -> str:
    """Bot bubble with animated dots, shown while the model is working."""
    direction = "rtl" if language == "ar" else "ltr"
    return (
        f'<div class="rv-bot rv-typing" dir="{direction}" role="status" aria-live="polite">'
        f'<span class="rv-dots"><i></i><i></i><i></i></span>'
        f'<span class="rv-typing-label">{_safe(label)}</span></div>'
    )


# Restaurants --------------------------------------------------------------------


def media(place: RestaurantRecord, language: str, number: int | None = None) -> str:
    """Photo if the data ever has one, otherwise the cuisine illustration.

    The illustration is always painted behind, so a broken photo shows it.
    """
    photo = safe_url(getattr(place, "image_url", None))
    image = f'<img src="{photo}" alt="" loading="lazy">' if photo else ""
    badge = f'<span class="rv-number">{number}</span>' if number is not None else ""
    label = escape(text("illustration", language), quote=True)
    return (
        f'<div class="rv-media {art_class(place.cuisine_id, getattr(place, "title", ""))}" role="img" '
        f'aria-label="{label}" title="{label}">{image}{badge}</div>'
    )


def rating(place: RestaurantRecord, language: str) -> str:
    if place.total_score is None:
        return f'<p class="rv-rating rv-quiet">{text("no_rating", language)}</p>'
    count = (
        f"<span>{text('google_ratings', language, n=f'{place.reviews_count:,}')}</span>"
        if place.reviews_count is not None
        else ""
    )
    return (
        f'<p class="rv-rating"><b><i aria-hidden="true">★</i>{place.total_score}</b>{count}</p>'
    )


def sentiment(summary: SentimentSummary, language: str) -> str:
    """Trusted sentiment, always apart from the Google rating."""
    title = f'<p class="rv-label">{text("trusted", language)}</p>'
    if not summary.enough:
        return _line(
            f"""<div class="rv-sentiment">{title}
            <p class="rv-limited">{text("limited", language)}
            <span>{text("limited_n", language, n=summary.trusted)}</span></p></div>"""
        )
    parts = (
        ("positive", summary.positive),
        ("negative", summary.negative),
        ("excluded", summary.excluded),
    )
    bar = "".join(
        f'<span class="rv-{name}" style="flex-grow:{n}"></span>' for name, n in parts if n
    )
    excluded_help = escape(text("excluded_help", language), quote=True)
    legend = "".join(
        f'<li class="rv-{name}"{f" title={chr(34)}{excluded_help}{chr(34)}" if name == "excluded" else ""}>'
        f'{text(f"{name}_n", language, n=n)}</li>'
        for name, n in parts
    )
    headline = text(
        "percent", language, p=summary.positive_percent, n=summary.trusted
    )
    return _line(
        f"""<div class="rv-sentiment">{title}<p class="rv-percent">{headline}</p>
        <div class="rv-bar" role="img" aria-label="{escape(headline, quote=True)}">{bar}</div>
        <ul class="rv-legend">{legend}</ul></div>"""
    )


def _name(place: RestaurantRecord) -> str:
    # A plain div: Streamlit adds anchor links to real heading tags.
    return f'<div class="rv-name" role="heading" aria-level="2">{_data(place.title)}</div>'


def _where(profile: PlaceProfile, language: str) -> str:
    food = profile.cuisine
    if profile.rank is not None and profile.place.category_name:
        food = profile.cuisine or profile.place.category_name
    parts = [food, profile.area or text("area_unknown", language)]
    if profile.place.price:
        parts.append(profile.place.price)
    items = "".join(f"<span>{_data(part)}</span>" for part in parts if part)
    phone = (
        f'<span class="rv-phone"><bdi dir="ltr">{_safe(profile.place.phone)}</bdi></span>'
        if profile.place.phone
        else ""
    )
    closed = (
        text("closed", language)
        if profile.place.permanently_closed
        else text("closed_now", language)
        if profile.place.temporarily_closed
        else None
    )
    tag = f'<span class="rv-closed">{closed}</span>' if closed else ""
    return f'<p class="rv-where">{items}{phone}{tag}</p>'


def in_data(profile: PlaceProfile, language: str) -> str:
    n = profile.reviews_in_data
    label = text("in_data", language, n=n) if n else text("no_reviews", language)
    return f'<p class="rv-quiet rv-count">{label}</p>'


def place_card(profile: PlaceProfile, language: str, number: int | None = None) -> str:
    """Recommendation card. The number is what "the first one" refers to."""
    place = profile.place
    why = ""
    if profile.rank is not None:
        points = "".join(f"<li>{_safe(reason)}</li>" for reason in reasons(profile, language))
        why = f'<div class="rv-why"><p class="rv-label">{text("why", language)}</p><ul>{points}</ul></div>'
    link = _link(place.url, text("open_map", language))
    top = " rv-top" if number == 1 else ""
    return _line(
        f"""<div class="rv-card{top}">{media(place, language, number)}
        <div class="rv-body">{_name(place)}{_where(profile, language)}
        {rating(place, language)}{sentiment(profile.sentiment, language)}
        {in_data(profile, language)}{why}
        {f'<p class="rv-links">{link}</p>' if link else ""}</div></div>"""
    )


def choice_row(number: int, profile: PlaceProfile, language: str) -> str:
    """Compact entry for "which branch do you mean?"."""
    place = profile.place
    address = f'<p class="rv-quiet">{_data(place.address)}</p>' if place.address else ""
    return _line(
        f"""<div class="rv-choice"><span class="rv-number">{number}</span><div>
        {_name(place)}{_where(profile, language)}{address}{rating(place, language)}</div></div>"""
    )


def comparison(profiles: tuple[PlaceProfile, ...], language: str) -> str:
    cells = "".join(
        f"""<div class="rv-side">{media(p.place, language)}{_name(p.place)}
        {_where(p, language)}{rating(p.place, language)}
        {sentiment(p.sentiment, language)}{in_data(p, language)}</div>"""
        for p in profiles
    )
    return _line(f'<div class="rv-versus">{cells}</div>')


_FIELDS = ("address", "phone", "hours", "price", "menu", "website", "map")


def contact(place: RestaurantRecord, language: str, asked: tuple[str, ...] = ()) -> str:
    """Stored facts. Empty fields are skipped unless the user asked for them."""

    def value(field: str) -> str | None:
        if field == "address":
            return _data(place.address) if place.address else None
        if field == "phone":
            return f'<bdi dir="ltr">{_safe(place.phone)}</bdi>' if place.phone else None
        if field == "hours":
            return _hours(place, language)
        if field == "price":
            return _data(place.price) if place.price else None
        if field == "menu":
            return _link(place.menu, text("open_menu", language)) or (
                _data(place.menu) if place.menu else None
            )
        if field == "website":
            return _link(place.website, text("open_website", language))
        return _link(place.url, text("open_map", language))

    first = [field for field in asked if field in _FIELDS]
    rows = []
    for field in first + [f for f in _FIELDS if f not in first]:
        content = value(field)
        if content is None and field not in first:
            continue
        missing = f'<span class="rv-quiet">{text("missing", language)}</span>'
        mark = ' class="rv-asked"' if field in first else ""
        rows.append(
            f"<div{mark}><dt>{text(field, language)}</dt><dd>{content or missing}</dd></div>"
        )
    return f'<dl class="rv-contact">{"".join(rows)}</dl>' if rows else ""


def _hours(place: RestaurantRecord, language: str) -> str | None:
    entries = place.opening_hours
    if not entries:
        return None
    if len(entries) == 7 and len({e.hours for e in entries}) == 1:
        rows = [(text("every_day", language), entries[0].hours)]
    else:
        rows = [(day_name(e.day, language), e.hours) for e in entries]
    return "".join(
        f'<span class="rv-hours"><span>{_safe(day)}</span><bdi dir="ltr">{_safe(h)}</bdi></span>'
        for day, h in rows
    )


# Reviews -------------------------------------------------------------------------


def review_quote(review: ReviewRecord, language: str, *, labelled: bool = True) -> str:
    """The customer's words, their own stars and the model's label, kept apart.

    ``labelled=False`` hides the model's label where evidence is too limited.
    """
    notes = []
    if review.original_rating is not None:
        notes.append(f"<span>{text('stars', language, n=review.original_rating)}</span>")
    prediction = review.predicted_sentiment
    tone = "plain"
    if labelled and prediction is not None:
        tone = prediction.label.value if is_trusted(prediction) else "excluded"
        notes.append(f'<span class="rv-tone">{text(f"tone_{tone}", language)}</span>')
    if review.published_at:
        notes.append(f'<bdi dir="ltr">{_safe(review.published_at[:10])}</bdi>')
    return _line(
        f"""<div class="rv-review rv-is-{tone}">
        <blockquote dir="auto">{_safe(review_text(review))}</blockquote>
        <p class="rv-notes">{"".join(notes)}</p></div>"""
    )
