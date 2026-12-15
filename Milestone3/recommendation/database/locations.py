"""Location resolution: give each restaurant a normalized ``location_id``.

The source data has two search labels: "Fifth Settlement" and the combined
"Rehab/First Settlement". The combined label does not say where a restaurant
is, so each restaurant is placed from its own evidence, and left unresolved
(``location_id = NULL``) when the evidence is missing or contradictory.

Evidence, strongest first
-------------------------
1. ``text``: the restaurant's own name, address, mall, street or neighborhood
   names exactly one area (for example "الرحاب", "1st Settlement",
   "التجمع الخامس", "90th Street"). A text label is accepted only if it does
   not contradict the text labels of the restaurants around it.
2. ``search_area``: the place came from the Fifth Settlement search and has no
   text that says otherwise. That search covered one compact area.
3. ``nearby_restaurants``: no text evidence, but at least ``MIN_NEIGHBOURS``
   restaurants placed by their own text lie within ``RADIUS_KM``, and at least
   ``MIN_AGREEMENT`` of them name the same area.

Unresolved reasons: ``text_names_two_areas``, ``text_contradicts_neighbours``,
``nearby_restaurants_disagree``, ``too_few_nearby_restaurants``.

The city field from Google is not used: it is often wrong (for example
"Nasr City" for places inside Fifth Settlement). ``city_clean`` is not used
either, because for most corrected rows it repeats the search label.

Reference point for checking the result (not used by the rule): Al Rehab city
centre 30.066271 N, 31.485601 E (Wikipedia, "Al Rehab").
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from typing import Optional

LOCATIONS = ("fifth_settlement", "first_settlement", "al_rehab")
FIFTH_SETTLEMENT_SEARCH = "Fifth Settlement"

RADIUS_KM = 1.0
MIN_NEIGHBOURS = 3
MIN_AGREEMENT = 0.8
# A point shared by this many places is Google's fallback position, not a real location.
FALLBACK_POINT_MIN_PLACES = 5

# Phrases that mention an area without placing the restaurant inside it.
NOT_INSIDE = (r"rehab bridge", r"كوبري الرحاب", r"after rehab", r"before rehab")

AREA_PATTERNS = {
    "al_rehab": r"\brehab\b|elrehab|الرحاب|رحاب|السوق الشرقي|eastern market|east market|east court",
    "first_settlement": r"first settlement|1st settlement|التجمع الأول|التجمع الاول|البنفسج|banafsaj|banafseg",
    "fifth_settlement": (r"fifth settlement|5th settlement|5th-settlement|التجمع الخامس|tagmoaa 5|"
                         r"tagamoa 5|الحي الخامس|\b90th\b|teseen|التسعين|شارع ال?90|ش 90"),
}
_NOT_INSIDE_RE = [re.compile(p) for p in NOT_INSIDE]
_AREA_RE = {area: re.compile(p) for area, p in AREA_PATTERNS.items()}


@dataclass
class Place:
    place_id: str
    source_area: str
    lat: Optional[float]
    lng: Optional[float]
    text_areas: tuple[str, ...] = ()
    coords_reliable: bool = True
    location_id: Optional[str] = None
    evidence: Optional[str] = None


def text_areas(*fields: Optional[str]) -> tuple[str, ...]:
    """Areas named in the given text fields, in LOCATIONS order."""
    text = " | ".join(f for f in fields if f).lower()
    for pattern in _NOT_INSIDE_RE:
        text = pattern.sub(" ", text)
    return tuple(area for area in LOCATIONS if _AREA_RE[area].search(text))


def distance_km(a: Place, b: Place) -> float:
    """Short-distance approximation, accurate to well under 1% across New Cairo."""
    mean_lat = math.radians((a.lat + b.lat) / 2)
    dy = (a.lat - b.lat) * 110.57
    dx = (a.lng - b.lng) * 111.32 * math.cos(mean_lat)
    return math.hypot(dx, dy)


def _neighbours(place: Place, others: list[Place]) -> list[Place]:
    return [o for o in others
            if o.place_id != place.place_id and distance_km(place, o) <= RADIUS_KM]


def resolve(places: list[Place]) -> list[Place]:
    """Fill location_id and evidence for every place (in place); returns the list."""
    points = Counter((p.lat, p.lng) for p in places if p.lat is not None)
    for p in places:
        p.coords_reliable = p.lat is not None and points[(p.lat, p.lng)] < FALLBACK_POINT_MIN_PLACES

    # 1. Own text, checked against the text of nearby restaurants.
    single = [p for p in places if len(p.text_areas) == 1]
    checkable = [p for p in single if p.coords_reliable]
    for p in places:
        if len(p.text_areas) > 1:
            p.evidence = "text_names_two_areas"
    for p in single:
        if p.coords_reliable:
            nearby = _neighbours(p, checkable)
            agreeing = sum(o.text_areas[0] == p.text_areas[0] for o in nearby)
            if len(nearby) >= MIN_NEIGHBOURS and agreeing / len(nearby) < 0.5:
                p.evidence = "text_contradicts_neighbours"
                continue
        p.location_id, p.evidence = p.text_areas[0], "text"

    # 2. Fifth Settlement search, nothing in the text.
    for p in places:
        if p.evidence is None and p.source_area == FIFTH_SETTLEMENT_SEARCH:
            p.location_id, p.evidence = "fifth_settlement", "search_area"

    # 3. Nearby restaurants placed by their own text.
    anchors = [p for p in places if p.evidence == "text" and p.coords_reliable]
    for p in places:
        if p.evidence is not None:
            continue
        if not p.coords_reliable:
            p.evidence = "too_few_nearby_restaurants"
            continue
        nearby = _neighbours(p, anchors)
        if len(nearby) < MIN_NEIGHBOURS:
            p.evidence = "too_few_nearby_restaurants"
            continue
        area, count = Counter(o.location_id for o in nearby).most_common(1)[0]
        if count / len(nearby) >= MIN_AGREEMENT:
            p.location_id, p.evidence = area, "nearby_restaurants"
        else:
            p.evidence = "nearby_restaurants_disagree"
    return places


def resolve_database(db: sqlite3.Connection) -> dict[str, int]:
    """Read restaurants, resolve their locations and write location_id / location_evidence."""
    rows = db.execute(
        "SELECT place_id, title, address, located_in, neighborhood, street, source_area,"
        " latitude, longitude FROM restaurants ORDER BY place_id").fetchall()
    places = []
    for place_id, title, address, located_in, neighborhood, street, area, lat, lng in rows:
        places.append(Place(place_id=place_id, source_area=area, lat=lat, lng=lng,
                            text_areas=text_areas(title, address, located_in, neighborhood, street)))
    resolve(places)
    db.executemany("UPDATE restaurants SET location_id = ?, location_evidence = ? WHERE place_id = ?",
                   [(p.location_id, p.evidence, p.place_id) for p in places])
    return dict(Counter(p.location_id or "unresolved" for p in places))
