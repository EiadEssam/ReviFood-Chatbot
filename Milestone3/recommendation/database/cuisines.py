"""Cuisine taxonomy: map raw Google categories to one normalized ``cuisine_id``.

The raw ``category_name`` is kept unchanged; ``cuisine_id`` is added next to
it and ``cuisine_evidence`` records how it was decided. Ali's chatbot reads
the supported cuisines from the ``cuisines`` table (through
``get_supported_cuisines``) instead of keeping its own list.

Decision order, first match wins
--------------------------------
1. ``category``: the primary Google category maps to a cuisine.
2. ``name``: the primary category is generic (for example "Restaurant",
   "Fast food restaurant") or missing, and the restaurant's name names one cuisine (for
   example "بيتزا", "Burger", "شاورما", "اسماك"), or the name is a well-known
   chain listed in ``CHAIN_NAMES``. When the name holds a dish and also a
   region or a kind of place ("Syrian shawarma", "Burger Cafe"), the dish
   wins. "Cafe" in a name counts only if the name does not also say
   "restaurant" / "مطعم" ("Sovrano Restaurant & Cafe" is not a café).
3. ``secondary_category``: the primary category is generic and one of the
   other Google categories maps to a cuisine; the first one in Google's
   order is used.
4. ``fast_food``: the primary category is "Fast food restaurant" and nothing
   more specific was found.

5. ``manual``: a team decision in ``data/cuisine_manual.csv`` (applied by
   the build after the rules above; it wins over them).

Fast food is a style, not only a cuisine
----------------------------------------
``is_fast_food`` is set separately from ``cuisine_id``: 1 when Google lists
"Fast food restaurant" among the place's categories, or its name is a
fast-food chain in ``FAST_FOOD_CHAINS``. So McDonald's has cuisine
``burgers`` and ``is_fast_food = 1``; a request for the cuisine
``fast_food`` returns every fast-food place, whatever it serves, and a
request for ``burgers`` includes McDonald's. The shared contract has one
``cuisine_id`` per restaurant, so this needs no contract change.

Otherwise ``cuisine_id`` stays NULL with the reason: ``generic_category``
(a generic category such as "Restaurant" and nothing more specific),
``name_names_two_cuisines`` or ``no_category``. A restaurant is never given a
cuisine only because of the kind of place it is ("Family restaurant").
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from typing import Optional

# (cuisine_id, display name, raw Google categories that map to it), in display order.
TAXONOMY: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("egyptian", "Egyptian", (
        "Egyptian restaurant", "Koshari restaurant", "Falafel restaurant", "Country food restaurant")),
    ("grills", "Grills & BBQ", (
        "Barbecue restaurant", "Grill", "Kebab shop", "Kofta restaurant", "Offal barbecue restaurant",
        "Steak house")),
    ("seafood", "Seafood", (
        "Seafood restaurant", "Fish & chips restaurant", "Angler fish restaurant", "Seafood market")),
    ("levantine", "Syrian & Lebanese", (
        "Syrian restaurant", "Lebanese restaurant", "Palestinian restaurant")),
    ("middle_eastern", "Middle Eastern", (
        "Middle Eastern restaurant", "Arab restaurant", "Turkish restaurant", "Yemeni restaurant",
        "Mediterranean restaurant")),
    ("shawarma", "Shawarma", ("Shawarma restaurant",)),
    ("pizza", "Pizza", ("Pizza restaurant", "Pizza Takeout")),
    ("burgers", "Burgers", ("Hamburger restaurant",)),
    ("chicken", "Chicken", ("Chicken restaurant", "Chicken shop")),
    ("sandwiches", "Sandwiches", ("Sandwich shop",)),
    ("italian", "Italian", ("Italian restaurant", "Pasta shop")),
    ("sushi_japanese", "Sushi & Japanese", (
        "Sushi restaurant", "Sushi takeaway", "Japanese restaurant", "Authentic Japanese restaurant",
        "Izakaya restaurant", "Ramen restaurant", "Seafood donburi restaurant")),
    ("asian", "Asian", (
        "Asian restaurant", "Asian fusion restaurant", "Chinese restaurant", "Wok restaurant",
        "Indian restaurant")),
    ("international", "International", (
        "American restaurant", "Western restaurant", "French restaurant", "Argentinian restaurant",
        "Mexican restaurant", "East African restaurant", "Fusion restaurant", "Eclectic restaurant",
        "Brasserie", "Bistro", "Fine dining restaurant")),
    ("healthy", "Healthy", ("Health food restaurant",)),
    ("breakfast", "Breakfast & Brunch", (
        "Breakfast restaurant", "Brunch restaurant", "Pancake restaurant", "Toast restaurant")),
    ("desserts", "Desserts & Bakery", (
        "Bakery", "Patisserie", "Dessert shop", "Dessert restaurant", "Donut shop", "Ice cream shop",
        "Japanese confectionery shop", "Creperie", "Pastry shop", "Chocolate shop")),
    ("cafe", "Cafés", (
        "Cafe", "Coffee shop", "Coffee stand", "Cafeteria", "Lounge bar", "Bar", "Juice shop")),
    ("fast_food", "Fast food", ()),   # only through rule 4, never directly from a category
)

# Arabic display names, stored in cuisines.display_name_ar for the chatbot.
# (The shared CuisineOption contract has one display_name; it uses the English one.)
ARABIC_NAMES: dict[str, str] = {
    "egyptian": "مصري", "grills": "مشويات", "seafood": "مأكولات بحرية", "levantine": "سوري ولبناني",
    "middle_eastern": "شرقي", "shawarma": "شاورما", "pizza": "بيتزا", "burgers": "برجر",
    "chicken": "فراخ", "sandwiches": "سندوتشات", "italian": "إيطالي", "sushi_japanese": "سوشي وياباني",
    "asian": "آسيوي", "international": "عالمي", "healthy": "أكل صحي", "breakfast": "فطار وبرانش",
    "desserts": "حلويات ومخبوزات", "cafe": "كافيهات", "fast_food": "وجبات سريعة",
}

# Categories that describe the kind of place, not the food. They never set a cuisine
# by themselves; rules 2 and 3 are tried instead.
GENERIC_CATEGORIES = frozenset({
    "Restaurant", "Fast food restaurant", "Family restaurant", "Delivery Restaurant",
    "Takeout Restaurant", "Buffet restaurant", "Soup kitchen", "Food court", "Lunch restaurant",
})
FAST_FOOD_CATEGORY = "Fast food restaurant"

# Words in a restaurant's name, used only when its category is generic.
NAME_PATTERNS: dict[str, str] = {
    "pizza": r"pizza|بيتزا",
    "burgers": r"burger|برجر|برغر",
    "chicken": r"chicken|chickin|فراخ|دجاج|تشيكن|بروست|broast|wings|فروج",
    "shawarma": r"shawarma|shawerma|شاورما|شاورمة|شاورمجي",
    "sushi_japanese": r"sushi|سوشي",
    "seafood": r"\bfish|seafood|سمك|اسماك|أسماك|جمبري|shrimp|crab",
    "grills": r"\bgrill|مشويات|mashwiyat|mashawy|mashwy|كباب|كبابجي|\bbbq\b|حاتي|الحاتى|كفتة|kofta|koftt|شواية",
    "egyptian": r"كشري|koshar|فول|فلافل|طعمية|فطير|feteer|كبده|كبدة|سجق|حواوشي|hawawshi|طواجن|\bhamam\b|حمام",
    "levantine": r"شامي|الشامية|سوري|beirut|بيروت|lebanese",
    "desserts": r"patisserie|حلويات|crepe|كريب|bakery|مخبز",
    "cafe": r"\bcafe\b|café|coffee|قهوة|كافيه",
}
# Name matches that describe a region or a kind of place rather than a dish.
# They decide only when no dish is named.
SECONDARY_NAME_CUISINES = frozenset({"levantine", "cafe", "desserts"})
_RESTAURANT_WORD = re.compile(r"restaurant|مطعم")

# Well-known chains whose names carry no food word.
CHAIN_NAMES: dict[str, str] = {
    r"mcdonald|ماكدونالدز": "burgers",
    r"hardee": "burgers",
    r"\bkfc\b|كنتاكي": "chicken",
}

# Fast-food chains, for branches that Google does not mark "Fast food restaurant".
FAST_FOOD_CHAINS = (r"mcdonald|ماكدونالدز|hardee|\bkfc\b|كنتاكي|burger king|pizza hut|papa john|"
                    r"domino|buffalo burger|bazooka|cook door|كوك دور|wimpy|subway")
_FAST_FOOD_CHAIN_RE = re.compile(FAST_FOOD_CHAINS)

_CATEGORY_TO_CUISINE = {cat: cid for cid, _, cats in TAXONOMY for cat in cats}
_NAME_RE = {cid: re.compile(p) for cid, p in NAME_PATTERNS.items()}
_CHAIN_RE = [(re.compile(p), cid) for p, cid in CHAIN_NAMES.items()]
CUISINE_IDS = tuple(cid for cid, _, _ in TAXONOMY)


def cuisines_in_name(title: Optional[str]) -> tuple[str, ...]:
    """Cuisines named in a restaurant name, after the dish-over-region rule."""
    text = (title or "").lower()
    found = [cid for cid, pattern in _NAME_RE.items() if pattern.search(text)]
    found += [cid for pattern, cid in _CHAIN_RE if pattern.search(text) and cid not in found]
    if "cafe" in found and _RESTAURANT_WORD.search(text):
        found.remove("cafe")
    dishes = [cid for cid in found if cid not in SECONDARY_NAME_CUISINES]
    return tuple(dishes if dishes else found)


def classify(category: Optional[str], categories: list[str], title: Optional[str]
             ) -> tuple[Optional[str], str]:
    """Return (cuisine_id or None, evidence) for one restaurant."""
    if category in _CATEGORY_TO_CUISINE:
        return _CATEGORY_TO_CUISINE[category], "category"
    named = cuisines_in_name(title)
    if len(named) == 1:
        return named[0], "name"
    if len(named) > 1:
        return None, "name_names_two_cuisines"
    for other in categories:
        if other != category and other in _CATEGORY_TO_CUISINE:
            return _CATEGORY_TO_CUISINE[other], "secondary_category"
    if not category:
        return None, "no_category"
    if category == FAST_FOOD_CATEGORY:
        return "fast_food", "fast_food"
    return None, "generic_category" if category in GENERIC_CATEGORIES else "unmapped_category"


def is_fast_food(categories: list[str], title: Optional[str]) -> bool:
    return FAST_FOOD_CATEGORY in categories or bool(_FAST_FOOD_CHAIN_RE.search((title or "").lower()))


def apply_taxonomy(db: sqlite3.Connection) -> dict[str, int]:
    """Fill the cuisines table and restaurants.cuisine_id / cuisine_evidence."""
    db.executemany(
        "INSERT INTO cuisines (cuisine_id, display_name, display_name_ar, source_category_names,"
        " sort_order) VALUES (?, ?, ?, ?, ?)",
        [(cid, name, ARABIC_NAMES[cid], json.dumps(list(cats), ensure_ascii=False), i)
         for i, (cid, name, cats) in enumerate(TAXONOMY, start=1)])
    rows = db.execute(
        "SELECT place_id, category_name, categories_json, title FROM restaurants").fetchall()
    updates = []
    for place_id, category, categories_json, title in rows:
        categories = json.loads(categories_json) if categories_json else []
        if category and category not in categories:
            categories = [category, *categories]
        cuisine, evidence = classify(category, categories, title)
        updates.append((cuisine, evidence, int(is_fast_food(categories, title)), place_id))
    db.executemany("UPDATE restaurants SET cuisine_id = ?, cuisine_evidence = ?, is_fast_food = ?"
                   " WHERE place_id = ?", updates)
    return dict(Counter(u[0] or "none" for u in updates))
