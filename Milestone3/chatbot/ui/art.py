"""Local food illustrations, used while the data has no restaurant photos.

They are drawn for this project, show a kind of food and never claim to be a
photo of a place. They reach the page as CSS backgrounds, so a photo that fails
to load simply reveals the illustration underneath.
"""

from __future__ import annotations

from urllib.parse import quote
import re

LIME, ORANGE, CREAM, DARK = "#D7FA52", "#FF774C", "#F7F6EE", "#111210"


def _stroke(path: str, color: str, width: int = 7) -> str:
    return (
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
    )


def _shape(path: str, color: str) -> str:
    return f'<path d="{path}" fill="{color}"/>'


def _dot(x: int, y: int, r: int, color: str) -> str:
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>'


_BOWL = _shape("M18 62h84c0 26-18 42-42 42S18 88 18 62z", CREAM)

_DRAWINGS: dict[str, str] = {
    "burger": _shape("M20 52c0-20 18-32 40-32s40 12 40 32z", ORANGE)
    + _shape("M16 58h88v9c-8 8-14 0-22 0s-12 8-22 0-14 0-22 0-14 8-22 0z", LIME)
    + _shape("M20 74h80v8H20z", CREAM)
    + _shape("M20 88h80v4c0 7-5 12-12 12H32c-7 0-12-5-12-12z", ORANGE)
    + _dot(48, 36, 3, CREAM) + _dot(64, 31, 3, CREAM) + _dot(78, 40, 3, CREAM),
    "pizza": _shape("M60 108 18 34c26-16 58-16 84 0z", CREAM)
    + _shape("M18 34c26-16 58-16 84 0l-6 10c-22-13-50-13-72 0z", ORANGE)
    + _dot(50, 56, 8, ORANGE) + _dot(72, 60, 8, ORANGE) + _dot(60, 82, 6, LIME),
    "grills": _stroke("M10 92 92 10", CREAM, 4) + _stroke("M28 110 110 28", CREAM, 4)
    + _shape("M18 70 32 84 46 70 32 56z", ORANGE) + _shape("M37 51 51 65 65 51 51 37z", LIME)
    + _shape("M56 32 70 46 84 32 70 18z", ORANGE) + _shape("M36 88 50 102 64 88 50 74z", LIME)
    + _shape("M55 69 69 83 83 69 69 55z", ORANGE) + _shape("M74 50 88 64 102 50 88 36z", LIME),
    "fish": _shape("M14 60c16-28 50-34 74-8l18-16v48L88 68c-24 26-58 20-74-8z", ORANGE)
    + _dot(36, 54, 5, DARK) + _stroke("M54 44c8 10 8 22 0 32M68 48c6 8 6 16 0 24", CREAM, 5),
    "chicken": _shape("M66 18c24 0 38 20 32 42-5 18-22 26-40 24L44 98 32 86l14-14c-6-26 2-54 20-54z", ORANGE)
    + _dot(32, 100, 9, CREAM) + _dot(22, 90, 9, CREAM) + _stroke("M70 34c10 2 14 10 13 18", CREAM, 5),
    "wrap": _shape("M36 108 24 40c0-14 72-14 72 0l-12 68z", CREAM)
    + _shape("M24 40c0-14 72-14 72 0-4 12-68 12-72 0z", ORANGE)
    + _stroke("M38 38c4-10 10 6 16-3s10 8 16 0 8 6 12 1", LIME, 6) + _stroke("M34 72l50 10", ORANGE, 5),
    "sushi": _shape("M18 66h84v20c0 8-5 12-12 12H30c-7 0-12-4-12-12z", CREAM)
    + _shape("M12 62c2-24 24-34 48-34s46 10 48 34c-10 8-86 8-96 0z", ORANGE)
    + _stroke("M38 36 30 58M62 32l-6 28M86 38l-6 22", CREAM, 5) + _shape("M52 62h16v38H52z", DARK),
    "noodles": _stroke("M74 60 104 14M62 60 90 10", LIME, 5) + _BOWL
    + _stroke("M28 60c0-14 12-14 12 0M44 60c0-18 14-18 14 0M62 60c0-14 12-14 12 0", ORANGE, 6),
    "pasta": _BOWL + _stroke("M30 60c-2-24 60-28 58-2M40 60c0-16 38-18 38 0M52 60c0-8 14-8 14 0", ORANGE, 6)
    + _dot(60, 34, 6, LIME),
    "bowl": _BOWL + _shape("M26 62c2-22 66-22 68 0z", ORANGE) + _dot(46, 54, 4, LIME)
    + _dot(62, 50, 4, CREAM) + _dot(76, 56, 4, LIME) + _stroke("M44 34c-6-8 6-10 0-18M64 32c-6-8 6-10 0-18", CREAM, 4),
    "plate": _dot(60, 60, 44, CREAM) + _dot(60, 60, 30, ORANGE) + _dot(52, 54, 9, LIME)
    + _dot(70, 62, 11, CREAM) + _dot(56, 72, 6, LIME),
    "leaf": _shape("M20 100C10 50 44 16 102 18c4 56-28 92-70 80z", LIME)
    + _stroke("M22 102C40 72 60 52 84 36M48 72V50M62 58h22", DARK, 5),
    "egg": _shape("M30 40c12-22 34-14 44-10s34 10 28 36-24 18-34 30-38 10-44-10-6-24 6-46z", CREAM)
    + _dot(62, 60, 17, ORANGE) + _stroke("M54 54c2-4 6-6 10-5", CREAM, 4),
    "cone": _shape("M36 58h48L60 112z", ORANGE) + _dot(60, 38, 25, CREAM)
    + _stroke("M46 70 68 92M74 70 54 90", DARK, 3) + _dot(60, 14, 6, LIME),
    "cup": _shape("M22 46h62v30c0 16-12 26-31 26S22 92 22 76z", CREAM)
    + _stroke("M86 54c20-4 20 26-2 24", CREAM, 7) + _shape("M30 54h46v8H30z", ORANGE)
    + _stroke("M42 34c-6-8 6-10 0-18M62 34c-6-8 6-10 0-18", LIME, 5),
    "sandwich": _shape("M14 84 60 24l46 60z", CREAM) + _shape("M14 88h92v8H14z", LIME)
    + _shape("M14 98h92v10H14z", ORANGE) + _dot(54, 62, 4, ORANGE) + _dot(68, 72, 4, ORANGE),
    "fries": _stroke("M38 50V18M50 48V12M62 48V20M74 48V12M84 50V22", LIME, 8)
    + _shape("M26 48c10 10 58 10 68 0l-8 60H34z", ORANGE) + _dot(60, 80, 9, CREAM),
}  # fmt: skip

# Koshary is a visual category only, not a new database cuisine.
_DRAWINGS["koshary"] = (
    _shape("M16 57h88c-3 29-18 46-44 46S19 86 16 57z", CREAM)
    + _shape("M18 57c2-27 82-27 84 0z", "#bd8451")
    + _stroke("M29 53q8-13 18 0t18 0t18 0", "#f5d7a0", 5)
    + _stroke("M35 42q9-8 18 0t18 0t16 0", "#a44831", 5)
    + "".join(_dot(x,y,3,c) for x,y,c in [(28,49,"#6d402a"),(40,56,"#6d402a"),(54,48,"#ead8a5"),(65,56,"#6d402a"),(78,48,"#ead8a5"),(91,54,"#6d402a")])
    + _stroke("M46 32q7-13 14 0m5-4q7-13 14 0", "#e8b35d", 4)
)

_BY_CUISINE = {
    "egyptian": "bowl", "grills": "grills", "seafood": "fish", "levantine": "plate",
    "middle_eastern": "plate", "shawarma": "wrap", "pizza": "pizza", "burgers": "burger",
    "chicken": "chicken", "sandwiches": "sandwich", "italian": "pasta",
    "sushi_japanese": "sushi", "asian": "noodles", "international": "plate",
    "healthy": "leaf", "breakfast": "egg", "desserts": "cone", "cafe": "cup",
    "fast_food": "fries",
}  # fmt: skip


def art_class(cuisine_id: str | None, title: str = "") -> str:
    if re.search(r"كشر[يى]|\b(?:koshary|koshari|koshery|kushari)\b", title.casefold()):
        return "rv-art-koshary"
    return f"rv-art-{_BY_CUISINE.get(cuisine_id or '', 'plate')}"


def art_css() -> str:
    rules = []
    for name, body in _DRAWINGS.items():
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">'
            '<defs><radialGradient id="bg"><stop stop-color="#454b32"/>'
            '<stop offset="1" stop-color="#20231b"/></radialGradient></defs>'
            '<rect width="200" height="200" rx="18" fill="url(#bg)"/>'
            '<circle cx="100" cy="100" r="80" fill="none" stroke="#d7fa52" stroke-opacity=".14"/>'
            '<circle cx="100" cy="100" r="70" fill="#141710" fill-opacity=".35"/>'
            '<path d="M16 24h18M25 15v18M166 168h18M175 159v18" stroke="#d7fa52" stroke-opacity=".5" stroke-width="2"/>'
            f'<g transform="translate(27 27) scale(1.22)">{body}</g></svg>'
        )
        rules.append(
            f'.stApp .rv-art-{name}{{background-image:url("data:image/svg+xml,{quote(svg)}")}}'
        )
    return "\n".join(rules)
