"""Interface wording in English and Arabic."""

from __future__ import annotations

_STRINGS: dict[str, tuple[str, str]] = {
    # key: (English, Arabic)
    "eyebrow": ("YOUR FOOD INTELLIGENCE", "ذكاء أكلك"),
    "hero_1": ("GOOD FOOD.", "أكل حلو."),
    "hero_2": ("NO GUESSWORK.", "من غير تخمين."),
    "tagline": (
        "Real reviews. Smarter choices. Better bites.",
        "ريفيوهات حقيقية. اختيارات أذكى. لقمة أحلى.",
    ),
    "ai": ("AI POWERED", "بالذكاء الاصطناعي"),
    "craving": ("What are you craving today?", "نفسك في إيه النهارده؟"),
    "reply": ("Ask about food, an area or a restaurant", "اسأل عن أكل أو منطقة أو مطعم"),
    "home": ("Home", "الرئيسية"),
    "new_chat": ("New conversation", "محادثة جديدة"),
    "continue": ("Back to conversation", "ارجع للمحادثة"),
    "language": ("العربية", "English"),  # names the language the button switches to
    "thinking": ("Reading the reviews…", "بقرا الريفيوهات…"),
    "mock_banner": (
        "DEMO DATA. These restaurants and ratings are not real.",
        "بيانات تجريبية. المطاعم والتقييمات دي مش حقيقية.",
    ),
    "data_title": ("Restaurant data is unavailable", "بيانات المطاعم مش متاحة"),
    "data_body": (
        "Put revifood.db in Milestone3/recommendation/data/ (or set REVIFOOD_DB to its "
        "path), then try again.",
        "حط ملف revifood.db في Milestone3/recommendation/data/ (أو حدد مكانه في "
        "REVIFOOD_DB)، وبعدين جرّب تاني.",
    ),
    "try_again": ("Try again", "جرّب تاني"),
    "google_ratings": ("{n} Google ratings", "{n} تقييم على جوجل"),
    "no_rating": ("No Google rating", "مفيش تقييم جوجل"),
    "trusted": ("TRUSTED SENTIMENT", "المشاعر الموثوقة"),
    "positive_n": ("{n} positive", "{n} إيجابي"),
    "negative_n": ("{n} negative", "{n} سلبي"),
    "excluded_n": ("{n} excluded", "{n} مستبعد"),
    "percent": ("{p}% positive of {n} trusted reviews", "{p}% إيجابي من {n} ريفيو موثوق"),
    "excluded_help": (
        "Excluded from reliable sentiment analysis",
        "مستبعد من تحليل المشاعر الموثوق",
    ),
    "limited": ("Limited reliable sentiment", "مشاعر موثوقة محدودة"),
    "limited_n": (
        "{n} trusted reviews, too few for percentages",
        "{n} ريفيو موثوق، أقل من إننا نحسب نسب",
    ),
    "in_data": ("{n} reviews in our data", "{n} ريفيو في الداتا عندنا"),
    "no_reviews": ("No reviews in our data", "مفيش ريفيوهات في الداتا عندنا"),
    "why": ("WHY THIS PICK?", "ليه المكان ده؟"),
    "read": ("READ THE REAL REVIEWS", "اقرا الريفيوهات الحقيقية"),
    "more_reviews": ("All reviews", "كل الريفيوهات"),
    "details": ("Details", "التفاصيل"),
    "compare": ("Compare", "قارن"),
    "explain": ("Explain this pick", "اشرح الاختيار"),
    "choose": ("This one", "ده"),
    "show_rest": ("{n} more reviews", "{n} ريفيوهات كمان"),
    "said_reviews": ("Reviews of {name}", "ريفيوهات {name}"),
    "said_details": ("Tell me about {name}", "احكيلي عن {name}"),
    "said_compare": ("Compare {name}", "قارن {name}"),
    "said_explain": ("Why {name}?", "ليه {name}؟"),
    "another": ("Another recommendation", "رشحلي حاجة تانية"),
    "compare_two": ("Compare the first two", "قارن بين أول اتنين"),
    "any_cuisine": ("Any cuisine", "أي نوع أكل"),
    "other_areas": ("Change area", "غير المنطقة"),
    "complaints": ("Any complaints?", "فيه شكاوي؟"),
    "find": ("Find my next bite", "لاقيلي أكلة"),
    "find_says": ("Recommend a restaurant", "رشحلي مطعم"),
    "find_note": ("Food, then area, then picks", "نوع الأكل، المنطقة، وبعدين الترشيح"),
    "real": ("What's the real review?", "إيه الريفيو الحقيقي؟"),
    "real_says": ("Show me restaurant reviews", "وريني الريفيوهات"),
    "real_note": ("Name a place, read its customers", "قول اسم مكان واقرا كلام زباينه"),
    "versus": ("Compare restaurants", "قارن بين مطعمين"),
    "versus_says": ("Compare restaurants", "قارنلي بين مطعمين"),
    "versus_note": ("Ratings and reviews, side by side", "التقييم والريفيوهات جنب بعض"),
    "stars": ("{n} of 5 stars from this customer", "العميل ادّى {n} من 5 نجوم"),
    "tone_positive": ("Model: positive", "الموديل: إيجابي"),
    "tone_negative": ("Model: negative", "الموديل: سلبي"),
    "tone_excluded": (
        "Excluded from reliable sentiment analysis",
        "مستبعد من تحليل المشاعر الموثوق",
    ),
    "missing": ("Not available in our data", "غير متاح في الداتا عندنا"),
    "address": ("Address", "العنوان"),
    "phone": ("Phone", "التليفون"),
    "hours": ("Hours", "المواعيد"),
    "price": ("Price", "السعر"),
    "website": ("Website", "الموقع"),
    "menu": ("Menu", "المنيو"),
    "map": ("Map", "الخريطة"),
    "open_map": ("Open in Google Maps", "افتح على خرايط جوجل"),
    "open_website": ("Open website", "افتح الموقع"),
    "open_menu": ("Open menu", "افتح المنيو"),
    "every_day": ("Every day", "كل يوم"),
    "area_unknown": ("Area not confirmed", "المنطقة غير مؤكدة"),
    "closed": ("Permanently closed", "مقفول نهائياً"),
    "closed_now": ("Temporarily closed", "مقفول مؤقتاً"),
    "illustration": ("Food illustration, not a photo", "رسمة للأكل، مش صورة المكان"),
    "under_hood": ("Models and routing", "الموديلات والتوجيه"),
    "last_route": ("Last message", "آخر رسالة"),
}

# Cuisine chips on the home page; only those the data offers are shown.
HOME_CUISINES = (
    ("burgers", "Burgers", "برجر"),
    ("grills", "Grills", "مشويات"),
    ("pizza", "Pizza", "بيتزا"),
    ("asian", "Asian", "آسيوي"),
    ("chicken", "Fried chicken", "فراخ"),
    ("seafood", "Seafood", "سمك"),
    ("egyptian", "Egyptian food", "أكل مصري"),
)


def text(key: str, language: str, **values: object) -> str:
    template = _STRINGS[key][1 if language == "ar" else 0]
    return template.format(**values) if values else template
