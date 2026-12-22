"""Query vocabulary: how people *say* things in Arabic, English and Arabizi.

This file is not a taxonomy. Cuisine concepts below are only query aliases;
``Catalog`` binds each one to an identifier published by Eyad's recommendation
module, and a concept that binds to nothing is reported as unsupported.
"""

from __future__ import annotations

from dataclasses import dataclass

from .text import tokenize


def _split(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split("|") if part.strip())


# --- Locations -------------------------------------------------------------

LOCATION_ALIASES: dict[str, tuple[str, ...]] = {
    "fifth_settlement": _split(
        "التجمع الخامس|تجمع خامس|التجمع 5|تجمع5|fifth settlement|5th settlement"
        "|settlement 5|settlement five|tagamo3 5ames|tagamo3 khames|tagamoa khames"
        "|tagamo3 5|tagamoa 5|tagamoa fifth|fifth tagamoa|5th tagamoa"
        "|التسعين|شارع التسعين|التسعين الشمالي|التسعين الجنوبي|90th street|90 street"
        "|north 90|south 90|في الخامس|fel 5ames|fel khames|in fifth|in 5th"
    ),
    "first_settlement": _split(
        "التجمع الاول|تجمع اول|التجمع 1|تجمع1|first settlement|1st settlement"
        "|settlement 1|settlement one|tagamo3 awel|tagamo3 awal|tagamoa awel"
        "|البنفسج|el banafseg|tagamoa awal|tagamo3 1|tagamoa 1|first tagamoa|1st tagamoa"
    ),
    "al_rehab": _split("الرحاب|مدينة الرحاب|rehab|rehab city|re7ab|rihab"),
}

LOCATION_LABELS_AR = {
    "fifth_settlement": "التجمع الخامس",
    "first_settlement": "التجمع الأول",
    "al_rehab": "الرحاب",
}

# Short answers that mean a location only when the bot has just asked for one.
LOCATION_SHORT_ANSWERS: dict[str, tuple[str, ...]] = {
    "fifth_settlement": _split("الخامس|fifth|5th|5ames|khames|5"),
    "first_settlement": _split("الاول|first|1st|awel|awal|1"),
}

# Mentions that could be several supported areas.
VAGUE_LOCATIONS: dict[str, tuple[str, ...]] = {
    "التجمع": ("fifth_settlement", "first_settlement"),
    "tagamo3": ("fifth_settlement", "first_settlement"),
    "settlement": ("fifth_settlement", "first_settlement"),
    "القاهرة الجديدة": ("fifth_settlement", "first_settlement", "al_rehab"),
    "new cairo": ("fifth_settlement", "first_settlement", "al_rehab"),
}

# Real places outside the project's scope, so we can say so plainly.
OUT_OF_SCOPE_LOCATIONS = _split(
    "المعادي|maadi|ma3adi|el maadi|مدينة نصر|nasr city|الزمالك|zamalek|مصر الجديدة|heliopolis"
    "|الشيخ زايد|زايد|sheikh zayed|zayed|اكتوبر|october|المهندسين|mohandessin"
    "|الدقي|dokki|وسط البلد|downtown|مدينتي|madinaty|الشروق|shorouk"
    "|التجمع الثالث|التجمع التالت|third settlement|التجمع الرابع"
    "|fourth settlement|اسكندرية|alexandria|الجيزة|giza|شبرا|shubra"
    "|العاصمة الادارية|new capital|المقطم|mokattam|حلوان|helwan"
)

# --- Cuisines --------------------------------------------------------------
# Keyed by Eyad's published identifiers (recommendation/docs/CUISINE_TAXONOMY.md).
# An entry is used only while ``get_supported_cuisines()`` lists its identifier.


@dataclass(frozen=True)
class CuisineWords:
    label_ar: str
    aliases: tuple[str, ...]


def _words_for(label: str, aliases: str) -> CuisineWords:
    return CuisineWords(label, _split(aliases))


CUISINE_WORDS: dict[str, CuisineWords] = {
    "egyptian": _words_for("مصري", "مصري|مصرية|اكل بلدي|اكل بيتي|محشي|طواجن|egyptian|egyptian food|masry"),
    "grills": _words_for("مشويات", "مشويات|مشاوي|مشوي|كباب|كفتة|ريش|طرب|grill|grills|grilled|grilled food|bbq|barbecue|kebab|kabab|kofta|mashweyat|mashawy|mashwy"),
    "seafood": _words_for("مأكولات بحرية", "مأكولات بحرية|اكل بحري|سمك|اسماك|جمبري|سي فود|seafood|fish|shrimp|samak|gambary"),
    "levantine": _words_for("سوري ولبناني", "سوري ولبناني|سوري|سورية|لبناني|لبنانية|شامي|syrian|lebanese|levantine|soury|lebnany|shamy"),
    "middle_eastern": _words_for("شرقي", "شرقي|اكل شرقي|middle eastern|shar2y|sharky"),
    "shawarma": _words_for("شاورما", "شاورما|شاورمة|shawarma|shawerma"),
    "pizza": _words_for("بيتزا", "بيتزا|بيتزات|pizza|pizzas|beetza"),
    "burgers": _words_for("برجر", "برجر|برغر|بورجر|برجرات|burger|burgers|hamburger"),
    "chicken": _words_for("فراخ", "فراخ|دجاج|فرايد تشيكن|بروست|chicken|fried chicken|wings|fera5|ferakh"),
    "sandwiches": _words_for("سندوتشات", "سندوتش|سندوتشات|ساندوتش|ساندوتشات|sandwich|sandwiches"),
    "italian": _words_for("إيطالي", "ايطالي|ايطالية|طلياني|باستا|مكرونة|italian|italy|itali|etaly|pasta"),
    "sushi_japanese": _words_for("سوشي وياباني", "سوشي وياباني|سوشي|ياباني|يابانية|رامن|sushi|japanese|ramen|yabany"),
    "asian": _words_for("آسيوي", "اسيوي|اسيوية|نودلز|asian|noodles|asyawy"),
    "international": _words_for("عالمي", "عالمي|اكل عالمي|غربي|international|western"),
    "healthy": _words_for("أكل صحي", "اكل صحي|صحي|هيلثي|دايت|healthy|healthy food|diet|salads"),
    "breakfast": _words_for("فطار وبرانش", "فطار وبرانش|فطار|افطار|فطور|نفطر|برانش|breakfast|brunch|fetar"),
    "desserts": _words_for("حلويات ومخبوزات", "حلويات ومخبوزات|حلويات|حلواني|ديزرت|مخبوزات|مخبز|dessert|desserts|sweets|something sweet|حاجة حلوة بعد الاكل|bakery|bakeries|halaweyat|7alaweyat"),
    "cafe": _words_for("كافيهات", "كافيهات|كافيه|قهوة|للقهوة|كوفي|cafe|cafes|coffee|coffee shop|ahwa"),
    "fast_food": _words_for("وجبات سريعة", "وجبات سريعة|اكل سريع|فاست فود|fast food|fastfood"),
}  # fmt: skip


@dataclass(frozen=True)
class NarrowerFood:
    """A dish or cuisine the taxonomy files inside a broader option.

    It is bound through the option's own ``source_category_names``, and the
    reply tells the user about the broader grouping. Unbound = unsupported.
    """

    label_ar: str
    label_en: str
    category: str  # a word in the published source category
    aliases: tuple[str, ...]


def _narrower(label_ar: str, label_en: str, category: str, aliases: str) -> NarrowerFood:
    return NarrowerFood(label_ar, label_en, category, _split(aliases))


NARROWER_FOODS = (
    _narrower("كشري", "Koshary", "koshari", "كشري|koshari|koshary|kushari|koshry"),
    _narrower("فول وطعمية", "Falafel", "falafel", "فول|طعمية|فلافل|foul|falafel|ta3meya|taameya"),
    _narrower("ستيك", "Steak", "steak", "ستيك|ستيكات|steak|steaks|steakhouse"),
    _narrower("تركي", "Turkish", "turkish", "تركي|تركية|turkish|torky"),
    _narrower("يمني", "Yemeni", "yemeni", "يمني|يمنية|مندي|yemeni|yamany|mandi"),
    _narrower("متوسطي", "Mediterranean", "mediterranean", "متوسطي|mediterranean"),
    _narrower("فلسطيني", "Palestinian", "palestinian", "فلسطيني|فلسطينية|palestinian"),
    _narrower("صيني", "Chinese", "chinese", "صيني|صينية|chinese|seeny"),
    _narrower("هندي", "Indian", "indian", "هندي|هندية|برياني|indian|hendy|biryani"),
    _narrower("مكسيكي", "Mexican", "mexican", "مكسيكي|مكسيكية|تاكو|mexican|tacos|taco|burrito|mexiky"),
    _narrower("أمريكي", "American", "american", "امريكي|امريكية|american"),
    _narrower("فرنسي", "French", "french", "فرنسي|فرنسية|french"),
    _narrower("أرجنتيني", "Argentinian", "argentinian", "ارجنتيني|argentinian|argentine"),
    _narrower("آيس كريم", "Ice cream", "ice cream", "ايس كريم|جيلاتي|ice cream|gelato"),
    _narrower("كريب", "Crepes", "creperie", "كريب|كريبات|crepe|crepes"),
    _narrower("عصائر", "Juice", "juice", "عصير|عصاير|عصائر|juice|juices"),
    _narrower("كوري", "Korean", "korean", "كوري|كورية|korean|korean bbq|كوري مشوي"),
    _narrower("تايلاندي", "Thai", "thai", "تايلاندي|تايلندي|thai"),
    _narrower("يوناني", "Greek", "greek", "يوناني|يونانية|greek"),
    _narrower("إسباني", "Spanish", "spanish", "اسباني|اسبانية|spanish"),
    _narrower("مغربي", "Moroccan", "moroccan", "مغربي|مغربية|moroccan"),
    _narrower("خليجي", "Gulf", "gulf", "خليجي|خليجية|سعودي|كبسة|saudi|khaleeji"),
    _narrower("نباتي", "Vegetarian", "vegetarian", "نباتي|نباتية|vegan|vegetarian"),
)  # fmt: skip

# Arabic or informal spellings of brands whose data titles are in English. Only
# a second search term: ``search_restaurants`` still decides whether one exists.
BRAND_SPELLINGS: dict[str, str] = {
    "كنتاكي": "KFC", "kentucky": "KFC", "كي اف سي": "KFC",
    "ماكدونالدز": "McDonald's", "ماكدونالز": "McDonald's", "ماك": "McDonald's", "mac": "McDonald's",
    "مكدونالدز": "McDonald's", "ماكدونالد": "McDonald's", "مكدونالد": "McDonald's",
    "macdonals": "McDonald's", "macdonalds": "McDonald's", "macdonald's": "McDonald's",
    "macdonald": "McDonald's", "mcdonals": "McDonald's", "mcdonald": "McDonald's",
    "بيتزا هت": "Pizza Hut", "هارديز": "Hardee's", "بافلو برجر": "Buffalo Burger",
    "بافلو": "Buffalo Burger", "بازوكا": "Bazooka", "برجر كينج": "Burger King",
    "برجر كنج": "Burger King", "بابا جونز": "Papa John", "دومينوز": "Domino's",
    "موري سوشي": "Mori Sushi", "كوستا": "Costa Coffee",
}  # fmt: skip

# Source categories that do not describe food; never offered as query aliases.
NON_FOOD_WORDS = frozenset(
    "restaurant restaurants shop store house stand takeout takeaway delivery "
    "family fusion eclectic fine dining food court gas station shopping mall "
    "market bar bistro brasserie buffet caterer convenience grocery country "
    "authentic cuisine the and of donburi kitchen lounge cafeteria".split()
)

# --- Message cues ----------------------------------------------------------

RECOMMEND_STRONG = _split(
    "رشح|رشحلي|رشحيلي|رشحولي|رشحلنا|ترشح|ترشحلي|ترشيح|ترشيحات|اقترح|اقترحلي"
    "|اقتراح|دلني|recommend|recommendation|recommendations|suggest|suggestion"
    "|suggestions|اروح فين|نروح فين|هنروح فين|ناكل فين|اكل فين|نتعشي فين|نتغدي فين|نسهر فين"
    "|where should i eat|where should we eat|where to eat|where can i eat|where can we eat"
    "|where should we go|where should i go|where should we have|where can i get|where can i find"
    "|tersha7ly|tersha7li|rasha7ly|rasha7li|rashahly|rasha7|rash7ly|rashahli|ershahly"
)
RECOMMEND_WEAK = _split(
    "عايز اكل|عاوز اكل|نفسي في|نفسي|جعان|جعانة|اكل فين|ناكل فين|اروح فين|احسن|افضل"
    "|مطعم كويس|مكان كويس|مكان حلو|مكان|مطاعم|مطعم|اكل|خروجة|best|good|top|nice|want to eat|eat|food"
    "|hungry|craving|looking for|places to eat|place to eat|restaurants|restaurant"
    "|places|place|spot|a7san|ahsan|mat3am|matam|mata3em|mataem|nefsy|ga3an|akl"
    "|dinner|lunch|عشا|غدا"
)
REVIEW_WORDS = _split(
    "ريفيو|ريفيوز|ريفيوهات|ريفيوهاته|ريفيوهاتها|مراجعات|مراجعة|تقييمات|اراء|آراء|رأي"
    "|رأي الناس|راي الناس|الناس بتقول|بيقولوا|تعليقات|تجارب|reviews|review|opinions"
    "|feedback|comments|people say|people think|customers say|customers think"
    "|كومنت|كومنتات|جربوه|جربه|اللي جرب|قالوا ايه|بيقولوا ايه|الناس قالت|الناس شايفة"
    "|اشتكي|بيشتكي|بيشتكوا|بتشتكي|بتشتكوا|اشتكوا|مبسوطة منه|مبسوطين منه|مبسوطة من|اتقالت عنه|اتقال عنه|بيتقال عنه|يستاهل|زعلانة منها|زعلانين من"
    "|happy with|said about|overrated|underrated|customers like|people like|like about|dislike|worth it|worth visiting|is it good"
    "|is it any good|there any good|food good|experience|experiences|nas bt2ol|nas bet2ol|nas 2alet"
    "|reviewz|ra2y el nas|ray el nas"
)
NEGATIVE_WORDS = _split(
    "شكاوي|شكاوى|شكوى|شكوة|عيوب|عيب|مشاكل|مشكلة|سلبي|سلبية|وحش|وحشة"
    "|اشتكي|بيشتكي|بيشتكوا|بتشتكي|بتشتكوا|اشتكوا|زفت|سيء|سيئة"
    "|اوحش|زعلانة منها|زعلانين من|dislike|disliked|hate about|worst|complaints|complaint|complain|negative|bad|problems|issues|downsides|cons"
    "|shakawy|moshkela"
)
POSITIVE_WORDS = _split(
    "ايجابي|ايجابية|مميزات|ميزة|بيمدحوا|positive|praise|pros|strengths|like about"
)
ASPECTS: dict[str, tuple[str, ...]] = {
    "address": _split("عنوان|العنوان|مكانه|مكانها|فين|address|where|street|3enwan|3nwan|enwan|feen|fen|fein"),
    "map": _split("خريطة|الخريطة|لوكيشن|اللوكيشن|موقعه|جوجل ماب|اروح له ازاي|اوصل ازاي|اوصله ازاي|اروحله ازاي|map|maps|google maps|location|directions|get to|get there|lokeshan"),
    "phone": _split("تليفون|تلفون|موبايل|رقم|نمرة|اتصل|اكلمهم|phone|telephone|number|mobile|call|contact|telefon|telephon|raqam|rakam|nemra"),
    "hours": _split("مواعيد|المواعيد|ساعات العمل|بيفتح|بيفتحوا|بيقفل|بيقفلوا|هيقفل|فاتح|فاتحين|مفتوح|hours|opening hours|open|opens|close|closes|closing|mawa3eed|mawaeed|byefta7|by2fel|bye2fel|fate7"),
    "website": _split("ويبسايت|موقع علي النت|موقع الكتروني|سايت|الموقع الالكتروني|website|site|web"),
    "menu": _split("منيو|المنيو|قائمة الطعام|menu"),
    "price": _split("سعر|اسعار|الاسعار|بكام|تكلفة|price|prices|cost|expensive|as3ar|bekam"),
    "rating": _split("تقييم|التقييم|كام نجمة|rating|rated|stars|score"),
    "general": _split("تفاصيل|معلومات|بيانات|احكيلي عن|ايه رايك في|رايك ايه في|رايك في|رايك|قولي عن|كلمني عن|حدثني عن|عرفني علي|details|detail|info|information|what do you think about|what do you think of|your opinion on|thoughts on|take on|سمعت عن"
    "|eh ra2yak fe|ra2yak fe|rayak fe|rayak|ra2yak|tell me about|tell me more about|more about|know about|tafaseel|tafasil|ma3lomat"),
}  # fmt: skip
# These describe a wish, not a lookup, unless a restaurant is being discussed.
WEAK_ASPECT_WORDS = (
    _split("فين|where|feen|fen|fein|فاتح|فاتحين|مفتوح|open|fate7")
    + ASPECTS["price"]
    + ASPECTS["rating"]
)
LOCATION_LIST = _split(
    "المناطق|مناطق|انهي مناطق|اماكن ايه|بتغطي|which areas|what areas|areas"
    "|supported locations|which locations|what locations|locations|districts"
    "|neighborhoods|manate2|manatek|where do you operate|where do you cover|انهي حتت|انهي حتة|حتت ايه|neighbourhoods|اغير المنطقة|غير المنطقة|منطقة تانية"
    "|change area|another area|different area"
)
CUISINE_LIST = _split(
    "انواع الاكل|انواع اكل|انواع المطاعم|انواع المطابخ|انواع|المطابخ|ايه الاكل المتاح"
    "|اكل ايه|ايه الاكل|انواع ايه|اصناف الاكل|اصناف|terms of cuisine|مطابخ ايه"
    "|cuisines|kinds of cuisine|types of cuisine|cuisine types|types of food|kinds of food|food types|what cuisines"
    "|types of restaurants|what food do you have|anwa3|anwa3 akl"
)
SEARCH_WORDS = _split(
    "دور على|دورلي على|دور|ابحث عن|ابحث|بحث|تعرف|عندك مطعم|عندكم مطعم|عندكم|عندك"
    "|look for|اسمه|اسمها|called|named|esmo|search|search for|look up|lookup|do you have|do you know|find|dawar|dawarly"
)
GREETINGS = _split(
    "السلام عليكم|سلام عليكم|سلام|اهلا|اهلين|هاي|هالو|ازيك|ازيكم|صباح الخير|مساء الخير"
    "|مرحبا|hi|hello|hey|good morning|good evening|salam|ahlan|ezayak|ezzayak"
)
THANKS = _split(
    "شكرا|متشكر|متشكرة|تسلم|تسلمي|ميرسي|thanks|thank you|thx|shokran|merci|bye|goodbye"
)
HELP = _split(
    "مساعدة|ساعدني|بتعمل ايه|تقدر تعمل ايه|help|what can you do|how does this work"
)
RESET = _split(
    "ابدأ من الاول|من الاول|نبدا من جديد|من جديد|امسح|محادثة جديدة|new conversation|new chat|start over|reset|restart|new search"
)
MORE = _split(
    "حاجة تانية|حاجه تانيه|حاجات تانية|مطعم تاني|مطاعم تانية|مكان تاني|اماكن تانية"
    "|اقتراحات تانية|اقتراح تاني|اختيارات تانية|حد تاني|واحد تاني|غيرهم|غيره|غيرها|غير دول"
    "|غير كده|كمان|المزيد|بديل|بدائل|بديل احسن|حاجة احسن|alternative|alternatives|a better alternative"
    "|better one|better option|something better|اقتراح احسن|another|another one|others|other options|other ones"
    "|other restaurants|other places|different options|different restaurants|different places|something else|anything else|something different"
    "|ايه تاني|what else|eh tany|more|show more|more options|next|7aga tanya|haga tanya|mat3am tany|kaman"
)
ANY_CUISINE = _split(
    "اي حاجة|اي حاجه|اي نوع|اي اكل|اي مطعم|كل الانواع|مش فارقة|مش فارق|مش مهم|متفرقش"
    "|مفيش تفضيل|any|anything|any cuisine|any type|doesn't matter|does not matter"
    "|don't care|no preference|whatever|surprise me|ay 7aga|ay haga|msh far2a"
    "|mesh far2a|all cuisines"
)
UNSURE = _split("مش عارف|مش عارفة|معرفش|مش متأكد|i don't know|don't know|not sure|no idea|msh 3aref|mesh 3aref|ma3rafsh")
PLAIN_NO = frozenset({"لا", "لاء", "لا شكرا", "no", "nope", "la", "la2"})
PRONOUNS = _split(
    "بتاعه|بتاعته|بتاعها|بتاعتها|بتاعهم|بتوعه|بتوعهم|عنه|عنها|عنهم|منه|منها|منهم|عنده|عندها|عندهم|فيهم|ده|دي|دا|هناك|نفسه"
    "|it|its|it's|his|her|him|their|they|them|this one|that one|this place|that place|there"
    "|this restaurant|that restaurant|same one|bta3o|beta3o|bta3to|beta3to|betaa3o"
    "|bta3ha|3ando|3anhom|dah"
)
ORDINALS: dict[int, tuple[str, ...]] = {
    1: _split("اول|اولاني|الاولاني|اولى|first|1st|awel|awal|awlany"),
    2: _split("تاني|ثاني|تانية|ثانية|second|2nd|tany|tani"),
    3: _split("تالت|ثالث|تالتة|third|3rd|talet"),
    4: _split("رابع|رابعة|fourth|4th|rabe3"),
    5: _split("خامس|خامسة|fifth|5th|5ames"),
    6: _split("سادس|sixth|6th"),
    7: _split("سابع|seventh|7th"),
    8: _split("تامن|ثامن|eighth|8th"),
    9: _split("تاسع|ninth|9th"),
    10: _split("عاشر|tenth|10th"),
    -1: _split("اخر|اخير|last|akher"),
}
EXPLAIN = _split(
    "ليه|لماذا|اشمعنى|ايه السبب|علي اساس ايه|بترتب ازاي|اخترته ليه|why|how did you rank"
    "|how come|what made you|how did you choose|how do you rank|explain|what makes it|leh|leih|3ala asas eh"
)
COMPARE = _split(
    "قارن|قارنلي|قارنيلي|قارني|مقارنة|الفرق بين|انهي احسن|انهي افضل|مين احسن|مين افضل"
    "|compare|comparison|versus|vs|difference between|مين فيهم احسن|انهي فيهم احسن|which of these|which of them|which is better|which one is better"
    "|2aren|qaren|2arenly"
)
BOTH = _split(
    "اول اتنين|اول مطعمين|the first two|first two|top two|بينهم|بين الاتنين|الاتنين|بين المطعمين|المطعمين|these two|those two|the two|both"
    "|them|these|beinhom|el etnein"
)
SUPERLATIVES = _split("احسن|افضل|اعلى|best|top|highest|a7san|ahsan")
DIRECT_NEGATIONS = _split("مش|غير|not|no|msh|mesh")  # only right before the food
NEGATIONS = _split(
    "مش عايز|مش عاوز|مش عايزة|مش عايزين|مش بحب|مبحبش|مش حابب|بكره|زهقت من|من غير|بلاش"
    "|not|don't want|do not want|don't like|do not like|hate|except|without"
    "|no more|tired of|anything but|any food but|بس مش|mesh 3ayez|msh 3ayez|mesh ayez|msh ayez|balash"
)
# Wishes the recommendation contract has no filter for. We say so openly.
UNAPPLIED_FILTERS: dict[str, tuple[str, ...]] = {
    "price": _split("رخيص|رخيصة|ارخص|على قد الايد|سعره كويس|غالي|cheap|cheaper|cheapest|affordable|budget|rekhis|re5is"),
    "delivery": _split("توصيل|دليفري|delivery|deliver"),
    "open_now": _split("فاتح دلوقتي|مفتوح دلوقتي|open now|fate7 delwa2ty"),
    "distance": _split("قريب مني|قريب|اقرب|جنبي|near me|nearest|closest|nearby|gambi|2oryb"),
    "ingredients": _split(
        "without cheese|no cheese|without onions|no onions|without garlic|no garlic|without sauce|no sauce"
        "|without meat|no meat|without nuts|no nuts|extra spicy|extra cheese|gluten free|gluten-free|dairy free|lactose free"
        "|من غير جبنة|من غير جبن|بدون جبنة|بدون جبن|من غير بصل|بدون بصل|من غير ثوم|بدون ثوم|من غير صوص|بدون صوص"
        "|من غير لحمة|بدون لحمة|من غير مكسرات|بدون مكسرات|حار اوي|زيادة جبنة|خالي من الجلوتين|من غير لاكتوز"
    ),
    "setting": _split("عائلي|عائلية|للعائلات|اطفال|رومانسي|هادي|اوت دور|family|kids|romantic|outdoor|quiet"),
}  # fmt: skip

NUMBER_WORDS: dict[str, int] = {
    "واحد": 1, "اتنين": 2, "مطعمين": 2, "مكانين": 2, "تلات": 3, "تلاته": 3, "ثلاثه": 3,
    "اربع": 4, "اربعه": 4, "خمس": 5, "خمسه": 5, "ست": 6, "سته": 6, "سبع": 7, "سبعه": 7,
    "تمن": 8, "تمانيه": 8, "تسع": 9, "تسعه": 9, "عشر": 10, "عشره": 10,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10,
}  # fmt: skip

PREPOSITIONS = frozenset({"في", "فى", "ف", "in", "at", "around", "fe", "fi", "fel", "fil"})

# Words that never form part of a restaurant name on their own.
FILLERS = frozenset(
    token.norm
    for token in tokenize(
        "عايز عايزه عاوز عاوزه عايزين محتاج ممكن لو سمحت سمحتي فضلك من عن في ف علي"
        " على مع يا انا احنا هو هي هم ايه اي ايوه اه طب طيب بس بقي كده كدا حاجه حاجات"
        " مطعم مطاعم المطعم المطاعم مكان اماكن وريني ورني هات هاتلي قولي قوللي اعرف"
        " اشوف شوف شوفلي ابعت ابعتلي اديني ادينى قد كام هل ما ماهو ماهي فيه فيها في"
        " كويس كويسه حلو حلوه جامد جميل لذيذ نضيف النهارده دلوقتي بكره بليل"
        " اكل الاكل ناكل اروح نروح جدا اوي قوي الي اللي ان انه او ولا و لي ليا لينا نوع تبع"
        " بتاع بتاعت بتاعة عندهم عنده عندها واحد شويه كل الناس بتاعتي معين محدد"
        " القايمه قايمه القائمه ترتيب المره عشان علشان صاحبي اصحابي العيله"
        " i me my we us you your a an the of for to in at on is are am was do does did"
        " can could would will please pls show give get tell know want need like some"
        " any there this that these those what whats which who how about and or with"
        " from restaurant restaurants place places one ones list have has im id lets let"
        " go going tonight today now really very good great nice best top see read ok okay"
        " yes yeah so just also then near area city evening morning general mood"
        " joint joints spot spots called group decent list kinds something somewhere someone find looking the that"
        " but till until when long time فرع branch بين between common customer customers most often usually main biggest اكتر الزباين بتشتكي منها thing things better حيث مش عارف الاقي نلاقي ليله الليله نتعشي نتغدي اتعشي اتغدي امتي"
        " ana 3ayez 3awez ayez awez 3ayz aayez momken law sama7t el al il fe fi fel 3ala 3an"
        " eh wala w mat3am matam mata3em mataem akl 7aga haga kwayes 7elw helw gamb"
        " wareny hatly ay be b men"
    )
)
