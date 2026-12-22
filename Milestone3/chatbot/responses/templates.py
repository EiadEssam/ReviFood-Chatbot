"""Controlled Arabic and English templates: the default responder.

Every restaurant fact is copied from the shared records in ``Facts``. Missing
values are reported as unavailable, never guessed.
"""

from __future__ import annotations

from typing import Callable

from ...contracts import RestaurantRecord, SentimentLabel
from ..evidence import PlaceProfile, SentimentSummary
from ..routing import BuildContext
from .facts import Facts, ReplyKind

_FILTER_NAMES = {
    "price": ("السعر", "price"),
    "delivery": ("التوصيل", "delivery"),
    "open_now": ("المفتوح دلوقتي", "open now"),
    "distance": ("القرب منك", "distance from you"),
    "setting": ("نوع القعدة", "setting"),
    "ingredients": ("المكونات", "ingredients"),
}
_ASPECT_NAMES = {
    "address": ("العنوان", "Address"),
    "map": ("الخريطة", "Map"),
    "phone": ("التليفون", "Phone"),
    "hours": ("المواعيد", "Opening hours"),
    "website": ("الموقع الإلكتروني", "Website"),
    "menu": ("المنيو", "Menu"),
    "price": ("السعر", "Price"),
    "rating": ("تقييم جوجل", "Google rating"),
}
_DAYS_AR = {
    "monday": "الاتنين", "tuesday": "التلات", "wednesday": "الأربع",
    "thursday": "الخميس", "friday": "الجمعة", "saturday": "السبت", "sunday": "الحد",
}  # fmt: skip


def build(context: BuildContext) -> "TemplateResponder":
    """Factory named in ``config/models.json``."""
    del context
    return TemplateResponder()


def day_name(day: str, language: str) -> str:
    return _DAYS_AR.get(day.strip().lower(), day) if language == "ar" else day


class TemplateResponder:
    def respond(self, facts: Facts) -> str:
        handler: Callable[[Facts], str] | None = getattr(
            self, f"_{facts.kind.value}", None
        )
        return (handler or self._problem)(facts)

    # Small talk and guidance -------------------------------------------------

    def _greeting(self, f: Facts) -> str:
        return _pick(
            f,
            "أهلاً بيك! قولي نفسك في إيه وفي أنهي منطقة، أو اسألني عن مطعم بالاسم.",
            "Hi! Tell me what you're craving and where, or ask me about a restaurant by name.",
        )

    def _thanks(self, f: Facts) -> str:
        return _pick(f, "العفو، بالهنا والشفا!", "You're welcome. Enjoy your meal!")

    def _help(self, f: Facts) -> str:
        return _pick(
            f,
            "أقدر أرشحلك مطاعم حسب نوع الأكل والمنطقة، وأقولك الناس بتقول إيه عن مطعم، "
            "وأقارن بين مطعمين، وأشرحلك ليه رشحت مكان. كله من ريفيوهات حقيقية.",
            "I can suggest restaurants by food and area, show what customers say about a "
            "place, compare two places, and explain my picks. It all comes from real reviews.",
        )

    def _reset(self, f: Facts) -> str:
        return _pick(
            f, "تمام، بدأنا من جديد. نفسك في إيه؟", "Starting over. What are you craving?"
        )

    def _not_understood(self, f: Facts) -> str:
        return _pick(
            f,
            "مش متأكد إني فهمتك. قولي نوع الأكل والمنطقة، أو اسم مطعم عايز تعرف عنه.",
            "I'm not sure I understood. Tell me a food and an area, or the name of a "
            "restaurant you want to know about.",
        )

    def _unsupported_service(self, f: Facts) -> str:
        return _pick(
            f,
            "مقدرش أطلب أكل أو أحجز أو أدفع، أنا بس بساعدك تختار. قولي نوع الأكل والمنطقة وأرشحلك.",
            "I can't place orders, book or pay. I only help you choose. Tell me a food and an "
            "area and I'll suggest places.",
        )

    def _empty_message(self, f: Facts) -> str:
        return _pick(f, "اكتب سؤالك وأنا أساعدك.", "Type a question and I'll help.")

    def _message_too_long(self, f: Facts) -> str:
        return _pick(
            f,
            "الرسالة طويلة شوية. اكتبها باختصار: المنطقة ونوع الأكل.",
            "That message is too long. Shorten it to an area and a cuisine.",
        )

    # Clarifying questions ----------------------------------------------------

    @staticmethod
    def _unknown_lead(f: Facts) -> str:
        if f.unknown_name is None:
            return ""
        return _pick(
            f,
            f"للأسف «{f.unknown_name}» مش موجود في الداتا عندي، فمقدرش أقيمه بشكل موثوق. "
            "لكن أقدر أرشحلك بديل. ",
            f"“{f.unknown_name}” isn't in our data, so I can't judge it reliably. "
            "I can find you an alternative, though. ",
        )

    def _ask_location(self, f: Facts) -> str:
        if f.unknown_name is None and f.cuisine:
            lead = _pick(f, f"{f.cuisine}، تمام. ", f"{f.cuisine}, got it. ")
        else:
            lead = self._unknown_lead(f)
        return lead + _pick(
            f,
            f"تحب في أنهي منطقة: {_join(f.options, 'ar', 'ولا')}؟",
            f"Which area: {_join(f.options, 'en', 'or')}?",
        )

    def _ask_cuisine(self, f: Facts) -> str:
        if f.unknown_name is not None:
            return self._unknown_lead(f) + _pick(
                f, "المطعم ده بيقدم نوع أكل إيه؟", "What kind of food does it serve?"
            )
        if f.location:
            return _pick(
                f,
                f"تمام، {f.location}. نفسك في نوع أكل معين؟",
                f"{f.location}, got it. What kind of food?",
            )
        return _pick(f, "نفسك في نوع أكل إيه؟", "What kind of food are you craving?")

    def _ask_which_location(self, f: Facts) -> str:
        return _pick(
            f,
            f"تقصد أنهي منطقة بالظبط: {_join(f.options, 'ar', 'ولا')}؟",
            f"Which area do you mean: {_join(f.options, 'en', 'or')}?",
        )

    def _ask_which_cuisine(self, f: Facts) -> str:
        return _pick(
            f,
            f"أبدأ بأنهي نوع: {_join(f.options, 'ar', 'ولا')}؟",
            f"Which one should I start with: {_join(f.options, 'en', 'or')}?",
        )

    def _ask_which_restaurant(self, f: Facts) -> str:
        if f.other_area:
            lead = _pick(
                f,
                f"مش لاقيه في {f.location}، بس لقيته في مناطق تانية. تقصد أنهي واحد؟",
                f"I can't find it in {f.location}, but it exists elsewhere. Which one?",
            )
        elif f.total and f.total > len(f.options):
            lead = _pick(
                f,
                f"لقيت {f.total} {'نتايج' if f.total <= 10 else 'نتيجة'}، ودي أول {len(f.options)}. تقصد أنهي واحد؟ "
                "ممكن تقولي المنطقة كمان.",
                f"I found {f.total} matches; here are the first {len(f.options)}. "
                "Which one? You can also name the area.",
            )
        else:
            lead = _pick(f, "لقيت أكتر من واحد. تقصد أنهي؟", "I found more than one. Which do you mean?")
        if f.unknown_name:
            missing = _pick(
                f,
                f"«{f.unknown_name}» مش موجود في الداتا عندي. ",
                f"“{f.unknown_name}” isn't in our data. ",
            )
            lead = missing + lead
        return "\n".join([lead, *(f"{n}. {name}" for n, name in enumerate(f.options, 1))])

    def _ask_restaurant(self, f: Facts) -> str:
        return _pick(
            f,
            "تقصد أنهي مطعم؟ اكتب اسمه، أو خليني أرشحلك الأول.",
            "Which restaurant? Type its name, or ask me for suggestions first.",
        )

    def _out_of_range(self, f: Facts) -> str:
        n = f.count or 0
        return _pick(
            f,
            f"آخر قايمة فيها {_restaurants_ar(n)} بس. تقصد أنهي واحد؟",
            f"The last list has only {_restaurants_en(n)}. Which one do you mean?",
        )

    # Recommendations ---------------------------------------------------------

    def _recommendations(self, f: Facts) -> str:
        n = len(f.restaurants)
        if f.unknown_name or f.alternative_to:
            name = f.unknown_name or f.alternative_to
            lead = self._unknown_lead(f)
            text = lead + _pick(
                f,
                f"دي بدائل لـ «{name}»: {_restaurants_ar(n, f.cuisine)}{self._area(f)}.",
                f"Instead of “{name}”, here {'is 1 pick' if n == 1 else f'are {n} picks'}{self._scope(f)}.",
            )
        else:
            text = _pick(
                f,
                f"لقيتلك {_restaurants_ar(n, f.cuisine)}{self._area(f)}.",
                f"Here are {n} picks{self._scope(f)}."
                if n > 1
                else f"Here is 1 pick{self._scope(f)}.",
            )
        if f.count and n < f.count and not f.further_down:
            text += _pick(
                f, " مفيش غيرهم في الداتا عندنا." if n > 1 else " مفيش غيره في الداتا عندنا.",
                " Our data has no others.",
            )  # fmt: skip
        if f.further_down:
            text += _pick(
                f,
                " ترتيبهم بعد اللي شفتهم.",
                " They rank below the ones you have seen.",
            )
        if f.narrower:
            text += _pick(
                f,
                f"\nالداتا بتحط «{f.narrower}» ضمن «{f.cuisine}»، فمش شرط كل النتايج تكون {f.narrower}.",
                f"\nOur data files {f.narrower} under {f.cuisine}, so not every result "
                f"is necessarily {f.narrower}.",
            )
        if f.name_matched_food:
            text += _pick(f, "\nالنتائج مطابقة بالاسم في الداتا، مش تأكيد للمنيو الحالي.",
                          "\nMatches are based on restaurant names in our data, not verified menus.")
        return text + self._filters_note(f)

    def _no_match(self, f: Facts) -> str:
        if f.name_matched_food:
            return _pick(f, f"ملقتش مطاعم كشري بالاسم{self._area(f)} في الداتا. تحب مطاعم مصري عامة أو منطقة تانية؟",
                         f"No restaurant names match Koshary{(' in ' + f.location) if f.location else ''} in our data. Try Egyptian restaurants or another area?")
        text = self._unknown_lead(f) + _pick(
            f,
            f"مفيش في الداتا عندنا مطاعم{self._scope(f)}. ده مش معناه إنها مش موجودة في الحقيقة.",
            f"Our data has no matching restaurants{self._scope(f)}. Some may exist "
            "that we did not collect.",
        )
        if f.options:
            return text + _pick(
                f,
                f" بس عندنا {f.cuisine} في {_join(f.options, 'ar')}. نوسع البحث؟",
                f" We do have {f.cuisine} in {_join(f.options, 'en')}. Widen the search?",
            )
        return text + _pick(f, " نوسع البحث؟", " Widen the search?")

    def _no_more(self, f: Facts) -> str:
        if f.name_matched_food:
            return _pick(f, "مفيش مطاعم كشري إضافية مطابقة بالاسم في نتائج البحث. تحب توسع البحث؟",
                         "No more name-matched Koshary restaurants in these search results. Widen the search?")
        what = f"مطاعم {f.cuisine}" if f.cuisine else "المطاعم"
        return _pick(
            f,
            f"كده عرضتلك كل {what}{self._area(f)} اللي في الداتا عندنا. "
            "جرّب نوع أكل أو منطقة تانية.",
            f"You have seen every match{self._scope(f)} in our dataset. "
            "Try another cuisine or area.",
        )

    @staticmethod
    def _scope(f: Facts) -> str:
        if f.language == "ar":
            cuisine = f" {f.cuisine}" if f.cuisine else ""
            return cuisine + (f" في {f.location}" if f.location else "")
        cuisine = f" for {f.cuisine}" if f.cuisine else ""
        return cuisine + (f" in {f.location}" if f.location else "")

    @staticmethod
    def _area(f: Facts) -> str:
        return f" في {f.location}" if f.location else ""

    @staticmethod
    def _filters_note(f: Facts) -> str:
        if not f.unapplied_filters:
            return ""
        index = 0 if f.language == "ar" else 1
        note = ""
        if "distance" in f.unapplied_filters:
            note = _pick(
                f,
                "\nمعنديش بيانات مسافات، فالترشيح حسب المنطقة مش حسب الأقرب ليك.",
                "\nI have no distance data: these match the area, not how near they are to you.",
            )
        names = [_FILTER_NAMES[k][index] for k in f.unapplied_filters if k != "distance"]
        if names:
            note += _pick(
                f,
                f"\nمش بقدر أفلتر حسب {_join(names, 'ar')}، فراجع البيانات دي بنفسك.",
                f"\nI can't filter by {_join(names, 'en')}, so please check that yourself.",
            )
        return note

    # One restaurant ----------------------------------------------------------

    def _details(self, f: Facts) -> str:
        profile = f.profile
        if profile is None:
            return self._problem(f)
        place = profile.place
        wanted = [a for a in f.aspects if a in _ASPECT_NAMES]
        lines = [
            place.title
            if wanted
            else _pick(
                f,
                f"ده اللي عندنا عن {place.title}.",
                f"Here is what our data says about {place.title}.",
            )
        ]
        closed = _closed_note(place, f)
        if closed:
            lines.append(closed)
        if not wanted:
            where = [label for label in (profile.area, profile.cuisine) if label]
            if where:
                lines.append(_pick(f, "، ", ", ").join(where) + ".")
            return "\n".join(lines + self._evidence_lines(f, profile))
        index = 0 if f.language == "ar" else 1
        for aspect in wanted:
            value = aspect_value(place, aspect, f.language)
            missing = _pick(f, "غير متاح في الداتا عندنا", "not available in our data")
            gap = "\n" if value and "\n" in value else " "
            lines.append(f"{_ASPECT_NAMES[aspect][index]}:{gap}{value or missing}")
        return "\n".join(lines)

    @staticmethod
    def _evidence_lines(f: Facts, profile: PlaceProfile) -> list[str]:
        rating = aspect_value(profile.place, "rating", f.language)
        lines = [
            _pick(f, f"تقييم جوجل: {rating}.", f"Google rating: {rating}.")
            if rating
            else _pick(f, "مفيش تقييم جوجل متسجل.", "No Google rating is recorded.")
        ]
        if not profile.reviews_in_data:
            lines.append(
                _pick(
                    f,
                    "مفيش ريفيوهات ليه في الداتا عندنا.",
                    "We have no reviews of it in our data.",
                )
            )
            return lines
        lines.append(sentiment_line(profile.sentiment, f.language))
        return lines

    def _reviews(self, f: Facts) -> str:
        profile = f.profile
        if profile is None:
            return self._problem(f)
        title, n = profile.place.title, profile.reviews_in_data
        if n == 0:
            return "\n".join(
                [
                    _pick(
                        f,
                        f"مفيش ريفيوهات لـ {title} في الداتا عندنا.",
                        f"We have no reviews of {title} in our data.",
                    ),
                    self._evidence_lines(f, profile)[0],
                ]
            )
        lines = [
            _pick(
                f,
                f"عندنا {_reviews_ar(n)} لـ {title}.",
                f"We have {_reviews_en(n)} of {title}.",
            ),
            sentiment_line(profile.sentiment, f.language),
        ]
        if f.review_filter:
            lines.append(self._filtered_line(f))
        return "\n".join(lines)

    @staticmethod
    def _filtered_line(f: Facts) -> str:
        n, negative = len(f.reviews) - f.low_star, f.review_filter == "negative"
        by_stars = f.filter_basis == "stars"
        if f.language == "ar":
            kind = "سلبي" if negative else "إيجابي"
            stars = "نجمة أو نجمتين" if negative else "أربع أو خمس نجوم"
            basis = f"بتقييم {stars}" if by_stars else f"متصنف {kind} بشكل موثوق"
            text = (
                f"دول اللي {basis}: {_reviews_ar(n)}." if n else f"مفيش بينها ريفيو {basis}."
            )
            if f.low_star:
                text += (
                    f" وفيه {_reviews_ar(f.low_star)} أصحابها ادوا نجمة أو نجمتين "
                    "من غير ما الموديل يصنفها سلبي، وعارضهم كمان."
                )
            if f.reviews and negative:
                text += " معنديش تصنيف للشكاوى حسب الموضوع، فدي كلام الناس زي ما هو."
            return text
        kind = "negative" if negative else "positive"
        stars = "one or two stars" if negative else "four or five stars"
        basis = f"with {stars}" if by_stars else f"reliably classified as {kind}"
        text = (
            f"Showing the {_reviews_en(n)} {basis}." if n else f"None of them is {basis}."
        )
        if f.low_star:
            text += (
                f" Also showing {_reviews_en(f.low_star)} with one or two stars that the "
                "model did not classify as negative."
            )
        if f.reviews and negative:
            text += " I can't group complaints by topic, so these are the customers' own words."
        return text

    # Explanation and comparison ------------------------------------------------

    def _explanation(self, f: Facts) -> str:
        profile = f.profile
        if profile is None:
            return self._problem(f)
        title = profile.place.title
        if profile.rank is None:
            lead = _pick(
                f,
                f"{title} مش داخل في ترتيب الترشيحات عندنا، فده اللي نعرفه عنه:",
                f"{title} is not part of our ranking, so here is what we know:",
            )
            return "\n".join([lead, *self._evidence_lines(f, profile)])
        rank = profile.rank
        lines = [_pick(f, f"ليه {title}؟", f"Why {title}?"), *reasons(profile, f.language)]
        if rank.sentiment_part is not None and rank.used_sentiment:
            lines.append(
                _pick(
                    f,
                    f"درجة الترتيب {rank.score} من 5: جزء التقييم {rank.rating_part} "
                    f"وجزء الآراء {rank.sentiment_part}. دي مش تقييم جوجل.",
                    f"Its ranking score is {rank.score} out of 5: {rank.rating_part} from the "
                    f"rating and {rank.sentiment_part} from reviews. This is not the Google rating.",
                )
            )
        else:
            lines.append(
                _pick(
                    f,
                    f"درجة الترتيب {rank.score} من 5، من التقييم وعدده بس. دي مش تقييم جوجل.",
                    f"Its ranking score is {rank.score} out of 5, from the rating and its "
                    "count only. This is not the Google rating.",
                )
            )
        return "\n".join(lines)

    def _ask_comparison(self, f: Facts) -> str:
        if f.unknown_name:
            return _pick(
                f,
                f"«{f.unknown_name}» مش موجود في الداتا عندي. قولي اسم مطعم تاني للمقارنة.",
                f"“{f.unknown_name}” isn't in our data. Name another restaurant to compare.",
            )
        if f.profiles:
            title = f.profiles[0].place.title
            return _pick(
                f, f"أقارن {title} بأنهي مطعم؟", f"Compare {title} with which restaurant?"
            )
        return _pick(
            f,
            "قولي اسم المطعمين اللي عايز تقارن بينهم.",
            "Which two restaurants should I compare?",
        )

    def _comparison(self, f: Facts) -> str:
        if len(f.profiles) < 2:
            return self._problem(f)
        names = [p.place.title for p in f.profiles]
        lead = _pick(
            f,
            f"مقارنة بين {_join(names, 'ar')}.",
            f"Comparing {_join(names, 'en')}.",
        )
        return "\n".join([lead, *comparison_points(f.profiles, f.language)])

    def _text_analysis(self, f: Facts) -> str:
        if f.prediction is None:
            return self._analysis_unavailable(f)
        label = f.prediction.label
        if f.prediction.uncertain or label is SentimentLabel.NEUTRAL:
            return _pick(
                f,
                "النص ده مستبعد من تحليل المشاعر الموثوق، فمش هقدر أقول إيجابي ولا سلبي.",
                "This text is excluded from reliable sentiment analysis, so I won't call it "
                "positive or negative.",
            )
        positive = label is SentimentLabel.POSITIVE
        return _pick(
            f,
            f"الموديل صنف النص ده {'إيجابي' if positive else 'سلبي'}.",
            f"The model classifies this text as {'positive' if positive else 'negative'}.",
        )

    def _analysis_unavailable(self, f: Facts) -> str:
        return _pick(
            f,
            "تحليل النصوص الجديدة مش متاح على الجهاز ده. الريفيوهات المتحللة قبل كده شغالة عادي.",
            "Live analysis of new text is unavailable here. Reviews that were already "
            "analysed still work.",
        )

    # Lists, unsupported values and failures ------------------------------------

    def _locations(self, f: Facts) -> str:
        return _pick(
            f,
            f"المناطق المتاحة: {_join(f.options, 'ar')}.",
            f"I cover {_join(f.options, 'en')}.",
        )

    def _cuisines(self, f: Facts) -> str:
        where_ar = f" في {f.location}" if f.location else ""
        where_en = f" in {f.location}" if f.location else ""
        if not f.options:
            return _pick(
                f,
                f"مفيش أنواع أكل متسجلة{where_ar} في الداتا حالياً.",
                f"No cuisines are listed{where_en} in our dataset yet.",
            )
        return _pick(
            f,
            f"أنواع الأكل المتاحة{where_ar}: {_join(f.options, 'ar')}.",
            f"Cuisines available{where_en}: {_join(f.options, 'en')}.",
        )

    def _unsupported_location(self, f: Facts) -> str:
        return _pick(
            f,
            (f"«{f.mention}» برا المناطق اللي ريفي فود بيغطيها. " if f.mention else "المنطقة دي مش متاحة. ")
            + f"بنغطي {_join(f.options, 'ar')} بس. تحب أنهي؟",
            (f"Revifood doesn't cover “{f.mention}” yet. " if f.mention else "We don't cover that area. ")
            + f"It covers {_join(f.options, 'en')}. Which one?",
        )  # fmt: skip

    def _unsupported_cuisine(self, f: Facts) -> str:
        what = f.mention or f.cuisine
        text = _pick(
            f,
            f"«{what}» مش متاح في أي منطقة عندنا." if what else "النوع ده مش متاح عندنا.",
            f"“{what}” isn't available in our data." if what else "We don't have that cuisine.",
        )  # fmt: skip
        if f.options:
            text += _pick(
                f,
                f" المتاح: {_join(f.options, 'ar')}.",
                f" Available: {_join(f.options, 'en')}.",
            )
        return text

    def _not_connected(self, f: Facts) -> str:
        return _pick(
            f,
            "قاعدة بيانات المطاعم لسه مش متوصلة، فمش هقدر أجيب نتايج دلوقتي.",
            "The restaurant database is not connected yet, so I can't look anything up.",
        )

    def _data_unavailable(self, f: Facts) -> str:
        return _pick(
            f,
            "بيانات المطاعم مش متاحة دلوقتي.",
            "The restaurant data is unavailable right now.",
        )

    def _problem(self, f: Facts) -> str:
        return _pick(
            f,
            "معرفتش أجيب البيانات دي دلوقتي. جرّب تاني كمان شوية.",
            "I couldn't get that information just now. Please try again shortly.",
        )


# Evidence wording, also used by the interface ---------------------------------


def sentiment_line(s: SentimentSummary, language: str) -> str:
    """Trusted counts with their sample size; percentages only with enough evidence."""
    arabic = language == "ar"
    if not s.enough:
        return (
            f"أدلة المشاعر الموثوقة محدودة ({_trusted_ar(s.trusted)})، فمش هحسب نسب."
            if arabic
            else f"Reliable sentiment evidence is limited ({_trusted_en(s.trusted)}), "
            "so no percentages."
        )
    if arabic:
        text = (
            f"من {_trusted_ar(s.trusted)}: {s.positive} إيجابي ({s.positive_percent}%) "
            f"و{s.negative} سلبي ({s.negative_percent}%)."
        )
        return text + (f" {s.excluded} مستبعد من التحليل الموثوق." if s.excluded else "")
    text = (
        f"Of {_trusted_en(s.trusted)}, {s.positive} are positive ({s.positive_percent}%) "
        f"and {s.negative} negative ({s.negative_percent}%)."
    )
    excluded = f" {s.excluded} excluded from reliable sentiment analysis." if s.excluded else ""
    return text + excluded


def reasons(profile: PlaceProfile, language: str) -> tuple[str, ...]:
    """Why a restaurant was picked: only factors the ranking really used."""
    place, s, rank = profile.place, profile.sentiment, profile.rank
    arabic = language == "ar"
    found = []
    if rank is not None:
        if arabic:
            kind = f"{profile.cuisine} " if profile.cuisine else ""
            area = f"في {profile.area}" if profile.area else ""
            found.append(f"ترتيبه {rank.position} من {rank.out_of} {kind}{area}.")
        else:
            kind = f" for {profile.cuisine}" if profile.cuisine else ""
            area = f" in {profile.area}" if profile.area else ""
            found.append(f"Ranked {rank.position} of {rank.out_of}{kind}{area}.")
    if place.total_score is not None and place.reviews_count is not None:
        found.append(
            f"تقييمه على جوجل {place.total_score} من {place.reviews_count:,} تقييم."
            if arabic
            else f"Google rating {place.total_score} from {place.reviews_count:,} ratings."
        )
    if rank is not None and rank.used_sentiment and s.enough:
        found.append(
            f"{s.positive} من {_trusted_ar(s.trusted)} إيجابي، وده داخل في الترتيب."
            if arabic
            else f"{s.positive} of {_trusted_en(s.trusted)} are positive, which counts in the ranking."
        )
    elif rank is not None:
        found.append(
            "الريفيوهات الموثوقة قليلة، فالترتيب معتمد على تقييم جوجل بس."
            if arabic
            else "Too few trusted reviews, so the ranking uses the Google rating only."
        )
    return tuple(found)


def comparison_points(profiles: tuple[PlaceProfile, ...], language: str) -> list[str]:
    """Differences the data supports. It deliberately names no overall winner."""
    arabic = language == "ar"
    points = []
    rated = [p for p in profiles if p.place.total_score is not None]
    if len(rated) == len(profiles):
        best = max(rated, key=lambda p: p.place.total_score or 0)
        others = [p for p in rated if p is not best]
        scores = _join([str(p.place.total_score) for p in others], language)
        if all(p.place.total_score == best.place.total_score for p in others):
            points.append(
                f"تقييم جوجل متساوي: {best.place.total_score}."
                if arabic
                else f"Their Google ratings are equal: {best.place.total_score}."
            )
        else:
            points.append(
                f"تقييم جوجل أعلى عند {best.place.title}: {best.place.total_score} مقابل {scores}."
                if arabic
                else f"{best.place.title} has the higher Google rating: "
                f"{best.place.total_score} against {scores}."
            )
    elif len(rated) < len(profiles):
        names = _join([p.place.title for p in profiles if p not in rated], language)
        points.append(
            f"مفيش تقييم جوجل متسجل لـ {names}."
            if arabic
            else f"No Google rating is recorded for {names}."
        )
    weak = [p for p in profiles if not p.sentiment.enough]
    if weak:
        names = _join([p.place.title for p in weak], language)
        points.append(
            f"الريفيوهات الموثوقة قليلة لـ {names}، فمقارنة الآراء مش عادلة."
            if arabic
            else f"Too few trusted reviews for {names}, so sentiment can't be compared fairly."
        )
        return points
    top = max(profiles, key=lambda p: p.sentiment.positive_percent or 0)
    rest = [p for p in profiles if p is not top]
    if all(p.sentiment.positive_percent == top.sentiment.positive_percent for p in rest):
        points.append(
            f"نسبة الآراء الإيجابية الموثوقة متساوية: {top.sentiment.positive_percent}%."
            if arabic
            else f"Their trusted positive share is equal: {top.sentiment.positive_percent}%."
        )
    else:
        of = "من" if arabic else "of"
        shares = [f"{p.sentiment.positive_percent}% {of} {p.sentiment.trusted}" for p in rest]
        points.append(
            f"نسبة الإيجابي أعلى عند {top.place.title}: {top.sentiment.positive_percent}% "
            f"({top.sentiment.trusted} ريفيو موثوق) مقابل {_join(shares, 'ar')}."
            if arabic
            else f"{top.place.title} has the higher positive share: "
            f"{top.sentiment.positive_percent}% of {top.sentiment.trusted} trusted reviews, "
            f"against {_join(shares, 'en')}."
        )
    sizes = [p.sentiment.trusted for p in profiles]
    if min(sizes) < 10 or max(sizes) >= 3 * min(sizes):
        points.append(
            "عدد الريفيوهات صغير أو متفاوت، فاعتبرها مؤشر مش حكم."
            if arabic
            else "The samples are small or uneven, so treat this as a hint, not a verdict."
        )
    return points


# Shared formatting ------------------------------------------------------------


def aspect_value(place: RestaurantRecord, aspect: str, language: str) -> str | None:
    """Render one field exactly as stored, or None when it is missing."""
    if aspect == "address":
        return place.address
    if aspect == "map":
        return place.url
    if aspect == "phone":
        return place.phone
    if aspect == "website":
        return place.website
    if aspect == "menu":
        return place.menu
    if aspect == "price":
        return place.price
    if aspect == "rating":
        if place.total_score is None:
            return None
        if place.reviews_count is None:
            return f"{place.total_score}"
        counted = (
            f"من {place.reviews_count:,} تقييم"
            if language == "ar"
            else f"from {place.reviews_count:,} ratings"
        )
        return f"{place.total_score} {counted}"
    if aspect == "hours" and place.opening_hours:
        return "\n".join(
            f"{day_name(entry.day, language)}: {entry.hours}"
            for entry in place.opening_hours
        )
    return None


def _closed_note(place: RestaurantRecord, f: Facts) -> str | None:
    if place.permanently_closed:
        return _pick(f, "مسجل إنه مقفول نهائياً.", "Listed as permanently closed.")
    if place.temporarily_closed:
        return _pick(f, "مسجل إنه مقفول مؤقتاً.", "Listed as temporarily closed.")
    return None


def _pick(facts: Facts, arabic: str, english: str) -> str:
    return arabic if facts.language == "ar" else english


def _join(items: tuple[str, ...] | list[str], language: str, word: str = "") -> str:
    items = list(items)
    if len(items) < 2:
        return "".join(items)
    if language == "ar":
        last = f" {word} " if word else " و"
        return "، ".join(items[:-1]) + last + items[-1]
    return ", ".join(items[:-1]) + f" {word or 'and'} " + items[-1]


def _restaurants_ar(n: int, cuisine: str | None = None) -> str:
    kind = f" {cuisine}" if cuisine else ""
    if n == 1:
        return f"مطعم{kind} واحد"
    if n == 2:
        return f"مطعمين{kind}"
    return f"{n} {'مطاعم' if n <= 10 else 'مطعم'}{kind}"


def _restaurants_en(n: int) -> str:
    return "1 restaurant" if n == 1 else f"{n} restaurants"


def _reviews_ar(n: int) -> str:
    if n == 1:
        return "ريفيو واحد"
    return f"{n} ريفيوهات" if 3 <= n <= 10 else f"{n} ريفيو"


def _reviews_en(n: int) -> str:
    return "1 review" if n == 1 else f"{n} reviews"


def _trusted_ar(n: int) -> str:
    return "ريفيو واحد موثوق" if n == 1 else f"{n} ريفيو موثوق"


def _trusted_en(n: int) -> str:
    return "1 trusted review" if n == 1 else f"{n} trusted reviews"
