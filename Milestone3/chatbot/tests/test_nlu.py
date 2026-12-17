"""Understanding: languages, slots, names, ambiguity and unsupported values."""

from __future__ import annotations

import unittest

from Milestone3.chatbot import create_application, new_conversation
from Milestone3.chatbot.catalog import Catalog
from Milestone3.chatbot.evaluation.nlu_eval import HELD_OUT, evaluate
from Milestone3.chatbot.nlu.cues import read_cues
from Milestone3.chatbot.nlu.text import detect_language, fold_latin, normalize_word
from Milestone3.contracts import (
    CuisineOption,
    ErrorCode,
    IntentName,
    InvalidInputError,
    ResponseStatus,
)
from Milestone3.tests.fixtures import MockRecommendationService


class TextTest(unittest.TestCase):
    def test_arabic_variants_are_unified(self) -> None:
        self.assertEqual(normalize_word("إيطالى"), normalize_word("ايطالي"))
        self.assertEqual(normalize_word("أُولَى"), "اولي")
        self.assertEqual(normalize_word("برجررررر"), "برجر")
        self.assertEqual(normalize_word("٥"), "5")

    def test_arabizi_spellings_fold_together(self) -> None:
        self.assertEqual(fold_latin("5ames"), fold_latin("khamis"))
        self.assertEqual(fold_latin("re7ab"), fold_latin("rehab"))

    def test_language_detection(self) -> None:
        for text, expected in {
            "رشحلي مطعم": "ar",
            "best burger in the 5th settlement": "en",
            "عايز burger": "mixed",
            "3ayez akol": "arabizi",
            "??": "none",
        }.items():
            self.assertEqual(detect_language(text).value, expected, text)


class CueTest(unittest.TestCase):
    def test_another_is_not_the_second(self) -> None:
        self.assertTrue(read_cues("مطعم تاني").more)
        self.assertIsNone(read_cues("مطعم تاني").ordinal)
        self.assertEqual(read_cues("المطعم التاني").ordinal, 2)

    def test_first_settlement_is_not_the_first_restaurant(self) -> None:
        self.assertIsNone(read_cues("مطاعم في التجمع الأول").ordinal)
        self.assertIsNone(read_cues("food in First Settlement").ordinal)

    def test_number_two_is_not_a_phone_request(self) -> None:
        cues = read_cues("رقم 2")
        self.assertEqual((cues.ordinal, cues.aspects), (2, ()))
        self.assertIn("phone", read_cues("رقم المطعم التاني").aspects)

    def test_possessive_endings_refer_back(self) -> None:
        self.assertTrue(read_cues("عنوانه").pronoun)
        self.assertEqual(read_cues("مواعيدهم").aspects, ("hours",))


class UnderstandingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = create_application("mock").engine

    def understand(self, message: str):
        return self.engine.understand_query(message, new_conversation())

    def test_development_set_does_not_regress(self) -> None:
        score = evaluate()["all"]
        self.assertGreaterEqual(score.exact / score.total, 0.97)

    def test_held_out_set_does_not_regress(self) -> None:
        score = evaluate(HELD_OUT)["all"]
        self.assertGreaterEqual(score.exact / score.total, 0.60)

    def test_missing_fields_are_explicit(self) -> None:
        result = self.understand("رشحلي مطعم")
        self.assertEqual(result.missing_fields, ("cuisine_id", "location_id"))
        self.assertEqual(result.status, ResponseStatus.PARTIAL)

    def test_vague_area_lists_the_possible_ones(self) -> None:
        result = self.understand("مطاعم في التجمع")
        self.assertIsNone(result.location_id)
        self.assertEqual(result.ambiguities, ("Fifth Settlement", "First Settlement"))

    def test_unsupported_values_are_typed_errors(self) -> None:
        area = self.understand("مطاعم في المعادي")
        self.assertEqual(area.error.code, ErrorCode.UNSUPPORTED_LOCATION)
        food = self.understand("thai food in rehab")
        self.assertEqual(food.error.code, ErrorCode.UNSUPPORTED_CUISINE)
        self.assertIsNone(food.cuisine_id)

    def test_rejected_cuisine_is_not_used(self) -> None:
        self.assertEqual(self.understand("مش عايز سمك عايز برجر").cuisine_id, "burgers")
        self.assertEqual(self.understand("not seafood, burgers").cuisine_id, "burgers")
        self.assertEqual(self.understand("عايز برجر مش بيتزا").cuisine_id, "burgers")
        self.assertIsNone(self.understand("I hate italian food").cuisine_id)

    def test_blank_message_follows_the_contract(self) -> None:
        with self.assertRaises(InvalidInputError):
            self.understand("   ")

    def test_english_words_are_not_mistaken_for_places(self) -> None:
        self.assertNotEqual(
            self.understand("who made you?").status, ResponseStatus.UNSUPPORTED
        )

    def test_every_option_label_is_understood(self) -> None:
        """Quick-reply buttons send these labels, so each must map back."""
        catalog = self.engine.catalog
        for language in ("ar", "en"):
            for option in catalog.cuisines():
                label = catalog.cuisine_label(option.cuisine_id, language)
                self.assertEqual(self.understand(label).cuisine_id, option.cuisine_id)
            for option in catalog.locations():
                label = catalog.location_label(option.location_id, language)
                self.assertEqual(self.understand(label).location_id, option.location_id)


class TaxonomyBindingTest(unittest.TestCase):
    """Aliases must follow whatever taxonomy Eyad publishes."""

    @staticmethod
    def catalog(*options: CuisineOption) -> Catalog:
        class Service(MockRecommendationService):
            def get_supported_cuisines(self, location_id=None):
                return options

        return Catalog(Service())

    def ids(self, catalog: Catalog, text: str):
        from Milestone3.chatbot.nlu.text import tokenize

        spans = catalog.cuisine_matcher().find(tokenize(text))
        return spans[0].value if spans else None

    def test_words_follow_the_published_identifier(self) -> None:
        catalog = self.catalog(CuisineOption("seafood", "Seafood"))
        self.assertEqual(self.ids(catalog, "سمك"), ("seafood",))

    def test_unpublished_cuisine_is_unsupported_not_guessed(self) -> None:
        catalog = self.catalog(CuisineOption("italian", "Italian"))
        self.assertEqual(self.ids(catalog, "سوشي"), ())

    def test_dish_binds_through_the_source_category_and_says_so(self) -> None:
        catalog = self.catalog(
            CuisineOption("egyptian", "Egyptian", ("Koshari restaurant",))
        )
        self.assertEqual(self.ids(catalog, "كشري"), ("egyptian",))
        self.assertEqual(catalog.narrower_food("كشري", "egyptian", "en"), "Koshary")
        self.assertIsNone(catalog.narrower_food("أكل مصري", "egyptian", "en"))


class IntentValuesTest(unittest.TestCase):
    def test_no_new_intents(self) -> None:
        self.assertEqual(
            {i.value for i in IntentName},
            {"recommend", "details", "reviews", "locations", "cuisines", "search", "unknown"},
        )


if __name__ == "__main__":
    unittest.main()
