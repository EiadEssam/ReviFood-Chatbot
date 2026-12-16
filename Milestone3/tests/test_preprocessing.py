"""Regression tests for the extracted Milestone 1 preprocessing logic."""

from __future__ import annotations

import importlib.util
import unittest
from unittest.mock import patch

import emoji

from Milestone3.sentiment import preprocessing
from Milestone3.sentiment.preprocessing import (
    arabizi_flag,
    clean_text,
    detect_language,
    emoji_to_text,
    flag_exact_duplicates,
    flag_near_duplicates,
    has_elongation,
    is_owner_reply_copy,
    make_final,
    near_duplicate_matches,
    normalize_arabic,
    preprocess_review,
    preprocess_text,
    reduce_repeats,
    remove_noise,
    strip_translation,
)


class PreprocessingRegressionTest(unittest.TestCase):
    def test_remove_noise_matches_notebook(self) -> None:
        source = (
            "  Hi https://example.test +20 123 456 7890 "
            "\u200b“good” 😀  "
        )
        self.assertEqual(remove_noise(source), 'Hi "good" 😀')

    def test_arabic_normalization_and_repeats_match_notebook(self) -> None:
        self.assertEqual(
            normalize_arabic("أ إ آ ى ةّ"),
            "ا ا ا ي ة",
        )
        self.assertEqual(
            normalize_arabic("أ إ آ ى ةّ", ta_marbuta=True),
            "ا ا ا ي ه",
        )
        self.assertEqual(reduce_repeats("جميييل soooo"), "جميل soo")
        self.assertTrue(has_elongation("جميييل soooo"))

    def test_language_detection_matches_notebook(self) -> None:
        self.assertEqual(detect_language("مرحبا"), "ar")
        self.assertEqual(detect_language("hello"), "en")
        self.assertEqual(detect_language("مرحبا hello"), "mixed")
        self.assertEqual(detect_language("7elw yasta"), "arabizi")
        self.assertTrue(arabizi_flag("7elw yasta"))
        self.assertEqual(detect_language("😀"), "none")
        self.assertEqual(detect_language("你好"), "other")

    def test_translation_stripping_matches_notebook(self) -> None:
        text = "مرحبا كيف حالك؟\n\nHello, how are you today?"
        translated = "Hello, how are you today?"
        self.assertEqual(
            strip_translation(text, translated),
            "مرحبا كيف حالك؟",
        )

        source = (
            "مرحبا كيف حالك اليوم يا صديقي العزيز"
            "\n\n"
            + "Hello " * 10
        )
        self.assertEqual(
            strip_translation(source),
            "مرحبا كيف حالك اليوم يا صديقي العزيز",
        )

    def test_clean_text_and_final_text_match_notebook(self) -> None:
        self.assertEqual(
            clean_text("أإآى جميييل!!!"),
            "اي جميل!!!",
        )
        self.assertEqual(
            make_final("The food was GOOD!!!"),
            "the food was good",
        )

    def test_emoji_conversion_matches_notebook_package(self) -> None:
        self.assertEqual(emoji.__version__, "2.2.0")
        self.assertEqual(emoji_to_text("good 👋"), "good waving_hand")

    def test_emoji_conversion_does_not_silent_fallback(self) -> None:
        with patch.object(preprocessing, "_emoji", None):
            with self.assertRaises(RuntimeError):
                emoji_to_text("good 👋")

    def test_owner_reply_copy_matches_notebook(self) -> None:
        self.assertTrue(
            is_owner_reply_copy("great food", "  great food ")
        )
        self.assertFalse(is_owner_reply_copy("great food", "different"))

    def test_structured_pipeline_matches_notebook_columns(self) -> None:
        processed = preprocess_text(
            "أكل ممتاز!!!",
            text_translated="Excellent food",
        )
        self.assertEqual(processed.text_raw, "أكل ممتاز!!!")
        self.assertEqual(processed.text_src, "أكل ممتاز!!!")
        self.assertEqual(processed.text_clean, "اكل ممتاز!!!")
        self.assertEqual(processed.text_model, "اكل ممتاز!!!")
        self.assertEqual(processed.text_final, "اكل ممتاز")
        self.assertEqual(processed.language, "ar")
        self.assertFalse(processed.has_elongation)
        self.assertEqual(processed.n_words, 2)
        self.assertEqual(processed.n_tokens, 2)

    def test_invalid_and_empty_inputs_are_safe(self) -> None:
        for value in (None, object(), 123, b"\xff"):
            processed = preprocess_text(value)
            self.assertEqual(processed.text_raw, "")
            self.assertEqual(processed.text_clean, "")
            self.assertEqual(processed.text_final, "")
            self.assertEqual(processed.language, "none")

        self.assertEqual(preprocess_text("").text_clean, "")
        self.assertEqual(preprocess_text("   ").text_clean, "")

    def test_review_pipeline_preserves_owner_reply_flag(self) -> None:
        review = preprocess_review(
            "great food",
            response_from_owner_text=" great food ",
        )
        self.assertTrue(review.owner_reply_copy)
        self.assertEqual(review.language, "en")
        self.assertEqual(review.text_final, "great food")

    def test_exact_duplicate_flags_match_notebook(self) -> None:
        self.assertEqual(
            flag_exact_duplicates(["same", "other", "same", "same"]),
            (False, False, True, True),
        )

    def test_near_duplicate_flags_later_matches_only(self) -> None:
        self.assertEqual(
            flag_near_duplicates(
                ["aaaaaaaaaaaaaaaa", "aaaaaaaaaaaaaaab", "other text"]
            ),
            (False, True, False),
        )

    @unittest.skipUnless(
        importlib.util.find_spec("sklearn"),
        "sklearn is only required for this compatibility regression",
    )
    def test_near_duplicate_matches_sklearn(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        texts = [
            "hello world",
            "hello worlds",
            "aaaaaaaaaaaaaaaa",
            "aaaaaaaaaaaaaaab",
            "other text",
        ]
        matrix = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
        ).fit_transform(texts)
        similarity = (matrix @ matrix.T).toarray()
        expected = tuple(
            any(
                similarity[earlier, later] >= 0.90
                for earlier in range(later)
            )
            for later in range(len(texts))
        )
        self.assertEqual(flag_near_duplicates(texts), expected)

    @unittest.skipUnless(
        importlib.util.find_spec("sklearn"),
        "sklearn is only required for this compatibility regression",
    )
    def test_near_duplicate_reference_matches_sklearn(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        references = [
            "hello world",
            "aaaaaaaaaaaaaaaa",
        ]
        candidates = [
            "hello worlds",
            "aaaaaaaaaaaaaaab",
            "other text",
        ]
        texts = references + candidates
        matrix = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
        ).fit_transform(texts)
        similarity = (matrix @ matrix.T).toarray()
        expected = tuple(
            any(
                similarity[reference, len(references) + candidate]
                >= 0.90
                for reference in range(len(references))
            )
            for candidate in range(len(candidates))
        )
        self.assertEqual(
            near_duplicate_matches(candidates, references),
            expected,
        )


if __name__ == "__main__":
    unittest.main()
