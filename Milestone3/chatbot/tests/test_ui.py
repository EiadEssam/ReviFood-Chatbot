"""Interface markup, plus a full run of the app when Streamlit is installed."""

from __future__ import annotations

import importlib.util
import os
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from Milestone3.chatbot.adapters.mock import RESTAURANTS
from Milestone3.chatbot.evidence import PlaceProfile, RankFacts, SentimentSummary
from Milestone3.chatbot.ui import components as ui
from Milestone3.chatbot.ui.art import art_class, art_css
from Milestone3.contracts import (
    RestaurantRecord,
    ReviewRecord,
    SentimentLabel,
    SentimentPrediction,
)

APP = Path(ui.__file__).parents[1] / "app.py"
PLACE = RESTAURANTS[0]


def profile(place=PLACE, positive=18, negative=2, excluded=4, **more) -> PlaceProfile:
    return PlaceProfile(place, SentimentSummary.of(positive, negative, excluded), **more)


class ComponentTest(unittest.TestCase):
    def test_data_is_escaped_and_stays_on_one_line(self) -> None:
        hostile = "<script>alert(1)</script>\n\nnext"
        place = RestaurantRecord("x", hostile, address=hostile, category_name=hostile)
        for markup in (
            ui.place_card(profile(place), "ar", 1),
            ui.choice_row(1, profile(place), "en"),
            ui.contact(place, "en"),
            ui.comparison((profile(place), profile()), "en"),
            ui.review_quote(ReviewRecord("r", "x", text_raw=hostile), "ar"),
            ui.user_message(hostile),
            ui.bot_message(hostile, "ar"),
        ):
            self.assertNotIn("<script", markup)
            self.assertNotIn("\n", markup)  # a blank line would break the HTML block

    def test_only_web_links_are_rendered(self) -> None:
        self.assertIsNone(ui.safe_url("javascript:alert(1)"))
        self.assertIsNone(ui.safe_url("//evil.example"))
        place = replace(PLACE, url="javascript:alert(1)", website=None)
        self.assertNotIn("javascript", ui.contact(place, "en"))

    def test_sentiment_bar_matches_the_counts(self) -> None:
        markup = ui.sentiment(SentimentSummary.of(18, 2, 4), "en")
        self.assertIn("90% positive of 20 trusted reviews", markup)
        for part in ("flex-grow:18", "flex-grow:2", "flex-grow:4", "4 excluded"):
            self.assertIn(part, markup)
        self.assertIn("Excluded from reliable sentiment analysis", markup)

    def test_limited_evidence_shows_no_percentage(self) -> None:
        markup = ui.sentiment(SentimentSummary.of(2, 0, 1), "en")
        self.assertIn("Limited reliable sentiment", markup)
        self.assertNotIn("%", markup)
        self.assertNotIn("rv-bar", markup)

    def test_rating_and_sentiment_are_separate(self) -> None:
        markup = ui.place_card(profile(rank=RankFacts(1, 9, 4.5, 4.4, 4.7, True)), "en", 1)
        self.assertLess(markup.index("rv-rating"), markup.index("rv-sentiment"))
        self.assertIn("312 Google ratings", markup)
        self.assertIn("WHY THIS PICK?", markup)
        self.assertNotIn("4.5 ", markup)  # the ranking score is not shown as a rating

    def test_T23_broken_or_missing_photo_shows_the_illustration(self) -> None:
        with_photo = SimpleNamespace(cuisine_id="burgers", image_url="https://x.example/a.jpg")
        markup = ui.media(with_photo, "en")
        self.assertIn('<img src="https://x.example/a.jpg" alt=""', markup)
        self.assertIn("rv-art-burger", markup)  # painted behind the photo
        for url in (None, "javascript:alert(1)"):
            markup = ui.media(SimpleNamespace(cuisine_id="pizza", image_url=url), "en")
            self.assertNotIn("<img", markup)
            self.assertIn("not a photo", markup)

    def test_every_illustration_exists(self) -> None:
        css = art_css()
        for option in ("egyptian", "sushi_japanese", "fast_food", None, "unknown"):
            self.assertIn(f".{art_class(option)}{{", css)

    def test_review_keeps_text_stars_and_label_apart(self) -> None:
        review = ReviewRecord(
            "r", "x", original_rating=2, text_raw="Line one<br>line two",
            predicted_sentiment=SentimentPrediction("", SentimentLabel.NEUTRAL),
        )  # fmt: skip
        markup = ui.review_quote(review, "en")
        self.assertIn("Line one<br>line two", markup)
        self.assertIn("2 of 5 stars", markup)
        self.assertIn("Excluded from reliable sentiment analysis", markup)
        self.assertNotIn("rv-tone", ui.review_quote(review, "en", labelled=False))

    def test_empty_fields_are_skipped_unless_asked_for(self) -> None:
        bare = RestaurantRecord("x", "Bare")
        self.assertEqual(ui.contact(bare, "en"), "")
        self.assertEqual(ui.contact(bare, "en", ("phone",)).count("Not available"), 1)

    def test_T26_T27_direction_follows_the_language(self) -> None:
        self.assertIn('dir="rtl"', ui.bot_message("KFC كويس", "ar"))
        self.assertIn('dir="ltr"', ui.bot_message("KFC is good", "en"))
        self.assertIn("<bdi>Demo Trattoria Luna</bdi>", ui.place_card(profile(), "ar"))


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "Streamlit is not installed")
class AppTest(unittest.TestCase):
    """Runs the real app with invented data, in real Streamlit."""

    def setUp(self) -> None:
        from streamlit.testing.v1 import AppTest as Harness

        patch = mock.patch.dict(os.environ, {"REVIFOOD_MODE": "mock"})
        patch.start()
        self.addCleanup(patch.stop)
        self.app = Harness.from_file(str(APP), default_timeout=30).run()
        self.assertFalse(self.app.exception)

    def press(self, key: str) -> None:
        self.app.button(key=key).click().run()
        self.assertFalse(self.app.exception, key)

    def say(self, message: str) -> None:
        self.app.chat_input[0].set_value(message).run()
        self.assertFalse(self.app.exception, message)

    def test_T21_T22_T25_chips_fill_the_conversation_and_reruns_keep_it(self) -> None:
        self.press("chip-home-0")  # Burgers
        self.press("chip-turn1-0")  # Fifth Settlement
        turns = self.app.session_state.turns
        self.assertEqual(turns[-1][1].kind.value, "recommendations")
        self.app.run()
        self.assertEqual(len(self.app.session_state.turns), 2)

    def test_home_actions_and_card_buttons(self) -> None:
        for action, kind in (
            ("go-find", "ask_cuisine"),
            ("go-real", "ask_restaurant"),
            ("go-versus", "ask_comparison"),
        ):
            self.press(action)
            self.assertEqual(self.app.session_state.turns[-1][1].kind.value, kind)
            self.press("nav-new")
        self.say("burgers in fifth settlement")
        for action in ("reviews", "details", "explain", "compare"):
            self.press(f"act-0-1-{action}")
        self.press("nav-home")
        self.press("chip-continue")

    def test_T24_new_conversation(self) -> None:
        self.say("عايز مشويات في الرحاب")
        self.press("nav-new")
        self.assertEqual(self.app.session_state.turns, [])
        self.assertIsNone(self.app.session_state.conversation.current_location_id)


if __name__ == "__main__":
    unittest.main()
