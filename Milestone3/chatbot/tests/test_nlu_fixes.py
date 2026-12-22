"""Regression tests for four understanding fixes found in scripted conversations."""

from __future__ import annotations

import unittest

from Milestone3.chatbot import ChatSession, create_application
from Milestone3.chatbot.nlu.cues import read_cues
from Milestone3.chatbot.nlu.semantic_repair_e4c import SemanticRepair
from Milestone3.chatbot.responses import ReplyKind
from Milestone3.chatbot.state import read_memory


def never_called(payload, **kwargs):  # these fixes must not need the model
    raise AssertionError("Ollama must not be called for this message")


def hybrid_session() -> ChatSession:
    engine = create_application("mock").engine
    engine.semantic_parser = SemanticRepair(engine.catalog, transport=never_called)
    return ChatSession(engine)


class PronounTest(unittest.TestCase):
    def test_arabic_from_it_refers_to_the_restaurant(self) -> None:
        for text in ("فيه شكاوي منه؟", "فيه شكاوي منها؟", "عايز اسمع الناس بتقول ايه منهم"):
            self.assertTrue(read_cues(text).pronoun, text)


class IngredientTest(unittest.TestCase):
    def test_ingredient_wishes_are_unapplied_filters(self) -> None:
        for text in ("pizza without cheese", "no onions please", "برجر من غير بصل", "بيتزا بدون جبنة"):
            self.assertIn("ingredients", read_cues(text).unapplied_filters, text)

    def test_the_reply_says_it_cannot_filter_ingredients(self) -> None:
        reply = hybrid_session().send("pizza in fifth settlement without cheese")
        self.assertEqual(reply.kind, ReplyKind.RECOMMENDATIONS)
        self.assertIn("ingredients", reply.response.message)


class UnsupportedServiceTest(unittest.TestCase):
    def test_orders_get_a_clear_refusal(self) -> None:
        for text in ("order me a pizza", "get me a burger delivered", "اطلبلي بيتزا"):
            reply = hybrid_session().send(text)
            self.assertEqual(reply.kind, ReplyKind.UNSUPPORTED_SERVICE, text)

    def test_a_normal_request_is_not_a_service_request(self) -> None:
        reply = hybrid_session().send("best burgers in fifth settlement")
        self.assertNotEqual(reply.kind, ReplyKind.UNSUPPORTED_SERVICE)


class OtherThanThisFoodTest(unittest.TestCase):
    def test_the_current_cuisine_is_excluded_in_both_languages(self) -> None:
        for follow_up in ("غير الأكل ده", "something different"):
            chat = hybrid_session()
            first = chat.send("burgers in fifth settlement")
            self.assertEqual(first.kind, ReplyKind.RECOMMENDATIONS)
            shown = {r.place_id for r in first.facts.restaurants}
            second = chat.send(follow_up)
            self.assertEqual(second.kind, ReplyKind.RECOMMENDATIONS, follow_up)
            self.assertIn("burgers", read_memory(chat.state).avoid, follow_up)
            self.assertFalse(shown & {r.place_id for r in second.facts.restaurants}, follow_up)

    def test_without_a_current_cuisine_nothing_is_excluded(self) -> None:
        reply = hybrid_session().send("something different")
        self.assertNotEqual(reply.kind, ReplyKind.RECOMMENDATIONS)


if __name__ == "__main__":
    unittest.main()
