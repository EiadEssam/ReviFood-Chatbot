"""Any number of models can be added, routed, and can fail safely."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path

from Milestone3.chatbot import create_application, new_conversation
from Milestone3.chatbot.responses import Facts, ReplyKind
from Milestone3.chatbot.routing import (
    BuildContext,
    ManifestError,
    ModelGateway,
    ModelRegistry,
    ModelSpec,
    NoModelAvailableError,
    RouteContext,
    RouteDecision,
    collect_traces,
    register_entries,
)
from Milestone3.chatbot.routing.services import RoutedSentiment
from Milestone3.contracts import (
    IntentName,
    InvalidInputError,
    NLUResult,
    SentimentLabel,
    SentimentPrediction,
)


class FakeSentiment:
    def __init__(self, model_id: str, label=SentimentLabel.POSITIVE, short=False) -> None:
        self.model_id, self.label, self.short = model_id, label, short
        self.seen: list[str] = []

    def predict_batch(self, texts):
        self.seen += texts
        texts = texts[1:] if self.short else texts
        return tuple(
            SentimentPrediction(t, self.label, model_id=self.model_id) for t in texts
        )


def broken():
    raise OSError("weights not found")


def gateway(*specs: ModelSpec) -> ModelGateway:
    registry = ModelRegistry()
    for spec in specs:
        registry.register(spec)
    return ModelGateway(registry)


def spec(model_id: str, model=None, loader=None, **options) -> ModelSpec:
    options.setdefault("task", "sentiment")
    return ModelSpec(model_id=model_id, loader=loader or (lambda: model), **options)


class GatewayTest(unittest.TestCase):
    def test_many_models_route_by_language_and_keep_order(self) -> None:
        models = {name: FakeSentiment(name) for name in ("ar", "en", "general")}
        gate = gateway(
            spec("general", models["general"], priority=99),
            spec("ar", models["ar"], languages=frozenset({"ar"})),
            spec("en", models["en"], languages=frozenset({"en"})),
        )
        texts = ["أكل حلو", "nice food", "مكان هادي", "عايز burger"]
        results = RoutedSentiment(gate).predict_batch(texts)
        self.assertEqual([r.model_id for r in results], ["ar", "en", "ar", "general"])
        self.assertEqual([r.input_text for r in results], texts)

    def test_falls_back_when_loading_or_output_fails(self) -> None:
        gate = gateway(
            spec("missing", loader=broken, priority=3),
            spec("malformed", FakeSentiment("malformed", short=True), priority=2),
            spec("good", FakeSentiment("good"), priority=1),
        )
        with collect_traces() as traces:
            result = RoutedSentiment(gate).predict_sentiment("nice")
        self.assertEqual(result.model_id, "good")
        self.assertEqual(
            [a.outcome for a in traces[0].attempts], ["unavailable", "failed", "used"]
        )

    def test_reports_when_nothing_is_available(self) -> None:
        with self.assertRaises(NoModelAvailableError):
            RoutedSentiment(gateway()).predict_sentiment("nice")

    def test_invalid_input_is_not_retried_on_other_models(self) -> None:
        model = FakeSentiment("m")
        with self.assertRaises(InvalidInputError):
            RoutedSentiment(gateway(spec("m", model))).predict_batch(["ok", " "])
        self.assertEqual(model.seen, [])

    def test_custom_router_decides(self) -> None:
        class LongTextRouter:
            def select(self, context, candidates):
                large = len(context.text) > 10
                return RouteDecision(("large" if large else "small",), "length")

        gate = gateway(
            spec("small", FakeSentiment("small")), spec("large", FakeSentiment("large"))
        )
        gate.set_router(LongTextRouter(), task="sentiment")
        service = RoutedSentiment(gate)
        self.assertEqual(service.predict_sentiment("ok").model_id, "small")
        self.assertEqual(service.predict_sentiment("a longer text").model_id, "large")

    def test_broken_router_uses_the_default_policy(self) -> None:
        class BadRouter:
            def select(self, context, candidates):
                raise RuntimeError("router crashed")

        gate = gateway(spec("only", FakeSentiment("only")))
        gate.set_router(BadRouter())
        with collect_traces() as traces:
            RoutedSentiment(gate).predict_sentiment("ok")
        self.assertIn("router failed", traces[0].reason)

    def test_new_task_types_need_no_code_change(self) -> None:
        gate = gateway(spec("photo-tagger", str.upper, task="photo_tagging"))
        result = gate.run(RouteContext("photo_tagging"), lambda model: model("ok"))
        self.assertEqual(result.value, "OK")

    def test_models_load_once_and_lazily(self) -> None:
        loads = []
        gate = gateway(spec("m", loader=lambda: loads.append(1) or FakeSentiment("m")))
        self.assertEqual(loads, [])
        threads = [
            threading.Thread(target=RoutedSentiment(gate).predict_sentiment, args=("ok",))
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(loads, [1])


class RegistryTest(unittest.TestCase):
    def test_mock_models_are_refused_in_real_mode(self) -> None:
        with self.assertRaises(ValueError):
            ModelRegistry().register(spec("mock", FakeSentiment("mock"), is_mock=True))

    def test_duplicate_ids_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            gateway(spec("same"), spec("same"))

    def test_manifest_errors_name_the_problem(self) -> None:
        with self.assertRaisesRegex(ManifestError, "factory"):
            register_entries(
                ModelRegistry(), [{"id": "x", "task": "nlu"}], BuildContext("real")
            )

    def test_model_added_from_a_manifest_file(self) -> None:
        entry = {
            "id": "extra-nlu",
            "task": "nlu",
            "factory": "Milestone3.chatbot.tests.test_routing:build_extra_nlu",
            "modes": ["mock"],
            "priority": 500,
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "models.json"
            path.write_text(json.dumps({"models": [entry]}), encoding="utf-8")
            app = create_application("mock", manifest=path)
        result = app.engine.converse("anything at all", new_conversation())
        self.assertEqual(result.response.nlu.intent, IntentName.LOCATIONS)


class ExtraNLU:
    def understand_query(self, message, conversation_state):
        return NLUResult(intent=IntentName.LOCATIONS, confidence=1.0)


def build_extra_nlu(context: BuildContext) -> ExtraNLU:
    del context
    return ExtraNLU()


class ModelsInsideTheChatbotTest(unittest.TestCase):
    """Added models cannot damage the conversation or invent facts."""

    def setUp(self) -> None:
        self.app = create_application("mock")

    def add(self, task: str, model: object, priority: int) -> None:
        self.app.registry.register(spec(f"new-{task}", model, task=task, priority=priority))

    def ask(self, message: str):
        return self.app.engine.converse(message, new_conversation())

    def test_unknown_intent_escalates_to_the_next_model(self) -> None:
        class Understands:
            def understand_query(self, message, conversation_state):
                return NLUResult(intent=IntentName.CUISINES, confidence=0.8)

        self.add("nlu", Understands(), priority=1)
        result = self.ask("blah blah blah")
        self.assertEqual(result.kind, ReplyKind.CUISINES)
        self.assertEqual(
            [a.outcome for a in result.traces[0].attempts], ["passed", "used"]
        )

    def test_invented_location_id_is_rejected(self) -> None:
        class Invents:
            def understand_query(self, message, conversation_state):
                return NLUResult(intent=IntentName.RECOMMEND, location_id="atlantis")

        self.add("nlu", Invents(), priority=999)
        result = self.ask("برجر في التجمع الخامس")
        self.assertEqual(result.response.nlu.location_id, "fifth_settlement")

    def test_message_only_model_gets_multi_turn_for_free(self) -> None:
        class OneMessage:
            def understand_query(self, message, conversation_state):
                found = "italian" if "ital" in message else None
                place = "al_rehab" if "rehab" in message else None
                return NLUResult(IntentName.RECOMMEND, location_id=place, cuisine_id=found)

        self.add("nlu", OneMessage(), priority=999)
        first = self.ask("rehab")
        second = self.app.engine.converse("ital", first.state)
        self.assertEqual(second.response.nlu.location_id, "al_rehab")
        self.assertEqual(len(second.response.recommendations.items), 2)

    def test_hallucinating_writer_is_replaced_by_the_template(self) -> None:
        class Hallucinates:
            def respond(self, facts: Facts) -> str:
                return "Call +20 999 999 9999, rated 4.9, see https://fake.example"

        self.add("response", Hallucinates(), priority=999)
        result = self.ask("address of Demo Burger Lab")
        self.assertNotIn("4.9", result.response.message)
        self.assertIn("Demo Walk", result.response.message)

    def test_grounded_writer_is_used(self) -> None:
        class Careful:
            def respond(self, facts: Facts) -> str:
                return f"Here you go: {facts.restaurant.address}"

        self.add("response", Careful(), priority=999)
        result = self.ask("address of Demo Burger Lab")
        self.assertTrue(result.response.message.startswith("Here you go"))


if __name__ == "__main__":
    unittest.main()
