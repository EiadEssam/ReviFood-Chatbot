"""Terminal chat: python -m Milestone3.chatbot --mode mock"""

from __future__ import annotations

import argparse
import sys

from . import BackendNotReadyError, ChatSession, create_application


def main() -> int:
    parser = argparse.ArgumentParser(description="Chat with REVI_FOOD in the terminal.")
    parser.add_argument("--mode", choices=("real", "mock"), default="real")
    options = parser.parse_args()
    for stream in (sys.stdout, sys.stdin):
        stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    try:
        app = create_application(options.mode)
    except BackendNotReadyError as exc:
        print(exc)
        return 1
    if app.mode == "mock":
        print("DEMO DATA: these restaurants are not real.")
    session = ChatSession(app.engine)
    while True:
        try:
            message = input("> ")
        except (EOFError, KeyboardInterrupt):
            return 0
        result = session.send(message)
        print(result.response.message)
        for n, place in enumerate(result.facts.restaurants, 1):
            print(f"  {n}. {place.title} ({place.total_score or 'no rating'})")
        for review in result.facts.reviews[:3]:
            print(f'  "{review.text_raw}"')


if __name__ == "__main__":
    raise SystemExit(main())
