"""Run explicitly on the local real database, not via default unit discovery."""
from Milestone3.chatbot.bootstrap import create_application
from Milestone3.chatbot.engine import ChatSession
from Milestone3.chatbot.nlu.koshary_scope import name_matches
from Milestone3.chatbot.responses import ReplyKind

def main():
    app = create_application("real")
    def check(chat, message, expected=None, dish=False):
        result = chat.send(message)
        items = result.response.recommendations.items if result.response.recommendations else ()
        print(message, result.kind.value, [i.restaurant.title for i in items])
        if expected is not None:
            assert result.kind in expected, result.response.message
        if dish:
            assert all(name_matches(i.restaurant.title) for i in items)
        return result, items
    rec = (ReplyKind.RECOMMENDATIONS,)
    chat = ChatSession(app.engine)
    _, first = check(chat, "عايز كشري في التجمع الخامس", rec, True)
    assert first
    _, second = check(chat, "Any other places?", (ReplyKind.RECOMMENDATIONS, ReplyKind.NO_MORE), True)
    assert not ({i.restaurant.place_id for i in first} & {i.restaurant.place_id for i in second})
    check(chat, "عايز مطاعم مصري في التجمع الخامس", rec)
    assert not __import__('Milestone3.chatbot.state', fromlist=['read_memory']).read_memory(chat.state).koshary_only
    chat = ChatSession(app.engine)
    check(chat, "عايز كشري", (ReplyKind.ASK_LOCATION,))
    _, items = check(chat, "الرحاب", rec, True)
    assert items
    check(ChatSession(app.engine), "Koshary in First Settlement", (ReplyKind.NO_MATCH,), True)
    for query, cuisine in [("برجر في الرحاب", "burgers"), ("فراخ في الرحاب", "chicken"), ("بيتزا في التجمع الخامس", "pizza"), ("مشويات في التجمع الخامس", "grills")]:
        _, items = check(ChatSession(app.engine), query, rec)
        assert items and all(i.restaurant.cuisine_id == cuisine for i in items)
    print("KOSHARY SMOKE PASS")

if __name__ == "__main__":
    main()
