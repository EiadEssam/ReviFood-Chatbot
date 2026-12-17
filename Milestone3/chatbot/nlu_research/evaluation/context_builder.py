"""Research-only context projection. No gold labels or database access."""
from copy import deepcopy


def build_fixture_context(context):
    """Project existing benchmark state; summaries are reconstructed, not history."""
    c = deepcopy(context)
    if not c:
        return {}
    if c.get('last_results'):
        c['last_results'] = [dict(position=i, title=title) for i, title in enumerate(c['last_results'], 1)]
        c['previous_assistant_act'] = 'displayed_numbered_restaurant_results'
    if c.get('focused_restaurant'):
        c['previous_assistant_act'] = 'discussed_focused_restaurant'
    if c.get('pending_intent') == 'recommend':
        missing = [k for k in ('cuisine_id', 'location_id') if not c.get('current_'+k)]
        if len(missing) == 1:
            c['pending_slot'] = missing[0]
            c['previous_assistant_act'] = 'asked_for_'+missing[0]
    return c


def _value(x):
    return getattr(x, 'value', x)


def build_live_context(state, memory):
    """Prototype for Ali's state/memory; not wired into production.

    Keep IDs on the resolver side; preserve the complete ordered active list.
    Pending slot is provisional, inferred only from the latest recorded NLU.
    """
    c = {}
    for key in ('current_location_id','current_cuisine_id','pending_intent'):
        v = _value(getattr(state,key,None))
        if v is not None:
            c[key] = v
    if memory.focus:
        c['focused_restaurant'] = memory.focus.title
    for key in ('last_results','candidates'):
        places = getattr(memory,key,())
        if places:
            c[key] = [dict(position=i,title=p.title) for i,p in enumerate(places,1)]
    for key in ('aspects','review_filter','act','avoid','any_cuisine'):
        v = getattr(memory,key,None)
        if v:
            c[key] = list(v) if isinstance(v,tuple) else v
    history = state.history
    if history:
        c['recent_dialogue'] = [dict(role=_value(t.role),text=t.message[:350]) for t in history[-2:]]
        if c.get('pending_intent') == 'recommend' and len(history)>=2:
            last = history[-2]
            nlu = getattr(last,'nlu',None)
            fields = getattr(nlu,'missing_fields',())
            if _value(last.role)=='user' and _value(history[-1].role)=='assistant' and fields and fields[0] in ('location_id','cuisine_id'):
                c['pending_slot'] = fields[0]
    return c
