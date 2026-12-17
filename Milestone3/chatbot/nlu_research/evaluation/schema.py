"""Shared output schema for the exploratory benchmark (not production contracts)."""
INTENTS = ['recommend','details','reviews','locations','cuisines','search','unknown']
CUISINES = 'asian breakfast burgers cafe chicken desserts egyptian fast_food grills healthy international italian levantine middle_eastern pizza sandwiches seafood shawarma sushi_japanese'.split()
LOCATIONS = ['first_settlement','fifth_settlement','al_rehab']
ASPECTS = 'address map phone hours website menu price rating general'.split()
ACTIONS = 'compare explain more any_cuisine reset greeting thanks help'.split()
def enum(values): return {'enum': values}
def arr(values): return {'type':'array','items':enum(values),'uniqueItems':True}
FIELDS = {'intent':enum(INTENTS),'restaurant_name':{'type':['string','null']},'cuisine_id':enum(CUISINES+[None]),'location_id':enum(LOCATIONS+[None]),'top_k':{'type':['integer','null'],'minimum':1,'maximum':10},'aspects':arr(ASPECTS),'reference':enum(['previous_restaurant','position',None]),'positions':{'type':'array','items':{'type':'integer','minimum':-1,'maximum':100}},'actions':arr(ACTIONS),'review_filter':enum(['positive','negative',None]),'comparison_names':{'type':'array','items':{'type':'string'}}}
SCHEMA={'type':'object','properties':FIELDS,'required':list(FIELDS),'additionalProperties':False}
def validate(x):
    if not isinstance(x,dict) or set(x)!=set(FIELDS): raise ValueError('wrong keys')
    for k,s in FIELDS.items():
        v=x[k]
        if 'enum' in s and v not in s['enum']: raise ValueError(k)
        if s.get('type')==['string','null'] and v is not None and (not isinstance(v,str) or not v.strip()): raise ValueError(k)
        if k=='top_k' and v is not None and (type(v)!=int or not 1<=v<=10): raise ValueError(k)
        if s.get('type')=='array':
            if not isinstance(v,list): raise ValueError(k)
            for item in v:
                i=s['items']
                if 'enum' in i and item not in i['enum']: raise ValueError(k)
                if i.get('type')=='integer' and (type(item)!=int or item==0 or not -1<=item<=100): raise ValueError(k)
                if i.get('type')=='string' and (not isinstance(item,str) or not item.strip()): raise ValueError(k)
            if len(set(v))!=len(v): raise ValueError(k+' duplicates')
    if bool(x['positions']) != (x['reference']=='position'): raise ValueError('inconsistent positions/reference')
    return x
