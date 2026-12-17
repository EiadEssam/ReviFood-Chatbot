import math, statistics, unicodedata
from collections import Counter
from .schema import FIELDS, INTENTS

def normal(s):
    if not isinstance(s,str): return s
    s=unicodedata.normalize('NFKC',s).casefold().translate(str.maketrans('أإآى','اااي'))
    return ''.join(c for c in s if c.isalnum())
def canonical(k,v):
    if k=='restaurant_name': return normal(v)
    if k=='comparison_names': return [normal(a) for a in v]
    if k in ('aspects','actions'): return sorted(v)
    return v
def differences(g,p):
    if p is None: return list(FIELDS)
    return [k for k in FIELDS if canonical(k,g[k])!=canonical(k,p[k])]
def entities(x):
    if x is None:return set()
    return {(k,canonical(k,x[k])) for k in ('restaurant_name','location_id','cuisine_id','top_k') if x[k] is not None} | {('comparison_name',normal(n)) for n in x['comparison_names']}
def ratio(a,b):return a/b if b else 0.0
def summarize(rows):
    n=len(rows); correct=Counter(); support=Counter(); pred=Counter(); tp=fp=fn=0; times=[]; cm={k:Counter() for k in INTENTS}
    for row in rows:
        g=row['expected'];p=row['prediction']; d=differences(g,p); support[g['intent']]+=1
        pred[p['intent'] if p else 'INVALID']+=1;cm[g['intent']][p['intent'] if p else 'INVALID']+=1
        for k in FIELDS:correct[k]+=k not in d
        correct['exact']+=not d;correct['valid']+=p is not None
        if p and p['intent']==g['intent']:correct['intent:'+g['intent']]+=1
        a,b=entities(g),entities(p);tp+=len(a&b);fp+=len(b-a);fn+=len(a-b)
        if row.get('seconds') is not None:times.append(row['seconds'])
    times.sort(); fs=[ratio(2*correct['intent:'+k],support[k]+pred[k]) for k in INTENTS if support[k]]
    relevant=lambda keys: [r for r in rows if any(r['expected'][k] not in (None,[], '') for k in keys)]
    def subset(keys):
        rr=relevant(keys);return {'n':len(rr),'accuracy':ratio(sum(not any(k in differences(r['expected'],r['prediction']) for k in keys) for r in rr),len(rr))}
    return {'n':n,'intent_accuracy':ratio(correct['intent'],n),'intent_macro_f1':statistics.mean(fs) if fs else 0,'strict_exact_match':ratio(correct['exact'],n),'valid_output_rate':ratio(correct['valid'],n),'field_accuracy':{k:ratio(correct[k],n) for k in FIELDS},'entity_precision':ratio(tp,tp+fp),'entity_recall':ratio(tp,tp+fn),'entity_f1':ratio(2*tp,2*tp+fp+fn),'aspect_requested':subset(['aspects']),'reference_requested':subset(['reference','positions']),'confusion_matrix':{k:dict(v) for k,v in cm.items()},'latency_seconds':{'n':len(times),'mean':statistics.mean(times) if times else None,'p50':statistics.median(times) if times else None,'p95':times[math.ceil(.95*len(times))-1] if times else None,'within_3s':ratio(sum(t<=3 for t in times),len(times))}}
