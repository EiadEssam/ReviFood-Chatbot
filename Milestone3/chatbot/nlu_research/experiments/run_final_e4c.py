"""Frozen paired evaluation. Scores observable structured behavior, not prose quality."""
import argparse, collections, hashlib, json, math, statistics, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]; sys.path.insert(0,str(ROOT))
RESEARCH=Path(__file__).resolve().parents[1]
from Milestone3.chatbot.bootstrap import create_application
from Milestone3.chatbot.engine import ChatSession
from Milestone3.chatbot.state import read_memory
from Milestone3.chatbot.nlu.semantic_repair_e4b import SemanticRepair as E4b, request, MODEL, OPTIONS, PROMPT
from Milestone3.chatbot.nlu.semantic_repair_e4c import SemanticRepair as E4c

def check(e,res,before,after,state,old_state,service):
    errors=[]
    def require(ok,label):
        if not ok: errors.append(label)
    kinds=e['kind'] if isinstance(e['kind'],list) else [e['kind']]
    kind=res.kind.value
    require(kind in kinds,'kind')
    for key,actual in [('location',state.current_location_id),('cuisine',state.current_cuisine_id)]:
        if key in e:require(actual==e[key],key)
    items=getattr(res.response.recommendations,'items',()) or ()
    places=[i.restaurant for i in items]; ids={p.place_id for p in places}
    listed=before.candidates or before.last_results
    def target(n):return listed[n-1 if n>0 else n].place_id if listed and -len(listed)<=n<=len(listed) and n!=0 else None
    if kind=='recommendations':
        require(bool(places),'empty_recommendations');require(len(ids)==len(places),'duplicate_ids')
        if 'location' in e:require(all(p.location_id==e['location'] for p in places),'result_location')
        if e.get('cuisine'):require(all(p.cuisine_id==e['cuisine'] for p in places),'result_cuisine')
        if 'count' in e:
            available=service.recommend_restaurants(e['location'],e['cuisine'],e['count'])
            require(len(places)==min(e['count'],len(available.items)) and bool(available.items),'count')
    if e.get('more'):
        prior=set(before.shown_ids) | {p.place_id for p in before.last_results}
        require(not ids & prior,'repeated_results')
        if kind=='no_more':
            # Query enough to establish whether any unseen match remains, not stale memory.
            available=service.recommend_restaurants(e['location'],e['cuisine'],min(len(prior)+1,100))
            require(available.status.value=='success' and not ({i.restaurant.place_id for i in available.items}-prior),'premature_no_more')
    if 'exclude' in e:
        require(set(e['exclude'])<=set(after.avoid),'excluded_state');require(bool(places) and all(p.cuisine_id not in e['exclude'] for p in places),'excluded_results')
    if 'position' in e:
        expected=target(e['position']);require(expected is not None and after.focus is not None and after.focus.place_id==expected,'reference')
        require(res.facts.restaurant is not None and res.facts.restaurant.place_id==expected,'returned_restaurant')
    if e.get('same_focus'):
        require(before.focus is not None and after.focus==before.focus and res.facts.restaurant is not None and res.facts.restaurant.place_id==before.focus.place_id,'focus')
    if 'aspect' in e:require(e['aspect'] in res.facts.aspects,'aspect')
    if 'review_filter' in e:require(res.facts.review_filter==e['review_filter'],'review_filter')
    if 'positions' in e:
        expected={target(n) for n in e['positions']};actual={p.place_id for p in res.facts.restaurants}
        require(None not in expected and actual==expected,'comparison_members')
    if 'candidate_brand' in e:
        # Match known Arabic spelling for Burger King, and English brand titles.
        aliases=[e['candidate_brand'].casefold()]+({'Burger King':['برجر كنج','برجر كينج'],'KFC':['كنتاكي'],'Pizza Hut':['بيتزا هت']}.get(e['candidate_brand'],[]))
        require(len(after.candidates)>=2 and all(any(a in p.title.casefold() for a in aliases) for p in after.candidates),'candidate_brand')
    if e.get('cleared'):require(not after.focus and not after.last_results and not after.candidates and not after.avoid and state.pending_intent is None,'reset_memory')
    return errors,[{'id':p.place_id,'location':p.location_id,'cuisine':p.cuisine_id} for p in places]

def stats(rows):
    times=[t['seconds'] for r in rows for t in r['turns']]; events=[e for r in rows for t in r['turns'] for e in t['events']]; calls=sum(bool(e.get('invoked')) for e in events)
    return dict(n=len(rows),passed=sum(r['pass'] for r in rows),task_success=sum(r['pass'] for r in rows)/len(rows),turns=len(times),turn_success=sum(not t['errors'] for r in rows for t in r['turns'])/len(times),llm_calls=calls,invocation_rate=calls/len(times),p95_seconds=sorted(times)[math.ceil(.95*len(times))-1],mean_seconds=statistics.mean(times),fallbacks=sum(str(e.get('decision','')).endswith('fallback') for e in events))

def run(mode,cases,out,offline=False):
    app=create_application('real')
    def unavailable(*args, **kwargs): raise OSError('simulated Ollama outage')
    parser=(E4b if mode=='E4b' else E4c)(app.engine.catalog, **({'transport':unavailable} if offline else {}))
    app.engine.semantic_parser=parser
    if not offline:
        t=time.perf_counter(); warm=request({'model':MODEL,'system':PROMPT,'prompt':'{"message":"hello"}','format':{'type':'object','properties':{'operation':{'type':'string','enum':['keep']}},'required':['operation']},'options':OPTIONS,'stream':False,'think':False,'keep_alive':'10m'})
        (out/(mode+'_warmup.json')).write_text(json.dumps({'seconds':time.perf_counter()-t,'response':warm},ensure_ascii=False,indent=2),encoding='utf8');app.engine.semantic_parser=parser
    rows=[]
    with (out/(mode+'_predictions.jsonl')).open('x',encoding='utf8') as f:
        for c in cases:
            session=ChatSession(app.engine); turns=[]
            for turn in c['turns']:
                before=read_memory(session.state);old_state=session.state;mark=len(parser.events) if parser else 0
                start=time.perf_counter(); res=session.send(turn['message']);elapsed=time.perf_counter()-start;after=read_memory(session.state)
                errors,places=check(turn['expect'],res,before,after,session.state,old_state,app.engine._service)
                turns.append(dict(message=turn['message'],expected=turn['expect'],kind=res.kind.value,errors=errors,seconds=elapsed,events=parser.events[mark:] if parser else [],reply=res.response.message,location=session.state.current_location_id,cuisine=session.state.current_cuisine_id,focus=after.focus.place_id if after.focus else None,candidates=[p.place_id for p in after.candidates],last_results=[p.place_id for p in after.last_results],avoid=list(after.avoid),results=places,aspects=list(res.facts.aspects),review_filter=res.facts.review_filter))
            row=dict(id=c['id'],category=c['category'],language=c['language'],turns=turns,**{'pass':all(not t['errors'] for t in turns)}); rows.append(row);f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
            print(mode,c['id'],'PASS' if row['pass'] else 'FAIL',','.join(e for t in turns for e in t['errors']),flush=True)
    result=stats(rows);result['categories']={k:stats([r for r in rows if r['category']==k]) for k in sorted({r['category'] for r in rows})};result['languages']={k:stats([r for r in rows if r['language']==k]) for k in sorted({r['language'] for r in rows})};print(mode,json.dumps({k:v for k,v in result.items() if k not in ('categories','languages')}),flush=True);return rows,result

def outage_smoke(out):
    """Inject a failing transport; do not stop the user's Ollama service."""
    app=create_application('real')
    def unavailable(*args, **kwargs):raise OSError('simulated Ollama outage')
    parser=E4c(app.engine.catalog,transport=unavailable);app.engine.semantic_parser=parser
    session=ChatSession(app.engine)
    first=session.send('Recommend pizza in Rehab')
    before=read_memory(session.state)
    mark=len(parser.events)
    second=session.send('Could we skip pizza for now?')
    after=read_memory(session.state);events=parser.events[mark:]
    third=session.send('عايز برجر في الرحاب')
    checks={'initial_recommendation':first.kind.value=='recommendations','transport_attempted':any(e.get('invoked') for e in events),'safe_clarification':second.kind.value=='not_understood','results_preserved':before.last_results==after.last_results,'next_request_works':third.kind.value=='recommendations' and session.state.current_cuisine_id=='burgers'}
    report={'checks':checks,'passed':all(checks.values()),'events':events,'replies':[first.response.message,second.response.message,third.response.message]}
    (out/'simulated_outage.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('SIMULATED OUTAGE', 'PASS' if report['passed'] else 'FAIL',checks,flush=True)
    return report

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True);ap.add_argument('--offline',action='store_true',help='Simulate Ollama outage on fresh smoke suite only');args=ap.parse_args()
    if not args.run_id.replace('_','').replace('-','').isalnum():ap.error('invalid run ID')
    out=RESEARCH/'results'/args.run_id
    files=json.loads((RESEARCH/'data/e4b_frozen_hashes.json').read_text(encoding='utf8'))
    hashes={name:hashlib.sha256((RESEARCH.parent/name).read_bytes()).hexdigest() for name in files}
    if hashes!=files:raise RuntimeError('Frozen E4b files differ; restore E4b checkpoint before comparison')
    hashes['nlu/semantic_repair_e4c.py']=hashlib.sha256((RESEARCH.parent/'nlu/semantic_repair_e4c.py').read_bytes()).hexdigest()
    db=ROOT/'Milestone3/recommendation/data/revifood.db'
    suites={'fresh_smoke':'e4c_fresh20.json'} if args.offline else {'regression':'e4b_holdout100.json','fresh_smoke':'e4c_fresh20.json'}
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(code_sha256=hashes,db_sha256=hashlib.sha256(db.read_bytes()).hexdigest() if db.is_file() else None,model=MODEL,options=OPTIONS,offline=args.offline,scope='regression = exposed development data; fresh smoke = new AI-authored cases, not human-independent',dataset_sha256={k:hashlib.sha256((RESEARCH/'data'/v).read_bytes()).hexdigest() for k,v in suites.items()})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
    reports={}
    try:
        for name,filename in suites.items():
            target=out/name;target.mkdir();cases=json.loads((RESEARCH/'data'/filename).read_text(encoding='utf8'))
            print('SUITE',name,flush=True)
            a,sa=run('E4b',cases,target,args.offline);b,sb=run('E4c',cases,target,args.offline)
            report={'E4b':sa,'E4c':sb,'improvements':[x['id'] for x,y in zip(b,a) if x['pass'] and not y['pass']],'regressions':[x['id'] for x,y in zip(b,a) if not x['pass'] and y['pass']]}
            reports[name]=report
            (target/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(name,'IMPROVEMENTS',report['improvements'],'REGRESSIONS',report['regressions'],flush=True)
        reports['simulated_outage']=outage_smoke(out)
        (out/'comparison.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf8')
    finally:
        if not args.offline:
            try:request({'model':MODEL,'keep_alive':0})
            except Exception:pass
if __name__=='__main__':main()
