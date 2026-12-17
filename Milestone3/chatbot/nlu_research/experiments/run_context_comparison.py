"""Run from repository root. No production writes. Python stdlib only for LLMs."""
import argparse, json, pathlib, sys, time, urllib.request, hashlib, traceback
from dataclasses import replace
ROOT=pathlib.Path(__file__).resolve().parents[4]
RESEARCH=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(RESEARCH))
from evaluation.schema import SCHEMA,validate,ACTIONS
from evaluation.metrics import summarize,differences
from evaluation.sparse_schema import SPARSE_SCHEMA,expand_sparse
from evaluation.context_builder import build_fixture_context
TRANSPORT_SCHEMA=SCHEMA
MODELS={'E1':'qwen3.5:4b','E2':'qwen3:4b','E3':'gemma3:4b'}
PROMPT=(RESEARCH/'prompts/nlu_v1.txt').read_text(encoding='utf-8')
OPTIONS={'temperature':0,'num_ctx':2048,'num_predict':256,'seed':42}
def post(endpoint,body):
    req=urllib.request.Request('http://127.0.0.1:11434/api/'+endpoint,data=json.dumps(body,ensure_ascii=False).encode('utf-8'),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=120) as r:return json.load(r)
def llm(model,case):
    # No expected answers, catalog matches, categories or difficulty sent.
    payload={'model':model,'system':PROMPT,'prompt':json.dumps({'context':build_fixture_context(case['context']),'message':case['text']},ensure_ascii=False),'format':TRANSPORT_SCHEMA,'stream':False,'keep_alive':'10m','options':OPTIONS}
    if model.startswith('qwen'):payload['think']=False
    raw=post('generate',payload)
    return raw.get('response',''),{k:raw.get(k) for k in ('total_duration','load_duration','prompt_eval_count','prompt_eval_duration','eval_count','eval_duration','done_reason')}
def baseline_factory():
    from Milestone3.chatbot.bootstrap import create_application
    from Milestone3.chatbot.state import new_conversation, Memory, PlaceRef, write_memory
    from Milestone3.chatbot.engine import _compared_names
    from Milestone3.contracts import IntentName
    app=create_application('real');engine=app.engine
    catalog=json.loads((RESEARCH/'data/restaurant_catalog.json').read_text(encoding='utf-8'))
    by_title={r['title']:r for r in catalog['restaurants']}
    def place(title):return PlaceRef(by_title[title]['place_id'],title)
    def predict(case):
        c=case['context'];state=new_conversation()
        state=replace(state,current_location_id=c.get('current_location_id'),current_cuisine_id=c.get('current_cuisine_id'),pending_intent=IntentName(c['pending_intent']) if c.get('pending_intent') else None)
        state=write_memory(state,Memory(focus=place(c['focused_restaurant']) if c.get('focused_restaurant') else None,last_results=tuple(place(t) for t in c.get('last_results',[]))))
        message=case['text'];start=time.perf_counter();cues=engine._cues(message);r=engine.understand_query(message,state); elapsed=time.perf_counter()-start
        actions=[k for k in ACTIONS if getattr(cues,k,False)];names=list(_compared_names(message)) if cues.compare and not cues.ordinals else []
        # Compare/explain are separately routed actions, normalized to details for both systems' common representation.
        intent='details' if cues.compare or cues.explain else r.intent.value
        result={'intent':intent,'restaurant_name':None if names else r.restaurant_name,'cuisine_id':r.cuisine_id,'location_id':r.location_id,'top_k':cues.count,'aspects':list(cues.aspects),'reference':'position' if cues.ordinals else 'previous_restaurant' if cues.pronoun else None,'positions':list(cues.ordinals),'actions':actions,'review_filter':cues.review_filter,'comparison_names':names}
        return result,elapsed,{'native_intent':r.intent.value,'native_status':r.status.value,'native_top_k':r.top_k}
    return predict

def main():
    global PROMPT, TRANSPORT_SCHEMA
    ap=argparse.ArgumentParser();ap.add_argument('--systems',nargs='+',choices=list(MODELS),default=['E1']);ap.add_argument('--limit',type=int);ap.add_argument('--run-id',default='e1_v4_dev20');ap.add_argument('--prompt-version', choices=['v3'], default='v3');ap.add_argument('--subset', choices=['all','dev20'], default='all');args=ap.parse_args()
    PROMPT=(RESEARCH/f'prompts/nlu_{args.prompt_version}.txt').read_text(encoding='utf-8')
    TRANSPORT_SCHEMA=SPARSE_SCHEMA if args.prompt_version=='v3' else SCHEMA
    if args.limit is not None and args.limit<1:ap.error('limit must be positive')
    if not args.run_id.replace('-','').replace('_','').isalnum():ap.error('invalid run-id')
    path=RESEARCH/'data/benchmark_v1.json';data=json.loads(path.read_text(encoding='utf-8'));cases=data['cases']
    if args.subset=='dev20':
        ids=json.loads((RESEARCH/'data/dev20_ids.json').read_text(encoding='utf-8'))
        lookup={c['id']:c for c in cases}
        if len(ids)!=20 or len(set(ids))!=20:raise ValueError('invalid dev20 IDs')
        cases=[lookup[i] for i in ids]
    cases=cases[:args.limit]
    if not cases:raise ValueError('empty selection')
    for c in cases:validate(c['expected'])
    out=RESEARCH/'results'/args.run_id;out.mkdir(parents=True,exist_ok=True)
    meta={'dataset_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),'options':OPTIONS,'count':len(cases),'systems':args.systems}
    def save(p,v):
        tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
    meta.update(context_version='v4_fixture',context_builder_sha256=hashlib.sha256((RESEARCH/'evaluation/context_builder.py').read_bytes()).hexdigest(),transport_schema='sparse' if args.prompt_version=='v3' else 'full',schema_sha256=hashlib.sha256(json.dumps(TRANSPORT_SCHEMA,sort_keys=True).encode()).hexdigest(),prompt_version=args.prompt_version,subset=args.subset,case_ids=[c['id'] for c in cases])
    if any(out.glob('*_predictions.jsonl')):raise SystemExit('Existing predictions; choose a fresh run-id')
    save(out/'protocol.json',meta)
    all_metrics={}
    for system in args.systems:
        dest=out/(system+'_predictions.jsonl')
        if dest.exists():raise SystemExit(f'{dest} exists; choose a fresh --run-id (no overwrite)')
        if system=='E0':
            try:predict=baseline_factory()
            except Exception as exc:print('E0 setup failed:',repr(exc),flush=True);raise
        else:
            model=MODELS[system]
            # Cold/warm-up recorded separately, outside scored cases.
            try:
                t=time.perf_counter();raw,stats=llm(model,{'context':{},'text':'Hello there'});save(out/(system+'_warmup.json'),{'seconds':time.perf_counter()-t,'raw':raw,'stats':stats})
            except Exception as exc:raise SystemExit(f'{system} warmup failed: {exc!r}')
        rows=[]
        try:
            with dest.open('x',encoding='utf-8') as f:
                for c in cases:
                    t=time.perf_counter();raw=None;pred=None;stats={};err=None;sec=None
                    try:
                        if system=='E0':raw,sec,stats=predict(c);pred=validate(raw)
                        else:raw,stats=llm(model,c);sec=time.perf_counter()-t;pred=(expand_sparse if args.prompt_version=='v3' else validate)(json.loads(raw))
                    except Exception as exc:err=repr(exc);sec=sec if sec is not None else time.perf_counter()-t
                    row={**c,'sent_context':build_fixture_context(c['context']),'prediction':pred,'raw':raw,'seconds':sec,'runtime':stats,'error':err,'differences':differences(c['expected'],pred)};rows.append(row);f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
                    print(f'{system} {len(rows)}/{len(cases)} {c["id"]} {sec:.2f}s '+('OK' if not row['differences'] else ','.join(row['differences'])),flush=True)
        finally:
            if system!='E0':
                try:post('generate',{'model':model,'keep_alive':0})
                except Exception as exc:print('Unload warning:',exc)
        report=summarize(rows);report['by_context']={g:summarize([r for r in rows if bool(r['context'])==present]) for g,present in [('with_context',True),('without_context',False)] if any(bool(r['context'])==present for r in rows)};report['by_language']={g:summarize([r for r in rows if r['language']==g]) for g in sorted({r['language'] for r in rows})};report['by_category']={g:summarize([r for r in rows if r['category']==g]) for g in sorted({r['category'] for r in rows})};save(out/(system+'_metrics.json'),report);all_metrics[system]=report;save(out/'comparison.json',all_metrics)
        print(system,'intent',report['intent_accuracy'],'exact',report['strict_exact_match'],'p95',report['latency_seconds']['p95'],flush=True)
if __name__=='__main__':main()
