"""Paired development task evaluation using real engine, no writes to database."""
import argparse,json,sys,time,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from Milestone3.chatbot.bootstrap import create_application
from Milestone3.chatbot.engine import ChatSession
from Milestone3.chatbot.state import read_memory
from Milestone3.chatbot.nlu.semantic_repair_e4b import SemanticRepair,request,MODEL,OPTIONS,PROMPT,schema

# Development only: known failures + contrasting formulations. Not held-out.
CASES=[
 ("D01","Other chicken restaurants","more"),
 ("D02","Something other than chicken","exclude"),
 ("D03","Show me other options","more"),
 ("D04","Any other places?","more"),
 ("D05","Any cuisine is fine","any"),
 ("D06","Different chicken places","more"),
 ("D07","Anything apart from chicken","exclude"),
 ("D08","عايز حاجة غير الفراخ","exclude"),
 ("D09","Give me more chicken restaurants","more"),
 ("D10","عايز برجر في الرحاب","change"),
 ("D11","هات رقم التاني","details"),
 ("D12","Something besides chicken","exclude"),
]

def run(mode,out):
    app=create_application("real"); parser=SemanticRepair(app.engine.catalog) if mode=="E4b" else None
    if parser:
        t=time.perf_counter()
        warm=request({"model":MODEL,"system":PROMPT,"prompt":"{\"message\":\"hello\"}","format":{"type":"object","properties":{"operation":{"type":"string","enum":["keep"]}},"required":["operation"]},"options":OPTIONS,"stream":False,"think":False,"keep_alive":"10m"})
        (out/"warmup.json").write_text(json.dumps({"seconds":time.perf_counter()-t,"response":warm},ensure_ascii=False,indent=2),encoding="utf-8")
        app.engine.semantic_parser=parser
    rows=[]
    with (out/(mode+"_predictions.jsonl")).open("x",encoding="utf-8") as f:
        for ident,message,goal in CASES:
            session=ChatSession(app.engine);first=session.send("عايز فراخ في الرحاب")
            before=read_memory(session.state); old={p.place_id for p in before.last_results}
            if first.kind.value!="recommendations" or not old:raise RuntimeError("setup recommendation failed")
            mark=len(parser.events) if parser else 0
            t=time.perf_counter();res=session.send(message);seconds=time.perf_counter()-t
            after=read_memory(session.state);state=session.state
            kind=res.kind.value
            # Read actual returned recommendations rather than stale last_results.
            items=getattr(res.response.recommendations,"items",()) or ()
            places=[{"id":i.restaurant.place_id,"cuisine":i.restaurant.cuisine_id,"location":i.restaurant.location_id} for i in items]
            loc=state.current_location_id; cuisine=state.current_cuisine_id
            no_repeat=not (old & {p["id"] for p in places})
            grounded=all(p["location"]=="al_rehab" for p in places)
            if goal=="more": ok=loc=="al_rehab" and cuisine=="chicken" and ((kind=="recommendations" and bool(places) and no_repeat and grounded and all(p["cuisine"]=="chicken" for p in places)) or (kind=="no_more" and not places))
            elif goal=="exclude":ok=loc=="al_rehab" and cuisine is None and "chicken" in after.avoid and kind=="recommendations" and bool(places) and grounded and all(p["cuisine"]!="chicken" for p in places)
            elif goal=="any":ok=loc=="al_rehab" and cuisine is None and kind=="recommendations" and bool(places) and grounded
            elif goal=="change":ok=loc=="al_rehab" and cuisine=="burgers" and kind=="recommendations" and bool(places) and grounded and all(p["cuisine"]=="burgers" for p in places)
            else:ok=kind=="details" and len(before.last_results)>=2 and after.focus==before.last_results[1] and "phone" in res.facts.aspects
            ev=parser.events[mark:] if parser else []
            row={"id":ident,"message":message,"goal":goal,"pass":ok,"kind":kind,"location":loc,"cuisine":cuisine,"avoid":list(after.avoid),"results":places,"seconds":seconds,"events":ev,"reply":res.response.message};rows.append(row);f.write(json.dumps(row,ensure_ascii=False)+"\n");f.flush()
            print(mode,ident,"PASS" if ok else "FAIL",f"{seconds:.2f}s",kind,ev[-1]["decision"] if ev else "rules",flush=True)
    times=sorted(r["seconds"] for r in rows); calls=sum(e["invoked"] for r in rows for e in r["events"])
    summary={"n":len(rows),"passed":sum(r["pass"] for r in rows),"task_success":sum(r["pass"] for r in rows)/len(rows),"llm_calls":calls,"invocation_rate":calls/len(rows),"p95_seconds":times[math.ceil(.95*len(times))-1],"mean_seconds":statistics.mean(times),"fallbacks":sum(e["decision"].endswith("fallback") for r in rows for e in r["events"])}
    print(mode,json.dumps(summary),flush=True);return summary

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run-id",required=True);args=ap.parse_args()
    if not args.run_id.replace("_","").replace("-","").isalnum():ap.error("invalid run id")
    out=Path(__file__).resolve().parents[1]/"results"/args.run_id;out.mkdir(parents=True,exist_ok=False)
    (out/"protocol.json").write_text(json.dumps({"model":MODEL,"options":OPTIONS,"cases":CASES,"prompt":PROMPT,"scope":"E4b development modifiers; final turn only; warmup excluded; single-candidate binding and deterministic exclusion"},ensure_ascii=False,indent=2),encoding="utf-8")
    results={}
    try:
        for mode in ("E02","E4b"):
            results[mode]=run(mode,out)
            (out/"comparison.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    finally:
        try:request({"model":MODEL,"keep_alive":0})
        except Exception:pass
if __name__=="__main__":main()
