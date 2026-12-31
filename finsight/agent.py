"""Bounded financial tool supervisor; Python and LangGraph runtimes share state transitions."""
import json,time,uuid
from dataclasses import dataclass, asdict
from datetime import date
from .engine import Engine, verify_report
from .store import MissingEvidence, Store
from .corpus import Corpus
from .llm import OllamaClient,ToolPlanner

OBJECTIVES=("overview","earnings","compare","revisions","reconcile","scenario","model","research","forecast","dcf","audit")
@dataclass(frozen=True)
class Request:
    tickers: tuple[str,...]
    year:int=2024
    as_of:str="2025-02-07"
    objective:str="earnings"
    question:str=""
    revenue_change:float=-10
    expense_change:float=5
    marginal_tax:float=25
    capex_change:float=0
    depreciation_pct:float=60
    working_capital_pct:float=10
    forecast_years:int=5
    forecast_growth:float=8
    forecast_expenses:float=6
    forecast_capex:float=5
    wacc:float=10
    terminal_growth:float=3
    def validate(self,store):
        date.fromisoformat(self.as_of)
        if self.objective not in OBJECTIVES: raise ValueError("Unknown objective")
        if not 1<=len(self.tickers)<=5 or len(set(self.tickers))!=len(self.tickers): raise ValueError("Choose one to five distinct tickers")
        if any(t not in store.tickers for t in self.tickers): raise ValueError(f"Unknown ticker; available: {', '.join(store.tickers)}")
        if not 2000<=self.year<=2100: raise ValueError("Invalid fiscal year")
        if self.objective=="compare" and len(self.tickers)<2: raise ValueError("Choose at least two companies for comparison")
        if not (-100<=self.revenue_change<=100 and -100<=self.expense_change<=100 and 0<=self.marginal_tax<=100 and -100<=self.capex_change<=100 and 0<=self.depreciation_pct<=200 and 0<=self.working_capital_pct<=100): raise ValueError("Scenario assumptions out of range")
        if not (1<=self.forecast_years<=5 and -100<self.forecast_growth<=100 and -100<self.forecast_expenses<=100 and -100<self.forecast_capex<=100 and 0<self.wacc<=100 and -20<=self.terminal_growth<self.wacc):raise ValueError("Forecast assumptions out of range")
        if len(self.question)>2000: raise ValueError("Question too long")

class OllamaPlanner(ToolPlanner):
    def __init__(self,model="qwen2.5:7b",endpoint="http://127.0.0.1:11434"):
        super().__init__(OllamaClient(model,endpoint))

class Agent:
    def __init__(self,store=None,planner=None,corpus=None):
        self.store=store or Store();self.planner=planner;self.corpus=corpus or Corpus()
    def start(self,request):
        request.validate(self.store)
        primary={"overview":"profile","compare":"profile","earnings":"earnings","revisions":"revisions","reconcile":"reconcile","scenario":"scenario","model":"model","research":"profile","forecast":"forecast","dcf":"dcf","audit":"audit"}[request.objective]
        queue=[f"{primary}:{t}" for t in request.tickers]
        if request.objective=='research':
            queue += [f"disclosures:{t}" for t in request.tickers]
        label=getattr(self.planner,'label','ollama') if self.planner else 'deterministic'
        return {"queue":queue,"seen":[],"results":[],"trace":[],"warnings":[],"mode":label,"chosen":"", "done":False,"step":0,"planner_failures":0,"planner_calls":0}
    def plan(self,s,request):
        if s['step']>=20:return {'done':True}
        queue=s['queue'];seen=s['seen'];results=s['results'];optional=[]
        if self.planner and results:
            for t in request.tickers:
                if any(r.get("ticker")==t for r in results):
                    optional += [f"{tool}:{t}" for tool in ("profile","earnings","reconcile","revisions","disclosures")
                                 if f"{tool}:{t}" not in seen and f"{tool}:{t}" not in queue]
            optional=optional[:6]
        if not queue and not optional:return {'done':True}
        choices=queue+optional+(["finish"] if not queue else [])
        chosen=queue[0] if queue else "finish"
        warning=[];calls=0;fail=0
        if self.planner:
            calls=1
            try:
                chosen=self.planner.choose(request,choices.copy(),results)
                if chosen not in choices:raise ValueError("Invalid selection")
            except (ValueError,TypeError,KeyError,OSError,RuntimeError) as e:
                warning=[f"Planner failed at step {s['step']+1}; deterministic fallback: {type(e).__name__}"]
                fail=1;chosen=queue[0] if queue else "finish"
        return {"chosen":chosen,"done":chosen=="finish","warnings":s['warnings']+warning,
                "planner_calls":s["planner_calls"]+calls,"planner_failures":s["planner_failures"]+fail,
                "mode":s["mode"]+"_with_fallback" if fail and not s["mode"].endswith("_with_fallback") else s["mode"]}
    def execute(self,s,request):
        started=time.perf_counter();engine=Engine(self.store,request.as_of)
        chosen=s['chosen'];queue=[x for x in s['queue'] if x!=chosen];seen=s['seen']+[chosen]
        tool,ticker=chosen.split(":",1)
        try:
            if tool in ("forecast","dcf","audit"):
                from .analytics import forecast,filing_audit
                result=filing_audit(engine,ticker,request.year) if tool=="audit" else forecast(engine,ticker,request.year,request.forecast_years,request.forecast_growth,request.forecast_expenses,request.marginal_tax,request.forecast_capex,request.depreciation_pct,request.working_capital_pct,request.wacc,request.terminal_growth,tool=="dcf")
            elif tool=="notes":
                related=[r for r in s['results'] if r.get("ticker")==ticker and r.get("tool")=="earnings"]
                topics=related[-1].get("topics",[]) if related else []
                result={"ticker":ticker,"year":request.year,"notes":self.store.lookup_notes(ticker,request.as_of,topics,request.year),"caveat":"Management's explanations are contextual, not independently established causal conclusions."}
                if not result['notes']:result["gaps"]=["No matching disclosure summary in snapshot"]
            elif tool=="disclosures":
                query=request.question or "financial results operating cash flow capital spending risk factors revenue costs"
                docs=self.corpus.search(ticker,request.year,request.as_of,query)
                result={"ticker":ticker,"year":request.year,"documents":docs,"gaps":[] if docs else ["No matching cached filing chunks. Run the corpus importer first."],"caveat":"Retrieved filing passages are context, not verified causal explanations."}
            elif tool=="scenario": result=engine.scenario(ticker,request.year,request.revenue_change,request.expense_change,request.marginal_tax)
            elif tool=="model": result=engine.model(ticker,request.year,request.revenue_change,request.expense_change,request.marginal_tax,request.capex_change,request.depreciation_pct,request.working_capital_pct)
            else: result=getattr(engine,tool)(ticker,request.year)
        except MissingEvidence as e: result={"ticker":ticker,"year":request.year,"claims":[],"gaps":[str(e)]}
        result["tool"]=tool
        follow=f"notes:{ticker}"
        if tool=="earnings" and result.get("flags"):
            if follow not in seen and follow not in queue:queue.append(follow)
            if self.corpus.chunks and f'disclosures:{ticker}' not in seen and f'disclosures:{ticker}' not in queue:queue.append(f'disclosures:{ticker}')
        trace=s['trace']+[{"step":s['step']+1,"action":chosen,"status":"partial" if result.get("gaps") else "completed","remaining":queue.copy(),"duration_ms":round(1000*(time.perf_counter()-started),3)}]
        return {"queue":queue,"seen":seen,"results":s["results"]+[result],"trace":trace,"step":s["step"]+1}
    def finalize(self,s,request,runtime,started):
        results=s['results']; warnings=s['warnings'].copy()
        if s['queue']:warnings.append("Research step budget exhausted")
        verification=verify_report(results,self.store,request.as_of);ledger={}
        for r in results:
            for c in r.get('claims',[]):
                for id in c['evidence']:ledger[id]=self.store.by_id[id].public()
            for ch in r.get('changes',[]):
                for side in ('previous','later'):ledger[ch[side]['id']]=ch[side]
            for n in r.get('notes',[]):
                if n['filed']>request.as_of or n not in self.store.lookup_notes(n['ticker'],request.as_of,[],request.year):
                    verification["passed"]=False;verification["failures"].append("Unknown or future disclosure summary")
                else:ledger[n['id']]=n
            for d in r.get('documents',[]):
                if d['filed']>request.as_of or d['fiscal_year']!=request.year or d['ticker']!=r['ticker'] or self.corpus.by_id.get(d['id'])!=d:
                    verification['passed']=False;verification['failures'].append("Unknown, mismatched or future filing passage")
                else:ledger[d['id']]=d
        if not verification['passed']:warnings.append("Verification failed. Research results withheld.")
        partial=any(r.get('gaps') or (r.get('tool') in ('revisions','audit') and not r.get('comparable_metrics')) for r in results)
        return {"request":asdict(request),"mode":s['mode'],"runtime":runtime,"run_id":str(uuid.uuid4()),
                "status":("incomplete" if not verification['passed'] or s['queue'] else "verified_partial" if partial else "verified"),
                "results":results if verification['passed'] else [],"evidence":ledger if verification['passed'] else {},
                "trace":s['trace'],"verification":verification,"warnings":warnings,
                "observability":{"planner_calls":s['planner_calls'],"planner_failures":s['planner_failures'],"tool_calls":len(s['trace']),"duration_ms":round(1000*(time.perf_counter()-started),3)},
                "disclaimer":"Historical analytical research only; not a buy/sell recommendation. Check original filings and coverage."}
    def run(self,request,runtime="python"):
        started=time.perf_counter();state=self.start(request)
        if runtime=="langgraph":
            from .graph import run_graph
            state=run_graph(self,request,state)
        elif runtime=="python":
            while True:
                state.update(self.plan(state,request))
                if state['done']:break
                state.update(self.execute(state,request))
        else:raise ValueError("Unknown agent runtime")
        return self.finalize(state,request,runtime,started)
