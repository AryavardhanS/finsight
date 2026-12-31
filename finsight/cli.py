import argparse, json
from pathlib import Path
from .agent import Agent,Request,OllamaPlanner,OBJECTIVES
from .store import Store,DATA
from .llm import ToolPlanner,LlamaCppClient
from .corpus import Corpus,load_chunks
from .retrieval import OllamaEmbeddings,MiniLMEmbeddings

def markdown(report):
    q=report['request']
    out=[f"# FinSight — {q['objective'].title()} research",f"FY{q['year']} | Filing date cutoff {q['as_of']} | {report['mode']} | {report['status']}","",f"Verified numerical claims: {report['verification']['verified_claims']}",""]
    for r in report['results']:
        out.extend([f"## {r['ticker']} · {r['tool']}",""])
        if r.get('claims'):
            out+=["| Metric | Value | Unit | Evidence |","|---|---:|---|---|"]
            for c in r['claims']:
                out.append(f"| {c['label']} | {c['value']} | {c['unit']} | "+", ".join(f"[{i}](#{i.lower()})" for i in c['evidence'])+" |")
        for f in r.get('flags',[]): out.append("- Screening flag: "+f)
        for d in r.get('documents',[]): out.append(f"- Filing excerpt [{d['id']}]({d['source']}), {d['section']}: {d['text'][:300]}…")
        for n in r.get('notes',[]): out.append(f"- Management disclosure: {n['summary']} [{n['id']}]({n['source']})")
        for ch in r.get('changes',[]): out.append(f"- Revision candidate {ch['metric']}: {ch['previous']['value']} → {ch['later']['value']} USDm ({ch['previous']['id']} → {ch['later']['id']})")
        if 'comparable_metrics' in r: out.append(f"Comparable metrics: {r['comparable_metrics']}; unavailable: {', '.join(r['unavailable']) or 'none'}")
        if r.get('assumptions'): out.append("Assumptions: "+json.dumps(r['assumptions']))
        if r.get('checks'): out.append("Reconciliation: "+json.dumps(r['checks']))
        for g in r.get('gaps',[]): out.append("- Unavailable: "+g)
        if r.get('caveat'): out.append(r['caveat'])
        out.append("")
    out+=["## Evidence ledger",""]
    for id,e in sorted(report['evidence'].items()):
        out.append(f"- <a id=\"{id.lower()}\"></a>{id} — {e['ticker']} {e.get('metric',e.get('topic'))} {e.get('year','')} {e.get('value','')} {e.get('unit','')} | filed {e['filed']} | [{e['section']}]({e['source']})"+(" | "+e['note'] if e.get('note') else ""))
    out+=["","## Execution trace",""]+[f"- {t['step']}. {t['action']} — {t['status']}" for t in report['trace']]
    out+=["","## Limitations","",report['disclaimer']]+report['warnings']
    return "\n".join(out)+"\n"

def main():
    p=argparse.ArgumentParser(description="FinSight autonomous financial research")
    p.add_argument('objective',choices=OBJECTIVES)
    p.add_argument('tickers',nargs='+',type=str.upper)
    p.add_argument('--year',type=int,default=2024); p.add_argument('--as-of',default='2025-02-07')
    p.add_argument('--question',default=''); p.add_argument('--facts',default=str(DATA/'facts.csv'))
    p.add_argument('--ollama',action='store_true'); p.add_argument('--model',default='qwen2.5:7b'); p.add_argument('--gguf'); p.add_argument('--runtime',choices=['python','langgraph'],default='python')
    p.add_argument('--market',action='store_true');p.add_argument('--expanded',action='store_true'); p.add_argument('--corpus'); p.add_argument('--semantic',action='store_true')
    p.add_argument('--revenue-change',type=float,default=-10); p.add_argument('--expense-change',type=float,default=5); p.add_argument('--tax',type=float,default=25)
    p.add_argument('--capex-change',type=float,default=0); p.add_argument('--depreciation-pct',type=float,default=60);p.add_argument('--working-capital-pct',type=float,default=10)
    p.add_argument('--minilm');p.add_argument('--forecast-years',type=int,default=5);p.add_argument('--forecast-growth',type=float,default=8);p.add_argument('--forecast-expenses',type=float,default=6);p.add_argument('--forecast-capex',type=float,default=5);p.add_argument('--wacc',type=float,default=10);p.add_argument('--terminal-growth',type=float,default=3);p.add_argument('--json',action='store_true'); p.add_argument('--output')
    a=p.parse_args()
    if a.ollama and a.gguf:p.error('Choose Ollama or GGUF, not both')
    store=Store(DATA/'market_facts.csv' if a.market else DATA/'expanded_facts.csv' if a.expanded else a.facts)
    corpus=Corpus(load_chunks(a.corpus),MiniLMEmbeddings(a.minilm) if a.minilm else OllamaEmbeddings() if a.semantic else None)
    planner=OllamaPlanner(a.model) if a.ollama else ToolPlanner(LlamaCppClient(a.gguf)) if a.gguf else None
    agent=Agent(store,planner,corpus)
    try: r=agent.run(Request(tuple(a.tickers),a.year,a.as_of,a.objective,a.question,a.revenue_change,a.expense_change,a.tax,a.capex_change,a.depreciation_pct,a.working_capital_pct,a.forecast_years,a.forecast_growth,a.forecast_expenses,a.forecast_capex,a.wacc,a.terminal_growth),runtime=a.runtime)
    except ValueError as e: p.error(str(e))
    result=json.dumps(r,indent=2) if a.json else markdown(r)
    if a.output: Path(a.output).write_text(result,encoding='utf-8')
    else: print(result)
if __name__=='__main__': main()
