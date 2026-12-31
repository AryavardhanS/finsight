"""Build a static, safe public demo from real verified local reports.
The demo does not run a hosted LLM or accept arbitrary queries.
"""
import argparse,json,tempfile
from pathlib import Path
from finsight.agent import Agent,Request
from finsight.store import DATA,Store
from finsight.production import DurableAgent,RunStore

def samples():
    store=Store(DATA/'market_facts.csv');agent=Agent(store)
    specs=[('Peer comparison',Request(('GOOGL','AMZN','META'),as_of='2025-03-01',objective='compare')),('Earnings quality',Request(('META',),as_of='2025-03-01',objective='earnings')),('Five-year DCF',Request(('META',),as_of='2025-03-01',objective='dcf')),('Cross-filing audit',Request(('GOOGL',),year=2023,as_of='2026-01-01',objective='audit'))]
    result=[]
    with tempfile.TemporaryDirectory() as temp:
        durable=DurableAgent(agent,RunStore(Path(temp)/'runs.db'))
        # Durable, parallel deterministic run with explicit human approval for DCF.
        for title,request in specs:
            row=durable.start(request,session='public-demo')
            if row['status']=='awaiting_approval':row=durable.resume(row['id'],True)
            report=row['report']
            if not report or not report['verification']['passed']:raise ValueError('Demo report verification failed')
            # Keep claims, evidence and trace but omit large expression trees from the static visualization.
            for r in report['results']:
                for c in r.get('claims',[]):c.pop('formula',None)
            result.append({'title':title,'report':report,'approval':row['approval'],'events':[e['type'] for e in row['events']]})
    return {'company_count':len(store.tickers),'facts':len(store.facts),'samples':result}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default='docs/demo-data.json');a=p.parse_args()
    Path(a.output).write_text(json.dumps(samples(),indent=2)+'\n');print('Generated verified public sample reports.')
