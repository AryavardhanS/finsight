"""Reproducible SEC calculation benchmark with manually specified expected answers.
This is a curated regression benchmark, not a measured LLM or FinQA benchmark.
"""
from decimal import Decimal
from pathlib import Path
import argparse,json,time
from finsight.store import Store
from finsight.agent import Agent,Request
from finsight.engine import Engine

# Expected values derived independently from original 10-K statement totals.
CASES=[
 ('GOOGL',2024,'revenue','350018.00'),('META',2024,'revenue','164501.00'),('AMZN',2024,'revenue','637959.00'),
 ('GOOGL',2024,'fcf','72764.00'),('META',2024,'fcf','54072.00'),('AMZN',2024,'fcf','32878.00'),
 ('GOOGL',2024,'operating_margin','32.11'),('META',2024,'operating_margin','42.18'),('AMZN',2024,'operating_margin','10.75'),
 ('GOOGL',2024,'revenue_growth','13.87'),('META',2024,'revenue_growth','21.94'),('AMZN',2024,'revenue_growth','10.99'),
 ('GOOGL',2024,'current_ratio','1.84'),('META',2024,'current_ratio','2.98'),('AMZN',2024,'current_ratio','1.06'),
 ('GOOGL',2024,'balance_residual','0.00'),('META',2024,'balance_residual','0.00'),('AMZN',2024,'balance_residual','0.00'),
 ('GOOGL',2023,'income_residual','0.00'),('META',2023,'income_residual','0.00'),('AMZN',2023,'income_residual','0.00'),
]
def main():
    p=argparse.ArgumentParser();p.add_argument('--output');a=p.parse_args()
    store=Store();agent=Agent(store);start=time.perf_counter();rows=[]
    # Full agent execution, not direct standalone metric calls.
    for ticker,year,metric,expected in CASES:
        obj='reconcile' if metric.endswith('residual') else 'overview'
        r=agent.run(Request((ticker,),year,objective=obj))
        c=next((x for tool in r['results'] for x in tool.get('claims',[]) if x['label']==metric),None)
        actual=c['value'] if c else None
        ok=actual is not None and r['verification']['passed'] and abs(Decimal(actual)-Decimal(expected))<=Decimal('0.01')
        rows.append(dict(ticker=ticker,year=year,metric=metric,expected=expected,actual=actual,passed=ok))
    # Independent behavior checks: no look-ahead, adaptive routing, equal revisions.
    for t in ('AMZN','META','GOOGL'):
        r=agent.run(Request((t,),2024,'2024-12-31','overview'))
        rows.append(dict(case=t+' look-ahead abstention',passed=r['verification']['verified_claims']==0 and not r['evidence']))
        r=agent.run(Request((t,),objective='earnings'))
        rows.append(dict(case=t+' adaptive disclosure follow-up',passed=any(x['tool']=='notes' for x in r['results'])))
    r=agent.run(Request(('GOOGL',),2023,objective='revisions'))
    rows.append(dict(case='Historical revisions comparison',passed=r['results'][0]['comparable_metrics']==5 and r['results'][0]['changes']==[]))
    report={'mode':'deterministic_offline','benchmark':'curated SEC historical regression; not FinQA','passed':sum(x['passed'] for x in rows),'total':len(rows),'runtime_seconds':round(time.perf_counter()-start,3),'cases':rows}
    data=json.dumps(report,indent=2)
    if a.output:Path(a.output).write_text(data+'\n')
    print(f"{report['passed']}/{report['total']} cases passed")
    for row in rows:
        if not row['passed']: print('FAILED',row)
    if report['passed']!=report['total']: raise SystemExit(1)
if __name__=='__main__':main()
