"""Import SEC Company Facts JSON. Optional live download uses the official API only."""
from pathlib import Path
from decimal import Decimal
from datetime import date
import argparse, csv, json, re, urllib.request
from .store import Fact, METRICS, DATA

TAGS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax","Revenues","SalesRevenueNet"],
    "operating_expenses": ["CostsAndExpenses"], # not OperatingExpenses alone; often excludes COGS
    "operating_income": ["OperatingIncomeLoss"], "net_income":["NetIncomeLoss"],
    "operating_cash_flow":["NetCashProvidedByUsedInOperatingActivities"],
    "capex":["PaymentsToAcquirePropertyPlantAndEquipment"],
    "assets":["Assets"],"liabilities":["Liabilities"],"equity":["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest","StockholdersEquity"],
    "current_assets":["AssetsCurrent"],"current_liabilities":["LiabilitiesCurrent"],
    "cash":["CashAndCashEquivalentsAtCarryingValue"],"receivables":["AccountsReceivableNetCurrent"],
    "temporary_equity":["TemporaryEquityCarryingAmountIncludingPortionAttributableToNoncontrollingInterests","TemporaryEquityCarryingAmount"]
}
FLOW=set(METRICS[:6])
def normalize(doc,ticker):
    """Consolidated USD, December fiscal-year end only; do not mix YTD or quarterly facts."""
    cik=str(int(doc['cik'])); by_key={}; rejects=[]
    taxonomy=doc.get('facts',{}).get('us-gaap',{})
    for metric,tags in TAGS.items():
        for i,tag in enumerate(tags):
            for r in taxonomy.get(tag,{}).get('units',{}).get('USD',[]):
                if r.get('form') not in ('10-K','10-K/A'): continue
                try:
                    end=date.fromisoformat(r['end']); filed=date.fromisoformat(r['filed'])
                    if (end.month,end.day)!=(12,31) or filed<end: continue
                    if metric in FLOW:
                        if r.get('start')!=f'{end.year}-01-01': continue
                    elif 'start' in r: continue
                    acc=r['accn']
                    if not re.fullmatch(r'\d{10}-\d{2}-\d{6}',acc): continue
                    v=Decimal(str(r['val']))/Decimal(1000000)
                    if not v.is_finite(): continue
                except (ValueError,KeyError,TypeError,ArithmeticError): continue
                key=(metric,end.year,acc)
                by_key.setdefault(key,[]).append((i,v,str(filed),tag))
    output=[]
    for (metric,year,acc), candidates in sorted(by_key.items()):
        rank=min(x[0] for x in candidates)
        winning=set(x for x in candidates if x[0]==rank)
        if len(winning)!=1:
            rejects.append(f"Conflicting observations: {metric} {year} {acc}"); continue
        _,v,filed,tag=winning.pop()
        url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-','')}/{acc}-index.htm"
        output.append(Fact(ticker,doc['entityName'],metric,year,v,'USDm',filed,acc,url,'US GAAP XBRL: '+tag,'Company Facts; check original filing'))
    return output,rejects

def fetch(cik,user_agent):
    if not re.fullmatch(r"\d{1,10}",cik): raise ValueError("CIK must be numeric")
    if "@" not in user_agent: raise ValueError("Use a descriptive SEC User-Agent with your contact email")
    url=f'https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010}.json'
    req=urllib.request.Request(url,headers={"User-Agent":user_agent,"Accept":"application/json"})
    with urllib.request.urlopen(req,timeout=40) as resp: return json.load(resp)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ticker',required=True); p.add_argument('--output',required=True)
    p.add_argument('--json'); p.add_argument('--cik'); p.add_argument('--user-agent',default='')
    a=p.parse_args()
    if bool(a.json)==bool(a.cik): p.error("Provide exactly one of --json or --cik")
    if not re.fullmatch(r'[A-Z0-9.\-]{1,12}',a.ticker.upper()): p.error("Invalid ticker")
    doc=json.loads(Path(a.json).read_text()) if a.json else fetch(a.cik,a.user_agent)
    facts,rejects=normalize(doc,a.ticker.upper())
    if not facts: p.error("No supported December-year-end annual USD facts found")
    with Path(a.output).open('w',newline='',encoding='utf-8') as f:
        rows=[x.public() for x in facts]
        for r in rows: r.pop('id')
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(facts)} facts; skipped {len(rejects)} conflicting groups")
    for r in rejects: print(r)
if __name__=='__main__': main()
