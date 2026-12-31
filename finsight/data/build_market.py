"""Normalize cached public SEC Company Facts into a versioned calendar-year market snapshot.
Only observed data is published; no fabricated companies, values or fiscal alignment.
"""
import argparse,csv,hashlib,json,re
from pathlib import Path
from finsight.sec import normalize
from finsight.store import DATA

def build(cache,output,first=2019,last=2025,cutoff='2026-12-30',min_facts=10):
    rows=[];sources=[];excluded=[]
    for p in sorted(Path(cache).glob('*.json')):
        t=p.stem
        if not re.fullmatch('[A-Z0-9.-]{1,12}',t):continue
        raw=p.read_bytes()
        try:
            doc=json.loads(raw);facts,rejects=normalize(doc,t);facts=[f for f in facts if first<=f.year<=last and f.filed<=cutoff]
        except (ValueError,KeyError,TypeError) as e:
            excluded.append({'ticker':t,'reason':type(e).__name__});continue
        if len(facts)<min_facts:
            excluded.append({'ticker':t,'reason':'insufficient supported calendar-year facts','facts':len(facts)});continue
        for f in facts:
            r=f.public();r.pop('id');rows.append(r)
        sources.append({'ticker':t,'company':doc['entityName'],'cik':int(doc['cik']),'url':f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(doc['cik']):010}.json",'sha256':hashlib.sha256(raw).hexdigest(),'facts':len(facts),'rejected_conflicts_all_years':len(rejects)})
    keys={(r['ticker'],r['metric'],str(r['year']),r['accession'],r['unit']) for r in rows};supplement=0
    with (DATA/'facts.csv').open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            key=(r['ticker'],r['metric'],str(r['year']),r['accession'],r['unit'])
            if r['ticker'] in {s['ticker'] for s in sources} and key not in keys:
                rows.append(r);keys.add(key);supplement+=1
    if not rows:raise ValueError('No qualifying SEC observations')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    m={'year_range':[first,last],'max_filed':cutoff,'company_count':len(sources),'total_facts':len(rows),'sources':sources,'excluded_cached_issuers':excluded,'supplemental_curated_facts':supplement,'csv_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
    output.with_suffix('.manifest.json').write_text(json.dumps(m,indent=2)+'\n');return m

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache');p.add_argument('--output',default=str(DATA/'market_facts.csv'));p.add_argument('--first',type=int,default=2019);p.add_argument('--last',type=int,default=2025);p.add_argument('--as-of',default='2026-12-30')
    a=p.parse_args();m=build(a.cache,a.output,a.first,a.last,a.as_of);print(m['company_count'],'companies;',m['total_facts'],'facts')
