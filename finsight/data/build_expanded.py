"""Build expanded snapshot from official Company Facts JSON files, cached locally."""
import argparse,csv,hashlib,json
from pathlib import Path
from finsight.sec import normalize

TICKERS={'GOOGL':'1652044','AMZN':'1018724','META':'1326801','TSLA':'1318605','NFLX':'1065280'}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache');p.add_argument('--output',default=str(Path(__file__).with_name('expanded_facts.csv')))
    a=p.parse_args();rows=[];manifest=[]
    for t,cik in TICKERS.items():
        raw=Path(a.cache,t+'.json').read_bytes();doc=json.loads(raw);assert str(int(doc['cik']))==cik
        facts,rejects=normalize(doc,t);facts=[f for f in facts if 2019<=f.year<=2025 and f.filed<='2026-12-30']
        for f in facts:
            r=f.public();r.pop('id');rows.append(r)
        manifest.append({'ticker':t,'cik':cik,'source':f'https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010}.json','sha256':hashlib.sha256(raw).hexdigest(),'facts':len(facts),'rejected_conflicting_groups_all_years':len(rejects)})
    # Supplement missing canonical observations with the independently curated
    # filing snapshot, never overwrite a normalized SEC observation.
    keys={(r['ticker'],r['metric'],str(r['year']),r['accession'],r['unit']) for r in rows}
    supplement=0
    with Path(__file__).with_name('facts.csv').open(encoding='utf-8',newline='') as snapshot:
        for r in csv.DictReader(snapshot):
            key=(r['ticker'],r['metric'],str(r['year']),r['accession'],r['unit'])
            if key not in keys:
                rows.append(r);keys.add(key);supplement+=1
    with Path(a.output).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    Path(a.output).with_name('expanded_manifest.json').write_text(json.dumps({'year_range':[2019,2025],'max_filed':'2026-12-30','sources':manifest,'supplemental_curated_facts':supplement,'total_facts':len(rows)},indent=2)+'\n')
    print('Expanded dataset:',len(rows),'facts across',len(manifest),'companies')
if __name__=='__main__':main()
