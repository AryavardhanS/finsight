"""Ingest cached SEC annual filing HTML into dated text chunks."""
import argparse, hashlib, json, re, time, urllib.request
from pathlib import Path
from datetime import date
from .retrieval import Document, HybridRetriever

def parse_html(html,ticker,filed,accession,source,year):
    try: from bs4 import BeautifulSoup
    except ImportError as e: raise ValueError("Install finsight[research] for HTML parsing") from e
    soup=BeautifulSoup(html,'html.parser')
    for tag in soup(['script','style','ix:header','ix:hidden','noscript']): tag.decompose()
    parts=[]; section='Unclassified'
    for element in soup.find_all(['p','div','tr','h1','h2','h3','h4']):
        if element.find(['p','div','tr','h1','h2','h3','h4']): continue
        text=' '.join(element.stripped_strings)
        if not text: continue
        heading=re.match(r'^item\s+(1a|1b|1c|7a|7|8)\b',text,re.I)
        if heading and len(text)<300: section='Item '+heading.group(1).upper()
        if element.name=='tr': text=' | '.join(' '.join(c.stripped_strings) for c in element.find_all(['td','th'],recursive=False))
        if len(text)>8: parts.append((section,text))
    results=[]; buffer=[]; length=0; current=None
    def flush():
        if not buffer:return
        text='\n'.join(buffer)
        id='D-'+hashlib.sha256(f'{ticker}|{accession}|{len(results)}|{text}'.encode()).hexdigest()[:16]
        results.append({'id':id,'ticker':ticker,'filed':filed,'fiscal_year':year,'accession':accession,'source':source,'section':current,'text':text})
    for section,text in parts:
        for offset in range(0,len(text),1200):
            chunk=text[offset:offset+1200]
            if current!=section or length+len(chunk)>1600:
                flush(); buffer=[];length=0;current=section
            buffer.append(chunk);length+=len(chunk)
    flush();return results

def load_chunks(path):
    rows=[]
    if not path:return rows
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():continue
            r=json.loads(line);date.fromisoformat(r['filed'])
            if not r['source'].startswith('https://www.sec.gov/Archives/edgar/data/'): raise ValueError('Non-SEC source')
            rows.append(r)
    if len({r['id'] for r in rows})!=len(rows): raise ValueError('Duplicate document IDs')
    return rows

class Corpus:
    def __init__(self,chunks=(),embed=None):
        self.chunks=list(chunks);self.embed=embed;self.by_id={r['id']:r for r in self.chunks}
    def search(self,ticker,year,cutoff,query,k=5):
        docs=[Document(r['id'],r['section']+' '+r['text'],r) for r in self.chunks
              if r['ticker']==ticker and r['filed']<=cutoff and r['fiscal_year']==year]
        return [d.metadata for d in HybridRetriever(docs,self.embed).search(query,k)]

def fetch(url,user_agent):
    if not (url.startswith('https://data.sec.gov/') or url.startswith('https://www.sec.gov/Archives/edgar/data/')):raise ValueError('Only official SEC research endpoints')
    if '@' not in user_agent:raise ValueError('Supply a descriptive SEC User-Agent with contact email')
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':user_agent,'Accept':'*/*'}),timeout=60) as r:return r.read()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cik',required=True);p.add_argument('--ticker',required=True);p.add_argument('--year',type=int,required=True)
    p.add_argument('--as-of',default='9999-12-31');p.add_argument('--user-agent',default='')
    p.add_argument('--html');p.add_argument('--accession');p.add_argument('--filed');p.add_argument('--source');p.add_argument('--output',required=True)
    a=p.parse_args(); cik=str(int(a.cik))
    if a.html:
        if not all((a.accession,a.filed,a.source)):p.error('Local HTML needs --accession --filed --source')
        filed,acc,url,raw=a.filed,a.accession,a.source,Path(a.html).read_bytes()
    else:
        d=json.loads(fetch(f'https://data.sec.gov/submissions/CIK{int(cik):010}.json',a.user_agent))['filings']['recent']
        candidates=[i for i,f in enumerate(d['form']) if f in ('10-K','10-K/A') and d['reportDate'][i].startswith(str(a.year)) and d['filingDate'][i]<=a.as_of]
        if not candidates:p.error('No matching recent annual report; import historical HTML manually')
        i=max(candidates,key=lambda i:d['filingDate'][i]);acc=d['accessionNumber'][i];filed=d['filingDate'][i]
        url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-','')}/{d['primaryDocument'][i]}"
        time.sleep(.3);raw=fetch(url,a.user_agent)
    date.fromisoformat(filed)
    if filed>a.as_of or not url.startswith('https://www.sec.gov/Archives/edgar/data/'):p.error('Invalid filing provenance')
    chunks=parse_html(raw,a.ticker.upper(),filed,acc,url,a.year)
    Path(a.output).write_text(''.join(json.dumps(r)+'\n' for r in chunks),encoding='utf-8')
    print('Saved',len(chunks),'local filing chunks. Review and retain source attribution.')
if __name__=='__main__':main()
