"""Measure retrieval against public FinQA annotated supporting rows/passages.
No gold evidence enters the retrieval query or index. Metrics are evidence-ranking
recall and reciprocal rank, NOT question-answer accuracy.
"""
import argparse,hashlib,json,random,time
from pathlib import Path
from finsight.retrieval import finqa_documents,HybridRetriever,MiniLMEmbeddings

def gold_ids(example):
    n=len(example.get('pre_text',[]));out=set()
    for key in example['qa']['gold_inds']:
        kind,idx=key.split('_',1);i=int(idx)
        if kind=='table':out.add(key)
        elif kind=='text':out.add(f'pre_{i}' if i<n else f'post_{i-n}')
    return out

def evaluate(data,embed=None,limit=0,seed=42,k=8,progress=None):
    selected=random.Random(seed).sample(data,min(limit,len(data))) if limit else data
    modes=['bm25','lexical_hybrid']+(['dense','dense_hybrid'] if embed else [])
    rows=[];start=time.monotonic();unmapped=0
    for i,e in enumerate(selected,1):
        docs=finqa_documents(e);gold=gold_ids(e);ids={d.id for d in docs}
        if not gold or not gold<=ids:
            unmapped+=1;continue
        lexical=HybridRetriever(docs);q=e['qa']['question']
        dense=HybridRetriever(docs,embed) if embed else None
        for mode in modes:
            r=lexical if mode in ['bm25','lexical_hybrid'] else dense
            method={'bm25':'bm25','lexical_hybrid':'hybrid','dense':'vector','dense_hybrid':'hybrid'}[mode]
            t=time.perf_counter();hits=[x.id for x in r.search(q,k,method)];elapsed=(time.perf_counter()-t)*1000
            matches=[j+1 for j,x in enumerate(hits) if x in gold]
            rows.append({'id':e['id'],'method':mode,'gold_count':len(gold),'hits':len(set(hits)&gold),'recall':len(set(hits)&gold)/len(gold),'reciprocal_rank':1/matches[0] if matches else 0,'query_ms':round(elapsed,3)})
        if progress and i%10==0:progress(i,len(selected))
    stats={}
    for m in modes:
        v=[r for r in rows if r['method']==m];n=len(v)
        stats[m]={'evaluated':n,'recall_at_k':round(sum(r['recall'] for r in v)/n,5) if n else None,'mrr_at_k':round(sum(r['reciprocal_rank'] for r in v)/n,5) if n else None,
                  'all_evidence_at_k':round(sum(r['hits']==r['gold_count'] for r in v)/n,5) if n else None,'mean_query_ms':round(sum(r['query_ms'] for r in v)/n,3) if n else None}
    return {'dataset_total':len(data),'sample_count':len(selected),'unmapped_annotations':unmapped,'seed':seed,'top_k':k,'metrics':stats,'runtime_seconds':round(time.monotonic()-start,2)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--minilm');p.add_argument('--limit',type=int,default=0);p.add_argument('--seed',type=int,default=42);p.add_argument('--top-k',type=int,default=8);p.add_argument('--output',required=True);a=p.parse_args()
    raw=Path(a.data).read_bytes();r=evaluate(json.loads(raw),MiniLMEmbeddings(a.minilm) if a.minilm else None,a.limit,a.seed,a.top_k,lambda i,n:print(i,'/',n,flush=True));r['dataset_sha256']=hashlib.sha256(raw).hexdigest()
    if a.minilm:r['embedding_model']='sentence-transformers/all-MiniLM-L6-v2 (ONNX, mean pooled, CPU)';r['model_sha256']=hashlib.sha256((Path(a.minilm)/'model.onnx').read_bytes()).hexdigest()
    Path(a.output).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
