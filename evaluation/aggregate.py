"""Combine complete, disjoint FinQA benchmark shards; reject incomplete or mixed runs."""
import argparse,json
from pathlib import Path

def aggregate(reports):
    if not reports:raise ValueError('No reports')
    base=reports[0];keys=('dataset_sha256','dataset_total','seed','top_k','context_chars','model','metric','shard_count')
    if any(not all(r.get(k)==base.get(k) for k in keys) for r in reports):raise ValueError('Mixed benchmark configurations')
    count=base['shard_count'];indexes={r['shard_index'] for r in reports}
    if indexes!=set(range(count)) or len(reports)!=count:raise ValueError('Missing or duplicate shards')
    modes=set(base['results']);cases=[x for r in reports for x in r['cases']]
    if any(set(r['results'])!=modes for r in reports):raise ValueError('Mixed evaluation modes')
    ids={x['id'] for x in cases}
    unique={(x['id'],x['mode']) for x in cases}
    if len(unique)!=len(cases) or unique!={(i,m) for i in ids for m in modes}:raise ValueError('Missing or duplicate method rows')
    total=sum(r['sample_count'] for r in reports)
    if total!=len(ids):raise ValueError('Sample count mismatch')
    results={}
    for mode in sorted(modes):
        rows=[x for x in cases if x['mode']==mode];n=len(rows);correct=sum(x['correct'] for x in rows)
        results[mode]={'count':n,'correct':correct,'accuracy_pct':round(100*correct/n,2),'abstained_or_error':sum(x['prediction'] is None for x in rows),'mean_latency_ms':round(sum(x['latency_ms'] for x in rows)/n,1)}
    return {**{k:base.get(k) for k in keys},'sample_count':total,'full_test_coverage':total==base['dataset_total'],'results':results,'cases':cases}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('shards',nargs='+');p.add_argument('--output',required=True);a=p.parse_args()
    result=aggregate([json.loads(Path(f).read_text()) for f in a.shards]);Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['results'],indent=2))
