"""Local hybrid retrieval over source-linked text/table rows, with optional dense embeddings."""
from dataclasses import dataclass
from collections import Counter
from math import log,sqrt
import json,re,urllib.request

def tokens(s): return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?",s.lower())
def grams(s):
    s=' '.join(tokens(s));return Counter(s[i:i+3] for i in range(max(0,len(s)-2)))
def cosine(a,b):
    if isinstance(a,dict):
        den=sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
        return sum(v*b.get(k,0) for k,v in a.items())/den if den else 0
    den=sqrt(sum(v*v for v in a)*sum(v*v for v in b))
    return sum(x*y for x,y in zip(a,b))/den if den else 0

@dataclass(frozen=True)
class Document:
    id:str
    text:str
    metadata:dict

class OllamaEmbeddings:
    def __init__(self,model='nomic-embed-text',endpoint='http://127.0.0.1:11434'):
        self.model=model;self.endpoint=endpoint.rstrip('/')
    def __call__(self,texts):
        req=urllib.request.Request(self.endpoint+'/api/embed',data=json.dumps({'model':self.model,'input':texts}).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as f: result=json.load(f)['embeddings']
        if len(result)!=len(texts): raise ValueError('Invalid embedding batch')
        return result

class HybridRetriever:
    """BM25 + character-vector cosine; optional semantic dense model through Ollama."""
    def __init__(self,docs,embed=None):
        self.docs=list(docs); self.embed=embed
        self.counts=[Counter(tokens(d.text)) for d in self.docs]
        self.df=Counter(t for c in self.counts for t in c)
        self.avgdl=sum(sum(c.values()) for c in self.counts)/max(1,len(self.docs)) or 1
        self.vectors=embed([d.text for d in self.docs]) if embed and self.docs else [grams(d.text) for d in self.docs]
    def search(self,query,k=6,method="hybrid"):
        if not self.docs: return []
        q=Counter(tokens(query)); n=len(self.docs); bm=[]
        for c in self.counts:
            dl=sum(c.values());score=0
            for term in q:
                f=c[term]
                if f: score+=log(1+(n-self.df[term]+.5)/(self.df[term]+.5))*f*2.2/(f+1.2*(.25+.75*dl/self.avgdl))
            bm.append(score)
        v=self.embed([query])[0] if self.embed else grams(query)
        vec=[cosine(v,x) for x in self.vectors]
        if method not in ("bm25","vector","hybrid"):raise ValueError("Unknown retrieval method")
        combined=Counter()
        for scores in ((bm,) if method=="bm25" else (vec,) if method=="vector" else (bm,vec)):
            ranks=sorted(range(n),key=lambda i:(-scores[i],self.docs[i].id))
            for rank,i in enumerate(ranks,1):
                if scores[i]>0: combined[i]+=1/(60+rank)
        return [self.docs[i] for i in sorted(combined,key=lambda i:(-combined[i],self.docs[i].id))[:k]]

def finqa_documents(example):
    """Use only report content, never annotations, answer or gold evidence."""
    table=example.get('table',[]); header=table[0] if table else []
    docs=[]
    for i,cell in enumerate(example.get('pre_text',[])): docs.append(Document(f'pre_{i}',str(cell),{'kind':'text'}))
    for i,row in enumerate(table[1:],1):
        label=str(row[0]) if row else ''
        values='; '.join(f'{header[j] if j<len(header) else j}: {v}' for j,v in enumerate(row[1:],1))
        docs.append(Document(f'table_{i}',f'{label} | {values}',{'kind':'row','row':i}))
    for i,cell in enumerate(example.get('post_text',[])): docs.append(Document(f'post_{i}',str(cell),{'kind':'text'}))
    return docs

class MiniLMEmbeddings:
    """Local all-MiniLM-L6-v2 ONNX encoder, mean pooling and L2 normalization.

    The tokenizer and ONNX model are downloaded separately from the original
    model repo; no API key or external inference endpoint is needed.
    """
    def __init__(self,model_dir,threads=2,batch_size=32):
        from pathlib import Path
        import onnxruntime as ort
        from tokenizers import Tokenizer
        import numpy as np
        self.np=np;self.batch_size=batch_size
        directory=Path(model_dir)
        self.tokenizer=Tokenizer.from_file(str(directory/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(directory/'model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
        self.names={i.name for i in self.session.get_inputs()}
    def __call__(self,texts):
        np=self.np;out=[]
        for i in range(0,len(texts),self.batch_size):
            enc=self.tokenizer.encode_batch(list(texts[i:i+self.batch_size]))
            vals={'input_ids':np.asarray([x.ids for x in enc],dtype=np.int64),'attention_mask':np.asarray([x.attention_mask for x in enc],dtype=np.int64),
                  'token_type_ids':np.asarray([x.type_ids for x in enc],dtype=np.int64)}
            hidden=self.session.run(None,{k:v for k,v in vals.items() if k in self.names})[0]
            mask=vals['attention_mask'][...,None]
            mean=(hidden*mask).sum(1)/np.maximum(mask.sum(1),1)
            mean/=np.maximum(np.linalg.norm(mean,axis=1,keepdims=True),1e-12)
            out.extend(mean.tolist())
        return out
