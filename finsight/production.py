"""Durable, bounded research sessions with approval, checkpoints and parallel tools.

All tools are read-only over a pinned local evidence snapshot. SQLite optimistic
locking prevents stale commits; a crash can repeat a read-only tool, never a trade.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import median
import hashlib,json,sqlite3,time,uuid,re,os
from .agent import Request

class RunConflict(RuntimeError):pass
class RunMissing(KeyError):pass

class RunStore:
    def __init__(self,path):
        self.path=str(path);Path(path).parent.mkdir(parents=True,exist_ok=True)
        if not Path(path).exists():
            fd=os.open(path,os.O_CREAT|os.O_WRONLY,0o600);os.close(fd)
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, session TEXT NOT NULL, version INTEGER NOT NULL, payload TEXT NOT NULL, updated REAL NOT NULL)')
            db.execute('CREATE INDEX IF NOT EXISTS session_index ON runs(session,updated)')
    def connect(self):
        return sqlite3.connect(self.path,timeout=10)
    def create(self,row):
        with self.connect() as db:
            db.execute('INSERT INTO runs VALUES (?,?,?,?,?)',(row['id'],row['session'],0,json.dumps(row,allow_nan=False),time.time()))
        return row
    def load(self,id):
        with self.connect() as db:r=db.execute('SELECT version,payload FROM runs WHERE id=?',(id,)).fetchone()
        if not r:raise RunMissing(id)
        row=json.loads(r[1]);row['version']=r[0];return row
    def save(self,row):
        version=row['version'];updated={**row,'version':version+1}
        with self.connect() as db:
            result=db.execute('UPDATE runs SET version=?,payload=?,updated=? WHERE id=? AND version=?',(version+1,json.dumps(updated,allow_nan=False),time.time(),row['id'],version))
            if result.rowcount!=1:raise RunConflict('Run changed concurrently; reload before continuing')
        return updated
    def history(self,session,limit=20):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',session):raise ValueError('Invalid session ID')
        with self.connect() as db:
            rows=db.execute('SELECT payload FROM runs WHERE session=? ORDER BY updated DESC LIMIT ?',(session,min(100,max(1,limit)))).fetchall()
        return [{k:r.get(k) for k in ('id','status','request','created','updated','approval','metrics')} for r in (json.loads(v[0]) for v in rows)]

def evidence_digest(agent):
    h=hashlib.sha256()
    for f in sorted(agent.store.facts,key=lambda f:f.id):h.update(json.dumps(f.public(),sort_keys=True).encode())
    for d in sorted(agent.corpus.chunks,key=lambda x:x['id']):h.update(json.dumps(d,sort_keys=True).encode())
    h.update(json.dumps(agent.store.notes,sort_keys=True).encode())
    return h.hexdigest()

def parallel_execute(agent,state,request,workers):
    # Only independent required actions are batched. Dynamic LLM decisions remain serial.
    if agent.planner or workers<2:return agent.execute(state,request)
    chosen=state['chosen'];actions=[chosen];tickers={chosen.split(':')[1]}
    for act in state['queue']:
        ticker=act.split(':')[1]
        if act!=chosen and ticker not in tickers and len(actions)<workers and state['step']+len(actions)<20:
            actions.append(act);tickers.add(ticker)
    if len(actions)==1:return agent.execute(state,request)
    def one(action):return agent.execute(dict(state,chosen=action),request)
    with ThreadPoolExecutor(max_workers=len(actions)) as pool:updates=list(pool.map(one,actions))
    queue=[a for a in state['queue'] if a not in actions];seen=state['seen']+actions
    results=state['results'].copy();trace=state['trace'].copy()
    for i,u in enumerate(updates,1):
        results.append(u['results'][-1])
        ev=u['trace'][-1];ev['step']=state['step']+i;ev['batch_size']=len(actions)
        for a in u['queue']:
            if a not in queue and a not in seen:queue.append(a)
        trace.append(ev)
    return {'queue':queue,'seen':seen,'results':results,'trace':trace,'step':state['step']+len(actions)}

def stepper(agent,request,runtime,workers):
    def plan(s):return agent.plan(s,request)
    def execute(s):return parallel_execute(agent,s,request,workers)
    if runtime=='python':
        def advance(s):
            s={**s,**plan(s)}
            return s if s['done'] else {**s,**execute(s)}
        return advance
    if runtime!='langgraph':raise ValueError('Unknown runtime')
    from langgraph.graph import START,END,StateGraph
    from .graph import State
    graph=StateGraph(State)
    graph.add_node('plan',plan);graph.add_node('execute',execute)
    graph.add_edge(START,'plan')
    graph.add_conditional_edges('plan',lambda s:'end' if s['done'] else 'execute',{'end':END,'execute':'execute'})
    graph.add_edge('execute',END)
    return graph.compile().invoke

def metrics(s,active_ms):
    times=sorted(e['duration_ms'] for e in s['trace'])
    return {'active_duration_ms':round(active_ms,2),'planner_calls':s['planner_calls'],'planner_failures':s['planner_failures'],
            'tool_calls':len(times),'tool_median_ms':round(median(times),3) if times else 0,
            'tool_p95_ms':times[max(0,(95*len(times)+99)//100-1)] if times else 0,
            'parallel_tool_calls':sum(e.get('batch_size',1)>1 for e in s['trace'])}

class DurableAgent:
    def __init__(self,agent,db,runtime='langgraph',workers=4):
        if not 1<=workers<=5:raise ValueError('Workers must be 1–5')
        self.agent=agent;self.db=db;self.runtime=runtime;self.workers=workers;self.digest=evidence_digest(agent)
    def start(self,request,session='default',require_approval=True,auto_run=True):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',session):raise ValueError('Invalid session ID')
        state=self.agent.start(request);gate=bool(require_approval and request.objective in {'scenario','model','forecast','dcf'})
        row={'id':str(uuid.uuid4()),'session':session,'created':time.time(),'updated':time.time(),'version':0,'request':asdict(request),
             'evidence_digest':self.digest,'runtime':self.runtime,'workers':self.workers,'planner':state['mode'],'state':state,
             'status':'awaiting_approval' if gate else 'ready','approval':'pending' if gate else 'not_required',
             'active_ms':0,'metrics':metrics(state,0),'report':None,'events':[{'type':'created','at':time.time()}]+([{'type':'approval_requested','at':time.time()}] if gate else [])}
        row=self.db.create(row)
        return self.resume(row['id']) if auto_run and not gate else row
    def resume(self,id,approval=None,max_steps=20):
        row=self.db.load(id)
        if row['status'] in ('completed','rejected'):return row
        if row['evidence_digest']!=self.digest:raise RunConflict('Pinned evidence snapshot changed; start a new run')
        if row['runtime']!=self.runtime or row['workers']!=self.workers:raise RunConflict('Runtime configuration changed')
        if row['planner']!=getattr(self.agent.planner,'label','ollama' if self.agent.planner else 'deterministic'):
            raise RunConflict('Planner configuration changed')
        if not 1<=max_steps<=20:raise ValueError('max_steps must be 1–20')
        if row['status']=='awaiting_approval':
            if approval is None:return row
            row['approval']='approved' if approval else 'rejected';row['status']='ready' if approval else 'rejected'
            row['events'].append({'type':row['approval'],'at':time.time()});row['updated']=time.time();row=self.db.save(row)
            if not approval:return row
        elif approval is not None:raise ValueError('Run does not need approval')
        d=dict(row['request']);d['tickers']=tuple(d['tickers']);request=Request(**d)
        advance=stepper(self.agent,request,self.runtime,self.workers)
        for _ in range(max_steps):
            begun=time.perf_counter();state=advance(row['state']);row['active_ms']+=(time.perf_counter()-begun)*1000
            row['state']=state;row['updated']=time.time();row['metrics']=metrics(state,row['active_ms'])
            row['events'].append({'type':'checkpoint','step':state['step'],'at':time.time(),'tool_calls':len(state['trace'])})
            if state['done']:
                report=self.agent.finalize(state,request,self.runtime,time.perf_counter())
                report['run_id']=id;report['observability'].update(row['metrics']);report['observability']['duration_ms']=row['metrics']['active_duration_ms']
                row['report']=report;row['status']='completed'
            else:row['status']='ready'
            row=self.db.save(row)
            if row['status']=='completed':break
        return row

def public_run(row):
    """API returns only summary/verified report; intermediate claims remain internal."""
    return {k:row[k] for k in ('id','session','version','status','approval','request','metrics','report','events','created','updated')}
