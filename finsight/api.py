"""FastAPI local dashboard, durable authenticated research and health checks."""
from pathlib import Path
import os,secrets
from typing import Literal
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from .corpus import Corpus,load_chunks
from .retrieval import MiniLMEmbeddings
from .agent import Agent, Request, OllamaPlanner
from .store import Store,DATA
from .production import RunStore,DurableAgent,RunConflict,RunMissing,public_run

app=FastAPI(title="FinSight",version="0.3.0")
store=Store(os.environ.get("FINSIGHT_FACTS",str(DATA/"facts.csv")))
embedding_dir=os.environ.get("FINSIGHT_MINILM")
corpus=Corpus(load_chunks(os.environ.get("FINSIGHT_CORPUS")),MiniLMEmbeddings(embedding_dir) if embedding_dir else None)
if os.environ.get("FINSIGHT_REQUIRE_AUTH")=="1" and len(os.environ.get("FINSIGHT_API_KEY",""))<24:
    raise RuntimeError("FINSIGHT_REQUIRE_AUTH needs a secret API key of at least 24 characters")

class Research(BaseModel):
    tickers: list[str]=Field(min_length=1,max_length=5)
    year: int=2024
    as_of: str="2025-02-07"
    objective: Literal['overview','earnings','compare','revisions','reconcile','scenario','model','research','forecast','dcf','audit']="earnings"
    question: str=Field(default="",max_length=2000)
    mode: Literal['deterministic','ollama']="deterministic"
    revenue_change: float=-10
    expense_change: float=5
    marginal_tax: float=25
    capex_change: float=0
    depreciation_pct: float=60
    working_capital_pct: float=10
    forecast_years:int=Field(default=5,ge=1,le=5)
    forecast_growth:float=8
    forecast_expenses:float=6
    forecast_capex:float=5
    wacc:float=10
    terminal_growth:float=3
    runtime: Literal["python","langgraph"]="python"

class DurableResearch(Research):
    session: str=Field(default="default",pattern=r'^[A-Za-z0-9_-]{1,64}$')
    workers:int=Field(default=4,ge=1,le=5)
    require_approval:bool=True

class Resume(BaseModel):
    approval:bool|None=None
    max_steps:int=Field(default=20,ge=1,le=20)

def authorize(x_api_key:str|None=Header(default=None)):
    secret=os.environ.get("FINSIGHT_API_KEY")
    if secret and (x_api_key is None or not secrets.compare_digest(x_api_key,secret)):
        raise HTTPException(401,"Missing or invalid API key")
    if not secret and os.environ.get("FINSIGHT_REQUIRE_AUTH")=="1":raise HTTPException(503,"Authentication is not configured")

def authorize_persistent(x_api_key:str|None=Header(default=None)):
    if not os.environ.get("FINSIGHT_API_KEY"):raise HTTPException(503,"Set FINSIGHT_API_KEY to enable persistent sessions")
    authorize(x_api_key)

def agent_for(mode):
    planner=OllamaPlanner(os.environ.get('FINSIGHT_OLLAMA_MODEL','qwen2.5:7b'),os.environ.get('FINSIGHT_OLLAMA_URL','http://127.0.0.1:11434')) if mode=='ollama' else None
    return Agent(store,planner,corpus)

def request_for(d):
    d=dict(d); d['tickers']=tuple(t.upper() for t in d['tickers']);return Request(**d)

def database():return RunStore(os.environ.get('FINSIGHT_RUN_DB','reports/runs.db'))

@app.get("/",response_class=HTMLResponse)
def index(): return Path(__file__).with_name("static").joinpath("index.html").read_text()

@app.get("/health")
def health():return {"status":"ok","version":"0.3.0"}

@app.get("/api/dataset")
def dataset(): return {"tickers":store.tickers,"facts":len(store.facts),"years":sorted({x.year for x in store.facts}),"latest_filing":max(x.filed for x in store.facts)}

@app.post("/api/research",dependencies=[Depends(authorize)])
def research(data: Research):
    d=data.model_dump();mode=d.pop("mode");runtime=d.pop("runtime")
    try:return agent_for(mode).run(request_for(d),runtime=runtime)
    except ValueError as e:raise HTTPException(422,str(e)) from e

@app.post("/api/runs",dependencies=[Depends(authorize_persistent)])
def create_run(data:DurableResearch):
    d=data.model_dump();mode=d.pop('mode');runtime=d.pop('runtime');workers=d.pop('workers');session=d.pop('session');approval=d.pop('require_approval')
    try:return public_run(DurableAgent(agent_for(mode),database(),runtime,workers).start(request_for(d),session,approval))
    except ValueError as e:raise HTTPException(422,str(e)) from e

@app.get("/api/runs/{id}",dependencies=[Depends(authorize_persistent)])
def get_run(id:str):
    try:return public_run(database().load(id))
    except RunMissing as e:raise HTTPException(404,"Run not found") from e

@app.post("/api/runs/{id}/resume",dependencies=[Depends(authorize_persistent)])
def resume_run(id:str,data:Resume):
    db=database()
    try:
        row=db.load(id);mode='deterministic' if row['planner']=='deterministic' else 'ollama'
        return public_run(DurableAgent(agent_for(mode),db,row['runtime'],row['workers']).resume(id,data.approval,data.max_steps))
    except RunMissing as e:raise HTTPException(404,"Run not found") from e
    except RunConflict as e:raise HTTPException(409,str(e)) from e
    except ValueError as e:raise HTTPException(422,str(e)) from e

@app.get("/api/sessions/{session}/runs",dependencies=[Depends(authorize_persistent)])
def session_runs(session:str):
    try:return database().history(session)
    except ValueError as e:raise HTTPException(422,str(e)) from e
