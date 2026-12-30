"""Local FastAPI research dashboard. Start with uvicorn finsight.api:app."""
from pathlib import Path
import os
from .corpus import Corpus,load_chunks
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from .agent import Agent, Request, OllamaPlanner
from .store import Store,DATA

app=FastAPI(title="FinSight",version="0.2.0")
store=Store(os.environ.get("FINSIGHT_FACTS",str(DATA/"facts.csv")))
corpus=Corpus(load_chunks(os.environ.get("FINSIGHT_CORPUS")))
class Research(BaseModel):
    tickers: list[str]=Field(min_length=1,max_length=5)
    year: int=2024
    as_of: str="2025-02-07"
    objective: Literal['overview','earnings','compare','revisions','reconcile','scenario','model','research']="earnings"
    question: str=Field(default="",max_length=2000)
    mode: Literal['deterministic','ollama']="deterministic"
    revenue_change: float=-10
    expense_change: float=5
    marginal_tax: float=25
    capex_change: float=0
    depreciation_pct: float=60
    working_capital_pct: float=10
    runtime: Literal["python","langgraph"]="python"

@app.get("/",response_class=HTMLResponse)
def index(): return Path(__file__).with_name("static").joinpath("index.html").read_text()

@app.get("/api/dataset")
def dataset(): return {"tickers":store.tickers,"facts":len(store.facts),"years":sorted({x.year for x in store.facts}),"latest_filing":max(x.filed for x in store.facts)}

@app.post("/api/research")
def research(data: Research):
    d=data.model_dump(); mode=d.pop("mode"); runtime=d.pop("runtime"); d['tickers']=tuple(t.upper() for t in d['tickers'])
    try: return Agent(store,OllamaPlanner() if mode=='ollama' else None,corpus).run(Request(**d),runtime=runtime)
    except ValueError as e: raise HTTPException(422,str(e)) from e
