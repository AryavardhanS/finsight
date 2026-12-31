import copy,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from finsight.agent import Agent,Request
from finsight.production import DurableAgent,RunStore,RunConflict
from finsight.store import DATA,Store
from finsight.engine import verify_report
from finsight.analytics import forecast
from finsight.engine import Engine
from evaluation.retrieval import evaluate
from evaluation.finqa import run
from test_extensions import example,MockClient

class ProductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.store=Store(DATA/'market_facts.csv')
    def test_market_dataset(self):
        manifest=json.loads((DATA/'market_facts.manifest.json').read_text())
        self.assertGreaterEqual(len(self.store.tickers),50)
        self.assertEqual(len(self.store.facts),manifest['total_facts'])
        self.assertEqual(len(self.store.tickers),manifest['company_count'])
        import hashlib
        self.assertEqual(hashlib.sha256((DATA/'market_facts.csv').read_bytes()).hexdigest(),manifest['csv_sha256'])
    def test_dcf_five_years(self):
        r=Agent(self.store).run(Request(('META',),as_of='2025-03-01',objective='dcf'),runtime='langgraph')
        self.assertTrue(r['verification']['passed']);self.assertEqual(r['verification']['verified_claims'],80)
        self.assertTrue(all(r['results'][0]['checks'].values()))
        self.assertEqual(len(r['results'][0]['checks']),11)
        self.assertIn('illustrative_enterprise_value',[c['label'] for c in r['results'][0]['claims']])
    def test_dcf_guard(self):
        with self.assertRaises(ValueError):Agent(self.store).run(Request(('META',),objective='dcf',wacc=3,terminal_growth=3))
    def test_forecast_tamper(self):
        r=Agent(self.store).run(Request(('META',),as_of='2025-03-01',objective='forecast'))
        r['results'][0]['claims'][1]['value']='0.00'
        self.assertFalse(verify_report(r['results'],self.store,'2025-03-01')['passed'])
    def test_audit_real(self):
        for t in self.store.tickers:
            r=Agent(self.store).run(Request((t,),year=2023,as_of='2026-01-01',objective='audit'))
            if r['results'][0]['changes']:
                self.assertTrue(r['verification']['passed'])
                tampered=copy.deepcopy(r['results']);tampered[0]['changes'][0]['absolute_change_pct']='9999'
                self.assertFalse(verify_report(tampered,self.store,'2026-01-01')['passed'])
                break
        else:self.fail('No real cross-filing revisions found')
    def test_pause_resume_parallel(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.db';agent=Agent(self.store);d=DurableAgent(agent,RunStore(path))
            r=d.start(Request(('META','TSLA'),as_of='2025-03-01',objective='dcf'),session='portfolio')
            self.assertEqual(r['status'],'awaiting_approval');self.assertEqual(r['state']['step'],0)
            r=d.resume(r['id'],True,max_steps=1);self.assertEqual(r['status'],'ready');self.assertEqual(r['metrics']['parallel_tool_calls'],2)
            d=DurableAgent(agent,RunStore(path));r=d.resume(r['id'])
            self.assertEqual(r['status'],'completed');self.assertEqual(r['report']['verification']['verified_claims'],160)
            self.assertTrue(r['report']['verification']['passed'])
            self.assertEqual(r['report']['observability']['duration_ms'],r['metrics']['active_duration_ms'])
            self.assertEqual(d.db.history('portfolio')[0]['id'],r['id'])
            self.assertEqual(d.resume(r['id'])['version'],r['version'])
    def test_reject_and_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=RunStore(Path(tmp)/'run.db');d=DurableAgent(Agent(self.store),db)
            r=d.start(Request(('META',),objective='forecast'));r=d.resume(r['id'],False)
            self.assertEqual(r['status'],'rejected');self.assertEqual(r['state']['step'],0)
            r=d.start(Request(('META',),objective='forecast'))
            with self.assertRaises(RunConflict):DurableAgent(Agent(Store()),db).resume(r['id'],True)
    def test_optimistic_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=RunStore(Path(tmp)/'run.db');d=DurableAgent(Agent(),db)
            r=d.start(Request(('META',),objective='model'));a=db.load(r['id']);b=db.load(r['id'])
            db.save(a)
            with self.assertRaises(RunConflict):db.save(b)
    def test_api_auth_and_approval(self):
        from fastapi.testclient import TestClient
        from finsight.api import app
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'FINSIGHT_API_KEY':'test-token-authorization-123','FINSIGHT_RUN_DB':str(Path(tmp)/'run.db')}):
            client=TestClient(app);h={'X-API-Key':os.environ['FINSIGHT_API_KEY']}
            payload={'tickers':['META'],'objective':'dcf','runtime':'langgraph','session':'p1'}
            self.assertEqual(client.post('/api/runs',json=payload).status_code,401)
            self.assertEqual(client.post('/api/research',json=payload).status_code,401)
            r=client.post('/api/runs',json=payload,headers=h);self.assertEqual(r.status_code,200,r.text)
            data=r.json();self.assertEqual(data['status'],'awaiting_approval')
            id=data['id'];self.assertEqual(client.get('/api/runs/'+id).status_code,401)
            r=client.post('/api/runs/'+id+'/resume',json={'approval':True},headers=h)
            self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()['status'],'completed')
            self.assertTrue(r.json()['report']['verification']['passed'])
            self.assertEqual(client.get('/api/sessions/p1/runs',headers=h).json()[0]['id'],id)
    def test_retrieval_scoring(self):
        e=example();e['qa']['gold_inds']={'table_1':'ignored'}
        r=evaluate([e],k=2)
        self.assertEqual(r['metrics']['bm25']['recall_at_k'],1)
    def test_shard_aggregation(self):
        from evaluation.aggregate import aggregate
        base={'dataset_sha256':'sample','dataset_total':2,'seed':42,'top_k':5,'context_chars':1800,'model':'fixture','metric':'match','shard_count':2,'sample_count':1,'results':{'direct':{} }}
        a={**base,'shard_index':0,'cases':[{'id':'a','mode':'direct','correct':True,'prediction':'1','latency_ms':5}]}
        b={**base,'shard_index':1,'cases':[{'id':'b','mode':'direct','correct':False,'prediction':None,'latency_ms':7}]}
        self.assertEqual(aggregate([a,b])['results']['direct']['accuracy_pct'],50.0)
        with self.assertRaises(ValueError):aggregate([a])
    def test_finqa_resume(self):
        e=example();a=run([e],MockClient(),['direct'])
        b=run([e],MockClient(),['direct','rag'],resume_cases=a['cases'])
        self.assertEqual(len(b['cases']),2);self.assertEqual(b['results']['rag']['correct'],1)

if __name__=='__main__':unittest.main()
