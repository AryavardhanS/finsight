import unittest, copy, tempfile, csv
from pathlib import Path
from decimal import Decimal
from unittest.mock import patch
from finsight.store import Store, DATA, MissingEvidence
from finsight.engine import Engine, verify_report, evaluate
from finsight.agent import Agent,Request
from finsight.sec import normalize
from finsight.cli import markdown

class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.store=Store()
    def test_snapshot(self): self.assertEqual(len(self.store.facts),114); self.assertEqual(self.store.tickers,['AMZN','GOOGL','META'])
    def test_cutoff(self): self.assertEqual(self.store.get('GOOGL','revenue',2023,'2024-06-30').filed,'2024-01-31')
    def test_later_version(self): self.assertEqual(self.store.get('GOOGL','revenue',2023,'2025-02-07').filed,'2025-02-05')
    def test_no_future(self):
        with self.assertRaises(MissingEvidence): self.store.get('META','revenue',2024,'2025-01-29')
    def test_revenue(self): self.assertEqual(Engine(self.store,'2025-02-07').metric('GOOGL',2024,'revenue')['value'],'350018.00')
    def test_fcf_gross(self): self.assertEqual(Engine(self.store,'2025-02-07').metric('AMZN',2024,'fcf')['value'],'32878.00')
    def test_negative_prior_growth(self):
        with self.assertRaises(MissingEvidence): Engine(self.store,'2025-02-07').metric('AMZN',2023,'net_income_growth')
    def test_reconcile(self):
        for t in self.store.tickers:
            for y in (2023,2024):
                self.assertEqual(Engine(self.store,'2025-02-07').reconcile(t,y)['checks'],{'income_residual':True,'balance_residual':True})
    def test_missing_balance(self):
        r=Engine(self.store,'2025-02-07').reconcile('GOOGL',2022); self.assertTrue(r['gaps']); self.assertNotIn('balance_residual',r['checks'])
    def test_earnings_followup(self):
        r=Agent(self.store).run(Request(('GOOGL',)))
        self.assertEqual([x['tool'] for x in r['results']],['earnings','notes']); self.assertTrue(r['results'][1]['notes'])
    def test_revisions_same(self):
        r=Engine(self.store,'2025-02-07').revisions('GOOGL',2023); self.assertEqual(r['comparable_metrics'],5); self.assertEqual(r['changes'],[])
    def test_revisions_unavailable(self): self.assertEqual(Engine(self.store,'2025-02-07').revisions('AMZN',2023)['comparable_metrics'],0)
    def test_synthetic_revision(self):
        # Change one historical fact in a temporary test fixture, never in the real dataset.
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.csv'
            with (DATA/'facts.csv').open(newline='') as f: rows=list(csv.DictReader(f))
            for row in rows:
                if row['ticker']=='GOOGL' and row['year']=='2023' and row['metric']=='revenue' and row['filed']=='2024-01-31':
                    row['value']='307000'
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            s=Store(p); r=Engine(s,'2025-02-07').revisions('GOOGL',2023)
            self.assertEqual(r['changes'][0]['difference'],'394')
            self.assertTrue(verify_report([r],s,'2025-02-07')['passed'])
    def test_scenario(self):
        r=Engine(self.store,'2025-02-07').scenario('META',2024,0,0,25)
        self.assertEqual({x['label']:x['value'] for x in r['claims']}['scenario_net_income'],'62360.00')
    def test_tampered_value(self):
        result=Engine(self.store,'2025-02-07').profile('META',2024)
        result['claims'][0]['value']='9.99';self.assertFalse(verify_report([result],self.store,'2025-02-07')['passed'])
    def test_tampered_citation(self):
        result=Engine(self.store,'2025-02-07').profile('META',2024)
        result['claims'][0]['evidence']=[]; self.assertFalse(verify_report([result],self.store,'2025-02-07')['passed'])
    def test_future_formula(self):
        c=Engine(self.store,'2025-02-07').metric('AMZN',2024,'revenue')
        with self.assertRaises(ValueError): evaluate(c['formula'],self.store,'2024-12-31')
    def test_request_invalid(self):
        with self.assertRaises(ValueError): Agent(self.store).run(Request(('FAKE',)))
    def test_compare_requires_two(self):
        with self.assertRaises(ValueError): Agent(self.store).run(Request(('META',),objective='compare'))
    def test_planner_fallback(self):
        class Invalid:
            def choose(self,*args): return 'execute_shell'
        r=Agent(self.store,Invalid()).run(Request(('META',),objective='overview'))
        self.assertEqual(r['mode'],'ollama_with_fallback');self.assertTrue(r['verification']['passed']);self.assertNotIn('execute_shell',[x['action'] for x in r['trace']])
    def test_model_optional_followup(self):
        class MockPlanner:
            def choose(self,request,options,results):
                return 'reconcile:META' if 'reconcile:META' in options else ('finish' if 'finish' in options else options[0])
        r=Agent(self.store,MockPlanner()).run(Request(('META',),objective='overview'))
        self.assertEqual([t['action'] for t in r['trace']],['profile:META','reconcile:META'])
    def test_markdown(self): self.assertIn('https://www.sec.gov/',markdown(Agent(self.store).run(Request(('META',)))))
    def test_partial(self):
        r=Agent(self.store).run(Request(('META',),year=2024,as_of='2024-12-31',objective='overview')); self.assertEqual(r['status'],'verified_partial');self.assertEqual(r['verification']['verified_claims'],0)
    def test_importer(self):
        r={'start':'2024-01-01','end':'2024-12-31','filed':'2025-01-30','val':10000000,'form':'10-K','accn':'0000000001-25-000001'}
        doc={'cik':1,'entityName':'Fixture','facts':{'us-gaap':{'RevenueFromContractWithCustomerExcludingAssessedTax':{'units':{'USD':[r,dict(r,start='2024-10-01',val=5),dict(r,form='10-Q',val=6)]}}}}}
        facts,rejects=normalize(doc,'TEST');self.assertEqual(len(facts),1);self.assertEqual(facts[0].value,Decimal(10)); self.assertFalse(rejects)
        doc['facts']['us-gaap']['RevenueFromContractWithCustomerExcludingAssessedTax']['units']['USD'].append(dict(r,val=20000000))
        facts,rejects=normalize(doc,'TEST'); self.assertEqual(facts,[]);self.assertEqual(len(rejects),1)

class APITests(unittest.TestCase):
    def test_api(self):
        from fastapi.testclient import TestClient
        from finsight.api import app
        client=TestClient(app)
        self.assertEqual(client.get('/').status_code,200)
        self.assertEqual(client.get('/api/dataset').json()['facts'],114)
        r=client.post('/api/research',json={'tickers':['META'],'objective':'earnings'});self.assertEqual(r.status_code,200);self.assertTrue(r.json()['verification']['passed'])
        self.assertEqual(client.post('/api/research',json={'tickers':['UNKNOWN']}).status_code,422)

if __name__=='__main__': unittest.main()
