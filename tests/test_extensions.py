import json,unittest,tempfile
from pathlib import Path
from decimal import Decimal
from finsight.agent import Agent,Request
from finsight.store import Store,DATA
from finsight.corpus import Corpus,parse_html,load_chunks
from finsight.retrieval import HybridRetriever,Document,finqa_documents
from finsight.engine import Engine,verify_report
from evaluation.finqa import execute,score,parse,agent_answer,run,official_tokens

def example():
    return {'id':'fixture-1','pre_text':['This reporting period covers the year.'], 'post_text':[],
            'table':[['Metric','2023','2024'],['Revenue','100','120'],['Operating expenses','60','70']],
            'qa':{'question':'What was the revenue growth?','exe_ans':0.2,'program':'subtract(120, 100), divide(#0, 100)','gold_inds':{'table_1':'secret'}}}
class MockClient:
    label='mock-not-an-llm'
    def complete(self,system,user,schema,max_tokens):
        if 'program' in schema['properties']:return {'program':'subtract(120, 100), divide(#0, 100)'}
        return {'answer':'0.2'}
class Extended(unittest.TestCase):
    def test_expanded_real(self):
        s=Store(DATA/'expanded_facts.csv');self.assertEqual(len(s.facts),992);self.assertEqual(s.tickers,['AMZN','GOOGL','META','NFLX','TSLA'])
    def test_graph_parity(self):
        a=Agent();q=Request(('GOOGL','META'),objective='earnings')
        plain=a.run(q);graph=a.run(q,runtime='langgraph')
        self.assertEqual(plain['results'],graph['results']);self.assertEqual(plain['verification'],graph['verification']);self.assertEqual(graph['runtime'],'langgraph')
    def test_graph_mock_adaptive(self):
        class Mock:
            def choose(self,request,options,results):
                return 'reconcile:META' if 'reconcile:META' in options else 'finish' if 'finish' in options else options[0]
        r=Agent(planner=Mock()).run(Request(('META',),objective='overview'),runtime='langgraph')
        self.assertEqual([x['action'] for x in r['trace']],['profile:META','reconcile:META'])
    def test_linked_model(self):
        r=Engine(Store(),'2025-02-07').model('META',2024,-10,5,25)
        self.assertTrue(all(r['checks'].values()));self.assertEqual(len(r['claims']),18);self.assertTrue(verify_report([r],Store(),'2025-02-07')['passed'])
    def test_derived_expenses(self):
        s=Store(DATA/'expanded_facts.csv');r=Engine(s,'2025-03-01').model('TSLA',2024,-10,5,25)
        self.assertIn('derived',r['assumptions']['base_expense_source']);self.assertTrue(all(r['checks'].values()))
    def test_model_missing(self):
        r=Agent().run(Request(('META',),year=2022,objective='model'));self.assertEqual(r['status'],'verified_partial')
    def test_retrieval_ranking(self):
        d=[Document('1','Operating cash flow and capital expenditures are growing',{}),Document('2','Board composition and elections',{})]
        self.assertEqual(HybridRetriever(d).search('capital expenditures cash flow')[0].id,'1')
    def test_filing_chunks_cutoff(self):
        h=b'<h2>Item 7. Management discussion</h2><p>Capital spending for servers increased.</p><script>alert(1)</script>'
        rows=parse_html(h,'META','2025-01-30','0001326801-25-000017','https://www.sec.gov/Archives/edgar/data/1326801/test.htm',2024)
        self.assertTrue(rows);c=Corpus(rows)
        self.assertFalse(c.search('META',2024,'2025-01-29','capital spending'))
        self.assertTrue(c.search('META',2024,'2025-01-30','capital spending'));self.assertNotIn('alert(1)',str(rows))
    def test_research_document_validation(self):
        h=b'<p>Capital expenditure on servers was discussed in the annual report.</p>'
        corpus=Corpus(parse_html(h,'META','2025-01-30','0001326801-25-000017','https://www.sec.gov/Archives/edgar/data/1326801/test.htm',2024))
        r=Agent(corpus=corpus).run(Request(('META',),objective='research',question='capital expenditure'),runtime='langgraph')
        self.assertTrue(r['verification']['passed']);self.assertTrue(r['results'][1]['documents'])
    def test_finqa_no_gold_leak(self):
        self.assertNotIn('secret',str(finqa_documents(example())))
    def test_finqa_execution(self):
        self.assertEqual(execute('subtract(120, 100), divide(#0, 100)',example()['table']),Decimal('.2'))
        self.assertEqual(execute('table_sum(Revenue, none)',example()['table']),Decimal(220))
        self.assertEqual(execute('greater(120, 100)',example()['table']),'yes')
        self.assertTrue(score('20%',.2));self.assertFalse(score('20',.2))
    def test_finqa_invalid_programs(self):
        for p in ('__import__(1,2)','divide(1,0)','add(#0,1)','add(999,1)'):
            with self.assertRaises((ValueError,ArithmeticError)):execute(p,example()['table'],'100 120 1')
    def test_finqa_agent_grounding(self):
        e=example();d=finqa_documents(e);v,program,ids,attempts,error=agent_answer(MockClient(),e,HybridRetriever(d),d,3)
        self.assertEqual(Decimal(v),Decimal('.2'));self.assertFalse(error);self.assertEqual(attempts,1)
        self.assertEqual(official_tokens(program),['subtract(','120','100',')','divide(','#0','100',')','EOF'])
    def test_finqa_three_modes(self):
        report=run([example()],MockClient(),['direct','rag','agent'])
        self.assertEqual([r['correct'] for r in report['results'].values()],[1,1,1])
        self.assertEqual(report['model'],'mock-not-an-llm')
if __name__=='__main__':unittest.main()
