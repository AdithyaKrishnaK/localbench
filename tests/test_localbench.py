import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from localbench.evals.suites import load, calibration, DATA
from localbench.evals.grading import grade, code_test, Incident
from localbench.evals.agent import evaluate
from localbench.inferences.transport import HTTPWorker, JSONLWorker, request, response
from localbench.runtime import sandbox_command, config
from localbench import report
import oracles


class SuiteTests(unittest.TestCase):
    def test_frozen_splits(self):
        easy,d1=load('level01');score,digest=load('level02');cal,_=load('level02','cal')
        self.assertEqual((len(easy),len(score),len(cal)),(20,40,12))
        self.assertEqual(digest,'e16b1a02e2908f3ec5fe6137b1c2c09ce2a8dd6b20099d33a6b268158506d27a')
        self.assertFalse({r['id'] for r in score}&{r['id'] for r in cal})
        self.assertEqual(len(calibration()[0]),10)

    def test_level_registry_rejects_unknown_or_path(self):
        for level in ['../level01','level99','level01.jsonl']:
            with self.assertRaises(ValueError):load(level)

    def test_all_level02_oracles_and_bad_answers(self):
        score,_=load('level02');cal,_=load('level02','cal')
        for row in score+cal:
            with self.subTest(task=row['id']):
                if row['category']=='agent':
                    agent=Incident(row)
                    self.assertIsNone(agent.step('bad')[0]);self.assertEqual(agent.errors,1)
                    self.assertEqual(agent.step('{"op":"done"}')[0],'wrong')
                    def fix(name):
                        if name in agent.seen:return
                        state=json.loads(agent.step(json.dumps(dict(op='inspect',service=name)))[1])
                        for dep in state['dependencies']:fix(dep)
                        if not state['healthy']:
                            self.assertEqual(agent.step(json.dumps(dict(op='fix',service=name,version=state['version'],owner=state['owner'])))[1],'restored')
                    fix(row['start']);self.assertEqual(agent.step('{"op":"done"}')[0],'correct')
                else:
                    if row['category'] in ('coding','debug'):
                        source=inspect.getsource(getattr(oracles,row['id'])).replace('def '+row['id']+'(', 'def solve(')
                        source=source.replace('list(map(int, s))','[int(c) for c in s]')
                        if row['category']=='debug':self.assertNotEqual(grade(row,row['prompt'].split('Buggy source:\n')[1]),'correct')
                        bad='def solve(x): return -777'
                    else:
                        source=row['answer'] if isinstance(row['answer'],str) else json.dumps(row['answer']);bad='invalid'
                    self.assertEqual(grade(row,source),'correct')
                    self.assertNotEqual(grade(row,bad),'correct')

    def test_level01_semantics(self):
        rows,_=load('level01')
        for row in rows:
            group=row['category'];key=row['id'].split('-',1)[1]
            if group=='format':text={'0':'AMBER;BLUE;RED','1':'[65,52,39,26,13]','2':'One two three four five sunshine'}[key]
            elif group=='tool':text=json.dumps([{'name':'lookup','arguments':{'city':'Paris','day':'tomorrow'}},{'name':'order','arguments':{'product':'apples','quantity':7}}][int(key)])
            else:text=row['answer']
            self.assertEqual(grade(row,text),'correct',row['id'])
        self.assertNotEqual(grade(rows[0],'EXTRA '+rows[0]['answer']),'correct')

    def test_malicious_candidates_rejected_in_sandbox(self):
        for text in ['import os\ndef solve(x): return x','def solve(x): return x.__class__','def solve(x): return open("sentinel","w")','def solve(x): return eval(x)','@print\ndef solve(x): return x','def solve(x):\n def nested(): return x\n return nested()']:
            self.assertEqual(code_test(text,[[1,1]]),'invalid')
        self.assertFalse(Path('sentinel').exists())

    def test_direct_judge_refuses_host_and_optimized(self):
        judge=DATA.parent/'judge.py'
        result=subprocess.run([sys.executable,'-I','-S',str(judge)],input='["def solve(x): return x", [[1,1]]]',text=True,env={},capture_output=True)
        self.assertEqual(result.returncode,2)
        result=subprocess.run([sys.executable,'-O','-I','-S',str(judge)],input='',text=True,env={'SANDBOX_RUNTIME':'1','LOCALBENCH_SANDBOX':'1'},capture_output=True)
        self.assertEqual(result.returncode,2)

    def test_imported_judge_refuses_without_marker(self):
        from localbench.evals import judge
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(RuntimeError,'SRT'):judge.run()

    def test_eval_cap_and_seed(self):
        rows,_=load('level02','cal');row=rows[0]
        def ask(req):
            self.assertEqual(req['seed'],721123)
            self.assertEqual(req['limit'],2048)
            return dict(task=req['id'],answer=str(row['answer']),generated=2,elapsed=2,ttft=.1,finish='length')
        result=evaluate(row,0,0,ask)
        self.assertEqual(result['status'],'truncated');self.assertEqual(result['metrics']['correct'],0)


class TransportTests(unittest.TestCase):
    def setUp(self):self.req=dict(id='test',prompt='Reply OK',limit=10,seed=721123)
    def test_validation(self):
        for change in [dict(limit=True),dict(seed=0),dict(prompt=''),dict(shell='bad')]:
            with self.assertRaises(ValueError):request(dict(self.req,**change))
        good=dict(task='test',answer='OK',generated=2,elapsed=1,finish='stop')
        self.assertIsNone(response(good,self.req)['ttft'])
        for change in [dict(task='wrong'),dict(answer=[]),dict(elapsed=float('nan')),dict(generated=11),dict(finish='tool_calls'),dict(tokens=[1,2],finish=None)]:
            with self.assertRaises(ValueError):response(dict(good,**change),self.req)

    def test_mock_http(self):
        class Reply:
            headers={'x-muse-inference-timings':'{"ttft_ms":10}'}
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,n):return json.dumps(dict(usage=dict(completion_tokens=2,prompt_tokens=3),choices=[dict(message=dict(content='OK'),finish_reason='stop')])).encode()
        worker=HTTPWorker('http://127.0.0.1:18473/v1/');worker.model='mock'
        with patch.object(worker.client,'open',return_value=Reply()) as op:
            result=worker.ask(self.req)
            payload=json.loads(op.call_args.args[0].data)
            self.assertEqual(payload['seed'],self.req['seed']);self.assertEqual(result['answer'],'OK');self.assertEqual(result['ttft'],.01)
        with self.assertRaises(ValueError):HTTPWorker('https://example.com/v1/')

    def test_jsonl_worker(self):
        program='import json,sys\nfor line in sys.stdin:\n r=json.loads(line);print(json.dumps(dict(task=r["id"],answer="OK",generated=2,elapsed=1,finish="stop")),flush=True)'
        with tempfile.TemporaryFile() as err:
            worker=JSONLWorker([sys.executable,'-u','-c',program],err,timeout=2)
            try:self.assertEqual(worker.ask(self.req)['answer'],'OK')
            finally:worker.close()

    def test_no_srt_fallback(self):
        with patch('localbench.runtime.shutil.which',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'No host fallback'):
                sandbox_command('anything',[],'.')


class ReportTests(unittest.TestCase):
    def make_run(self,path,passes=1):
        rows,digest=load('level01')
        (path/'run.json').write_text(json.dumps(dict(operation='eval',level='level01',split='score',passes=passes)))
        records=[]
        for trial in range(passes):
            for i,r in enumerate(rows):
                req=dict(seed=721123+trial*10000+i*100,limit=r['limit'],sampling='greedy')
                records.append(dict(id=r['id'],trial=trial,digest=digest,status='wrong',metrics=dict(tokens=2,seconds=2,steps=1,decode_s=1),trace=[dict(request=req,result=dict(generated=2,ttft=1,elapsed=2))]))
        (path/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    def test_report_paired_and_incomplete(self):
        with tempfile.TemporaryDirectory() as root:
            a=Path(root)/'a';b=Path(root)/'b';a.mkdir();b.mkdir();self.make_run(a);self.make_run(b)
            self.assertEqual(report.analyze(a)['cases'],20)
            paired=report.compare([a,b]);self.assertEqual(list(paired['paired_accuracy_pp_95'].values())[0],[0,0,0])
            meta=json.loads((a/'run.json').read_text());meta['passes']=3;(a/'run.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'incomplete'):report.analyze(a)
    def test_safety(self):
        for summary in [dict(transport_errors=1,peak_tree_rss_bytes=1,system_swap_growth_bytes=0),dict(transport_errors=0,peak_tree_rss_bytes=None,system_swap_growth_bytes=0),dict(transport_errors=0,peak_tree_rss_bytes=37e9,system_swap_growth_bytes=0)]:
            with self.assertRaises(ValueError):report.safety(summary)
        self.assertTrue(report.safety(dict(transport_errors=0,peak_tree_rss_bytes=1,system_swap_growth_bytes=0)))

if __name__=='__main__':unittest.main()
