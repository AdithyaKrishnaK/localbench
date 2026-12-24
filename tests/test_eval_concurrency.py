"""Concurrent eval protocol tests. CPU-only; the suite runs entirely in SRT."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from localbench.evals import agent
from localbench.evals.shards import merge,partition
from localbench.evals.suites import load
from localbench import eval_concurrency,report
from localbench.eval_safety import MemoryGate


class ShardTests(unittest.TestCase):
    def test_canonical_partitions_cover_once(self):
        rows,_=load('level02')
        for count in (1,2,3,4):
            selected=[idx for lane in range(count) for idx,row in partition(rows,lane,count)]
            self.assertEqual(sorted(selected),list(range(40)))
        for index,count in ((-1,3),(3,3),(0,0),(0,5)):
            with self.assertRaises(ValueError):partition(rows,index,count)

    def make_shards(self,directory,passes=3):
        rows,digest=load('level02')
        def fake(req):
            return dict(task=req['id'],answer='0',generated=2,elapsed=.2,ttft=.1,finish='stop')
        for lane in range(3):
            target=directory/f'shard-{lane}';target.mkdir()
            argv=['agent','eval','--level','level02','--split','score','--passes',str(passes),'--shard-index',str(lane),'--shard-count','3','--output',str(target/'results.jsonl')]
            with patch.object(sys,'argv',argv),patch.object(agent,'ask',side_effect=fake):agent.main()
        return rows,digest

    def test_three_lanes_three_passes_merge_120_preserves_seeds(self):
        with tempfile.TemporaryDirectory() as root:
            directory=Path(root);rows,digest=self.make_shards(directory)
            self.assertEqual(merge(directory,'level02','score',3,3),120)
            records=report.records(directory/'results.jsonl')
            self.assertEqual([(r['trial'],r['id']) for r in records],[(trial,row['id']) for trial in range(3) for row in rows])
            for record in records:
                idx=next(i for i,r in enumerate(rows) if r['id']==record['id'])
                self.assertEqual(record['shard_index'],idx%3)
                self.assertGreaterEqual(record['metrics']['task_latency_seconds'],0)
                for turn,item in enumerate(record['trace']):self.assertEqual(item['request']['seed'],721123+record['trial']*10000+idx*100+turn)
            metadata=dict(operation='eval',level='level02',split='score',passes=3,concurrency=3,eval_wall_seconds=9.0)
            (directory/'run.json').write_text(json.dumps(metadata))
            summary=report.analyze(directory)
            self.assertEqual([p['cases'] for p in summary['per_pass']],[40,40,40])
            self.assertEqual(summary['task_latency_basis'],'task_wall')
            self.assertEqual(summary['task_latency_measured_cases'],120)
            self.assertEqual(summary['aggregate_throughput_tokens_s'],summary['tokens']/9)
            with self.assertRaises(FileExistsError):merge(directory,'level02','score',3,3)

    def test_bad_shards_never_create_final(self):
        rows,digest=load('level02')
        for problem in ('missing','duplicate','seed','membership'):
            with self.subTest(problem=problem),tempfile.TemporaryDirectory() as root:
                directory=Path(root);self.make_shards(directory,passes=1)
                path=directory/'shard-0'/'results.jsonl';records=report.records(path)
                if problem=='missing':records.pop()
                elif problem=='duplicate':records.append(records[0])
                elif problem=='seed':records[0]['trace'][0]['request']['seed']+=1
                else:records[0]['shard_index']=1
                path.write_text(''.join(json.dumps(r)+'\n' for r in records))
                with self.assertRaises(ValueError):merge(directory,'level02','score',1,3)
                self.assertFalse((directory/'results.jsonl').exists())


class RelayTests(unittest.TestCase):
    # Trusted canned process: emit a request, receive JSON data, exit. No model.
    PROGRAM='import json,sys\nprint(json.dumps(dict(id="fake",prompt="test",limit=2,seed=1)),flush=True)\njson.loads(input())\n'
    def test_one_shared_server_and_overlap(self):
        class Fake:
            def __init__(self):self.barrier=threading.Barrier(3);self.calls=0;self.lock=threading.Lock()
            def ask(self,request):
                with self.lock:self.calls+=1
                self.barrier.wait(timeout=5);time.sleep(.02)
                return dict(task=request['id'],answer='test',generated=1,elapsed=.02,ttft=None,finish='stop')
        fake=Fake()
        @contextlib.contextmanager
        def worker(*args,**kwargs):yield fake,None
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'run'
            args=SimpleNamespace(output=str(output),concurrency=3,level='level02',split='score',passes=3,srt='configs/srt.json')
            with patch.object(eval_concurrency,'sample',return_value=dict(rss_available=True,tree_rss_bytes=1_000_000,system_swap_bytes=0)),patch.object(eval_concurrency,'worker',side_effect=worker) as launch,patch.object(eval_concurrency,'sandbox_command',return_value=[sys.executable,'-u','-c',self.PROGRAM]),patch.object(eval_concurrency,'sandbox_run') as merging:
                eval_concurrency.evaluate(args,dict(backend='muse'))
            self.assertEqual(fake.calls,3)
            self.assertEqual(launch.call_count,1)
            self.assertEqual(launch.call_args.kwargs['concurrency'],3)
            metadata=json.loads((output/'run.json').read_text())
            self.assertEqual(metadata['concurrency'],3);self.assertGreater(metadata['eval_wall_seconds'],.02)
            self.assertEqual(merging.call_args.args[0],'localbench.evals.shards')
            self.assertEqual(merging.call_args.kwargs['stdout'],__import__('subprocess').DEVNULL)
            self.assertEqual(metadata['memory_safety']['system_swap_growth_limit_bytes'],2_000_000_000)

    def test_lane_failure_aborts_without_final(self):
        class Broken:
            def ask(self,request):raise RuntimeError('fake inference failure')
        @contextlib.contextmanager
        def worker(*args,**kwargs):yield Broken(),None
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'run'
            args=SimpleNamespace(output=str(output),concurrency=3,level='level02',split='score',passes=3,srt='configs/srt.json')
            with patch.object(eval_concurrency,'sample',return_value=dict(rss_available=True,tree_rss_bytes=1_000_000,system_swap_bytes=0)),patch.object(eval_concurrency,'worker',side_effect=worker),patch.object(eval_concurrency,'sandbox_command',return_value=[sys.executable,'-u','-c',self.PROGRAM]),patch.object(eval_concurrency,'sandbox_run') as merging:
                with self.assertRaises(RuntimeError):eval_concurrency.evaluate(args,dict(backend='muse'))
                merging.assert_not_called()
            self.assertFalse((output/'results.jsonl').exists())


class MemorySafetyTests(unittest.TestCase):
    def sample(self,rss=1_000_000,swap=0):return dict(rss_available=True,tree_rss_bytes=rss,system_swap_bytes=swap)
    def test_high_rss_and_swap_are_immediate_failures(self):
        with self.assertRaisesRegex(RuntimeError,'RSS'):MemoryGate().check(self.sample(rss=36_000_000_001))
        gate=MemoryGate();gate.check(self.sample(swap=100))
        with self.assertRaisesRegex(RuntimeError,'swap growth'):gate.check(self.sample(swap=2_000_000_101))
    def test_swap_enforced_even_when_rss_missing(self):
        gate=MemoryGate();gate.check(self.sample())
        with self.assertRaisesRegex(RuntimeError,'swap growth'):
            gate.check(dict(rss_available=False,system_swap_bytes=2_000_000_001))
        gate=MemoryGate();gate.check(dict(rss_available=False,system_swap_bytes=0))
        with self.assertRaisesRegex(RuntimeError,'swap growth'):
            gate.check(dict(rss_available=False,system_swap_bytes=2_000_000_001))

    def test_missing_counter_grace_and_finish_fail_closed(self):
        gate=MemoryGate();gate.check({});gate.check({})
        with self.assertRaisesRegex(RuntimeError,'three samples'):gate.check({})
        gate=MemoryGate();gate.check({})
        with self.assertRaisesRegex(RuntimeError,'completion'):gate.finish()
        gate=MemoryGate();gate.check(self.sample());gate.check({})
        with self.assertRaisesRegex(RuntimeError,'completion'):gate.finish()
    def test_valid_counters_and_recovery(self):
        gate=MemoryGate();gate.check(self.sample(swap=20));gate.check({});gate.check(self.sample(rss=1000001,swap=10))
        result=gate.finish();self.assertEqual(result['complete_samples'],2)
        self.assertEqual(result['peak_tree_rss_bytes'],1000001)
        self.assertEqual(result['peak_system_swap_growth_bytes'],0)
    def test_safety_failure_takes_cleanup_and_never_merges(self):
        @contextlib.contextmanager
        def worker(*args,**kwargs):yield object(),123
        with tempfile.TemporaryDirectory() as root:
            args=SimpleNamespace(output=str(Path(root)/'run'),concurrency=3,level='level02',split='score',passes=3,srt='configs/srt.json')
            with patch.object(eval_concurrency,'Monitor',return_value=contextlib.nullcontext()),patch.object(eval_concurrency,'sample',return_value=self.sample(rss=37_000_000_000)),patch.object(eval_concurrency,'worker',side_effect=worker),patch.object(eval_concurrency,'sandbox_command',return_value=['unused']),patch.object(eval_concurrency,'sandbox_run') as merging,patch.object(eval_concurrency,'stop_all') as cleanup:
                with self.assertRaisesRegex(RuntimeError,'RSS'):eval_concurrency.evaluate(args,dict(backend='muse'))
                cleanup.assert_called_once();merging.assert_not_called()
            self.assertFalse((Path(args.output)/'results.jsonl').exists())


class HistoricalReportTests(unittest.TestCase):
    def test_old_serial_results_keep_explicit_latency_fallback(self):
        rows,digest=load('level01')
        with tempfile.TemporaryDirectory() as root:
            directory=Path(root)
            (directory/'run.json').write_text(json.dumps(dict(operation='eval',level='level01',split='score',passes=1)))
            records=[dict(id=row['id'],trial=0,digest=digest,status='wrong',metrics=dict(tokens=2,seconds=i+1,steps=1,decode_s=1),trace=[dict(result=dict(generated=2,elapsed=2,ttft=1))]) for i,row in enumerate(rows)]
            (directory/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            result=report.analyze(directory)
            self.assertEqual(result['task_latency_basis'],'inference_time_fallback')
            self.assertEqual(result['task_latency_fallback_cases'],20)
            self.assertEqual(result['task_latency_p50_seconds'],10.5)
            self.assertEqual(result['task_latency_p95_seconds'],19)
            self.assertIsNone(result['aggregate_throughput_tokens_s'])
            self.assertEqual(result['concurrency'],1)

if __name__=='__main__':unittest.main()
