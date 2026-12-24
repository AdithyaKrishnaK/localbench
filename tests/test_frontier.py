"""Synthetic-only frontier artifact tests. Run via scripts/test.sh (SRT)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from localbench.evals.grading import require_sandbox
from scripts.frontier import (LABELS, export, mark_frontier, new_point, percentile,
                              reference_point, render_svg, summarize_clusters)


class FrontierTests(unittest.TestCase):
    def setUp(self):
        require_sandbox()

    def test_cluster_repeats_failures_and_tail(self):
        # Repeats are retained inside two task clusters, never 6 independent tasks.
        groups = [[dict(correct=1, seconds=1.) for _ in range(3)],
                  [dict(correct=0, seconds=100.) for _ in range(3)]]
        result = summarize_clusters(groups, samples=1000)
        self.assertEqual((result['tasks'], result['attempts'], result['correct']), (2, 6, 3))
        self.assertEqual(result['accuracy_pct'], 50)
        self.assertEqual((result['accuracy_low_pct'], result['accuracy_high_pct']), (0, 100))
        self.assertEqual(result['task_inference_p50_seconds'], 50.5)
        self.assertEqual(result['task_inference_p95_seconds'], 100)
        self.assertEqual(result, summarize_clusters(groups, samples=1000))

    def test_nearest_rank_p95(self):
        self.assertEqual(percentile(list(range(1, 41)), .95), 38)
        with self.assertRaises(ValueError):
            percentile([], .95)

    def test_strict_three_axis_dominance_and_ties(self):
        def point(score, latency, ram):
            return dict(accuracy_pct=score, task_inference_p95_seconds=latency, peak_tree_rss_GB=ram)
        points = [point(80, 10, 10), point(80, 10, 10), point(70, 11, 10),
                  point(90, 20, 12), point(70, 20, 5)]
        self.assertEqual([p['empirical_frontier'] for p in mark_frontier(points)],
                         [True, True, False, True, True])

    def test_nonfinite_and_nonbinary_rejected(self):
        for row in [dict(correct=1, seconds=float('nan')), dict(correct=1, seconds=0),
                    dict(correct=2, seconds=1)]:
            with self.assertRaises(ValueError):
                summarize_clusters([[row]], samples=10)

    def fixtures(self, directory, passes=3):
        suite = [dict(id='synthetic-' + str(i), category='agent' if i == 0 else 'math') for i in range(40)]
        meta = dict(operation='eval', level='level02', split='score', passes=passes,
                    concurrency=3, backend='muse', config=dict(dflash=False))
        (directory / 'run.json').write_text(json.dumps(meta))
        rows=[]
        for trial in range(passes):
            for idx, task in enumerate(suite):
                # Failed incident takes two turns. Every other task has one.
                trace = [dict(request=dict(id=task['id'], seed=721123+trial*10000+idx*100+t,
                                           limit=384 if idx == 0 else 2048, sampling='seeded'),
                              result=dict(elapsed=float(idx+1))) for t in range(2 if idx == 0 else 1)]
                seconds=sum(x['result']['elapsed'] for x in trace)
                correct=int(idx != 0)
                rows.append(dict(id=task['id'], trial=trial, digest='digest', status='correct' if correct else 'turn_limit',
                                 trace=trace, metrics=dict(correct=correct, seconds=seconds, task_latency_seconds=999999.)))
        return suite, rows

    def test_whole_incident_inference_not_wall_and_all_attempts(self):
        with tempfile.TemporaryDirectory() as name:
            directory=Path(name);suite, rows=self.fixtures(directory)
            summary=dict(peak_tree_rss_bytes=10e9, eval_wall_seconds=100., aggregate_throughput_tokens_s=8.)
            with patch('localbench.report.analyze',return_value=summary), patch('localbench.report.records',return_value=rows):
                p=new_point(directory,'glimmer_off',LABELS[2],3,3,suite,'digest')
            self.assertEqual((p['attempts'],p['correct']), (120,117))
            self.assertEqual(p['task_inference_p95_seconds'],38.)
            self.assertEqual(p['peak_tree_rss_GB'],10.)
            self.assertLess(p['task_inference_p50_seconds'],100.)
            self.assertEqual(p['actual_eval_wall_seconds'],100.)

    def test_incomplete_protocol_and_rss_fail_closed(self):
        with tempfile.TemporaryDirectory() as name:
            directory=Path(name);suite, rows=self.fixtures(directory)
            summary=dict(peak_tree_rss_bytes=10e9)
            with patch('localbench.report.analyze',return_value=summary), patch('localbench.report.records',return_value=rows[:-1]):
                with self.assertRaises(ValueError):
                    new_point(directory,'glimmer_off',LABELS[2],3,3,suite,'digest')
            rows[0]['trace'][0]['request']['limit']=999
            with patch('localbench.report.analyze',return_value=summary), patch('localbench.report.records',return_value=rows):
                with self.assertRaises(ValueError):
                    new_point(directory,'glimmer_off',LABELS[2],3,3,suite,'digest')
            suite, rows=self.fixtures(directory)
            with patch('localbench.report.analyze',return_value=dict(peak_tree_rss_bytes=None)), patch('localbench.report.records',return_value=rows):
                with self.assertRaises(ValueError):
                    new_point(directory,'glimmer_off',LABELS[2],3,3,suite,'digest')

    def test_reference_requires_exact_40_tasks(self):
        with tempfile.TemporaryDirectory() as name:
            path=Path(name)/'reference.json'
            value=dict(schema_version=1,configuration='inkling_v2',level='level02',split='score',passes=1,concurrency=1,fixture_sha256='digest',rows=[])
            path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                reference_point(path,'digest')

    def test_four_point_export_has_only_sanitized_artifacts(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            directories=[]
            for key,passes in [('neutrino',1),('glimmer_off',3),('glimmer_on',3)]:
                directory=root/key;directory.mkdir();suite,rows=self.fixtures(directory,passes)
                meta=json.loads((directory/'run.json').read_text())
                meta.update(concurrency=1 if key=='neutrino' else 3,backend='fermion' if key=='neutrino' else 'muse',config=dict(dflash=key=='glimmer_on'))
                (directory/'run.json').write_text(json.dumps(meta))
                (directory/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
                (directory/'telemetry.jsonl').write_text('{"tree_rss_bytes":10000000000}\n')
                directories.append(directory)
            ref=root/'reference.json'
            refrows=[dict(task_index=i,trial=0,correct=1,inference_seconds=1.) for i in range(40)]
            ref.write_text(json.dumps(dict(schema_version=1,configuration='inkling_v2',level='level02',split='score',passes=1,concurrency=1,fixture_sha256='digest',rows=refrows,summary=dict(correct=40,tasks=40,passes=1,inference_seconds=40.,peak_tree_rss_bytes=1e9,ac_samples=1,battery_samples=1))))
            output=root/'output';output.mkdir()
            args=Namespace(reference=str(ref),neutrino=str(directories[0]),glimmer_off=str(directories[1]),glimmer_on=str(directories[2]),output=str(output))
            with patch('localbench.evals.suites.load',return_value=(suite,'digest')), patch('localbench.report.analyze',return_value=dict(peak_tree_rss_bytes=10e9)):
                export(args)
            result=json.loads((output/'frontier.json').read_text())
            self.assertEqual(len(result['points']),4)
            self.assertEqual([p['attempts'] for p in result['points']],[40,40,120,120])
            self.assertTrue(result['points'][0]['empirical_frontier'])
            self.assertEqual(len(result['provenance']),10)
            for path in output.iterdir():
                text=path.read_text()
                self.assertNotIn(name,text)
                self.assertNotIn('synthetic-',text)
                self.assertNotIn('task_latency_seconds',text)
            with patch('localbench.evals.suites.load',return_value=(suite,'digest')), patch('localbench.report.analyze',return_value=dict(peak_tree_rss_bytes=10e9)):
                with self.assertRaises(FileExistsError):
                    export(args)

    def test_svg_is_selfcontained_escaped_and_numeric(self):
        p=dict(label='<script>bad</script>', passes=1, concurrency=1, correct=20, attempts=40,
               accuracy_pct=50.,accuracy_low_pct=40.,accuracy_high_pct=60.,
               task_inference_p50_seconds=2.,task_inference_p95_seconds=4.,
               task_inference_p95_low_seconds=3.,task_inference_p95_high_seconds=5.,
               peak_tree_rss_GB=10.,empirical_frontier=True)
        html=render_svg([p])
        self.assertIn('&lt;script&gt;bad&lt;/script&gt;',html)
        self.assertNotIn('<script>',html)
        self.assertNotIn('href=',html)
        import xml.etree.ElementTree as ET
        ET.fromstring(html)
        self.assertIn('<svg',html)
        self.assertIn('point-estimate',html)


if __name__ == '__main__':
    unittest.main()
