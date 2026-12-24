"""Analyze four completed single-pass runs only. No inference or candidate execution."""
import csv,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root),str(root/'src')]
from localbench.evals.grading import require_sandbox
from localbench.evals.suites import load
from scripts import frontier as f
if len(sys.argv)!=2:
 raise SystemExit('Usage: python scripts/existing_frontier.py FRESH_OUTPUT_DIRECTORY')
import os
if os.environ.get('SANDBOX_RUNTIME')!='1':
 from localbench.runtime import sandbox_run
 output=Path(sys.argv[1]).resolve();output.mkdir(parents=True,exist_ok=False)
 sandbox_run('scripts.existing_frontier',[str(output)],output)
 raise SystemExit(0)
require_sandbox()
suite,digest=load('level02','score')
expected={t['id'] for t in suite}
out=Path(sys.argv[1])
specs=[('inkling_v2',f.LABELS[0],'hard/v2-score.out','hard/v2-score-system.jsonl'),('neutrino',f.LABELS[1],'runs/neutrino2-level02-spec/results.jsonl','runs/neutrino2-level02-spec/telemetry.jsonl'),('glimmer_off',f.LABELS[2],'hard/off-score.out','hard/off-score-system.jsonl'),('glimmer_on',f.LABELS[3],'hard/on-score.out','hard/on-score-system.jsonl')]
points=[];provenance=[]
for key,label,result_path,telemetry_path in specs:
 rows=[json.loads(line) for line in Path(result_path).read_text().splitlines()]
 assert len(rows)==40 and {r['id'] for r in rows}==expected and all(r['trial']==0 and r['digest']==digest for r in rows)
 clusters=[]
 for r in rows:
  seconds=sum(f.finite(t['result']['elapsed'],'request seconds',True) for t in r['trace'])
  assert math.isclose(seconds,r['metrics']['seconds'],rel_tol=1e-12)
  assert r['metrics']['correct']==int(r['status']=='correct')
  clusters.append([dict(correct=int(r['status']=='correct'),seconds=seconds)])
 telemetry=[json.loads(line) for line in Path(telemetry_path).read_text().splitlines()]
 peak=max(f.finite(t['tree_rss_bytes'],'tree RSS') for t in telemetry if t.get('tree_rss_bytes') is not None)
 assert peak>0
 points.append(dict(configuration=key,label=label,passes=1,concurrency=1,peak_tree_rss_GB=peak/1e9,**f.summarize_clusters(clusters)))
 provenance.extend([f.file_hash(result_path,key+':results'),f.file_hash(telemetry_path,key+':telemetry')])
points=f.mark_frontier(points)
f.CAVEATS=(
 'All four points use completed Level 02 runs: 40 tasks, one pass, concurrency 1. No new Muse runs used.',
 'Glimmer and Inkling are historical; power conditions differ or are mixed. Neutrino ran on mixed/unknown power and overlapped maintenance CPU tests. Descriptive comparison, not controlled timing evidence.',
 'Latency sums request elapsed per whole task/incident, excluding grading/startup. All outcomes retained, including wrong, invalid and truncated responses. Backend timer boundaries may differ.',
 '95% intervals use 10,000 task-ID bootstrap resamples, seed 128. Single pass cannot estimate between-run variability; task-template dependence and contamination remain possible.',
 'RAM uses only the common telemetry stream: sampled inference process-tree RSS in decimal GB. Not footprint, MLX allocation, unique physical memory or an observed hard maximum. Shared pages can double count; sampling can miss peaks. No RAM CI.',
 'Pareto status uses point estimates only: minimize p95 latency and RSS, maximize accuracy, with at least one strict advantage. It is not statistical dominance.',
 'Budgets: 2048 total generated tokens per standalone task, 384 per incident turn, at most 13 turns. Neutrino medium reasoning uses thinking within those totals; not its vendor 30000-token thinking benchmark. Engines, caches, reasoning and sampling implementations differ.'
)
summary=dict(schema_version=1,fixture_sha256=digest,bootstrap=dict(samples=10000,seed=128,unit='task ID',confidence=.95),latency_basis='sum request elapsed per whole task/incident, all outcomes',memory_basis='sampled process-tree RSS from telemetry only, decimal GB',pareto='point estimates: maximize accuracy; minimize p95 latency and RSS',points=points,provenance=provenance,caveats=f.CAVEATS)
(out/'frontier.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
with (out/'frontier.csv').open('x',newline='') as stream:
 writer=csv.DictWriter(stream,fieldnames=list(points[0]),lineterminator='\n');writer.writeheader();writer.writerows(points)
for memory,name in [(False,'accuracy-latency.svg'),(True,'memory-latency.svg')]:
 (out/name).write_text(f.render_svg(points,memory))
(out/'accuracy-bubbles.svg').write_text(f.render_bubble_svg(points))
print(json.dumps(points,indent=2))
