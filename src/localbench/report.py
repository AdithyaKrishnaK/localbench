"""Sandbox-only result analysis; incomplete intended passes are errors."""
import json
from pathlib import Path
import statistics
from .evals.grading import require_sandbox
from .evals.suites import load, calibration


def records(path):
    raw=Path(path).read_text()
    if raw and not raw.endswith('\n'):raise ValueError('incomplete JSONL last record')
    return [json.loads(line) for line in raw.splitlines()]


def analyze(directory):
    require_sandbox()
    directory=Path(directory);meta=json.loads((directory/'run.json').read_text())
    rows=records(directory/'results.jsonl')
    if meta['operation']=='profile':
        expected=10
        if len(rows)!=expected or len({r.get('result',{}).get('task',r.get('id')) for r in rows})!=expected:
            raise ValueError('incomplete/duplicate profile cases')
        cal,digest=calibration()
        expected_ids={r['id'] for r in cal}
        if {r.get('result',{}).get('task',r.get('id')) for r in rows}!=expected_ids or any(r['digest']!=digest for r in rows):raise ValueError('profile identity/digest mismatch')
        expected_requests={r['id']:dict(id=r['id'],prompt=r['prompt'],limit=512,seed=982113+i) for i,r in enumerate(cal)}
        if any(r.get('request')!=expected_requests.get(r.get('result',{}).get('task',r.get('id'))) for r in rows):raise ValueError('profile seed/budget/prompt mismatch')
        correct=sum(r['status']=='correct' for r in rows)
        elapsed=meta['wall_seconds'];tokens=sum(r.get('result',{}).get('generated',0) for r in rows)
        measurements=[r['result'] for r in rows if 'result' in r]
        errors=sum(r['status']=='transport_error' for r in rows)
        note='512-token calibration profiling, not scored benchmark accuracy; warmup excluded'
    else:
        suite,digest=load(meta['level'],meta['split'])
        intended={(trial,r['id']) for trial in range(meta['passes']) for r in suite}
        if len(rows)!=len(intended) or {(r['trial'],r['id']) for r in rows}!=intended:
            raise ValueError('incomplete/duplicate eval; intended pass count is mandatory')
        if any(r['digest']!=digest for r in rows):raise ValueError('suite digest mismatch')
        correct=sum(r['status']=='correct' for r in rows)
        tokens=sum(r['metrics']['tokens'] for r in rows)
        elapsed=sum(r['metrics']['seconds'] for r in rows)
        measurements=[t['result'] for r in rows for t in r['trace']]
        errors=0;note='Truncations count as failures; level01 format rewrite is structural, not semantic.'
    timed=[x for x in measurements if x['generated']>1 and x.get('ttft') is not None and x['elapsed']>x['ttft']]
    steps=sum(x['generated']-1 for x in timed);decode=sum(x['elapsed']-x['ttft'] for x in timed)
    samples=records(directory/'telemetry.jsonl') if (directory/'telemetry.jsonl').exists() else []
    rss=[s['tree_rss_bytes'] for s in samples if s.get('rss_available')]
    swap=[s['system_swap_bytes'] for s in samples if 'system_swap_bytes' in s]
    summary=dict(cases=len(rows),correct=correct,accuracy=correct/len(rows) if rows else None,transport_errors=errors,tokens=tokens,seconds=elapsed,end_to_end_tokens_s=tokens/elapsed if elapsed else None,decode_tokens_s=steps/decode if decode else None,unmeasured_decode_calls=len(measurements)-len(timed),median_ttft_s=statistics.median(x['ttft'] for x in timed) if timed else None,peak_tree_rss_bytes=max(rss) if rss else None,system_swap_growth_bytes=max(swap)-swap[0] if swap else None,memory_note='RSS only; Muse footprint is not trusted. System swap is not process attribution.',note=note)

    if meta['operation']=='eval':
        clusters=[[r for r in rows if r['id']==task['id']] for task in suite]
        summary['accuracy_pct_95']=bootstrap([100*statistics.mean(r['status']=='correct' for r in group) for group in clusters])
        summary['decode_tokens_s_95']=decode_bootstrap(clusters)
        summary['concurrency']=meta.get('concurrency',1)
        summary['passes']=meta['passes']
        summary['per_pass']=[pass_summary(rows,trial) for trial in range(meta['passes'])]
        inference_latencies=[r['metrics']['seconds'] for r in rows]
        summary['task_inference_p50_seconds']=statistics.median(inference_latencies)
        summary['task_inference_p95_seconds']=percentile95(inference_latencies)
        summary['task_inference_note']='Sum of request elapsed per whole task/incident, including server queueing; excludes grading. Consistent historical/new latency basis.'
        latencies=[r['metrics'].get('task_latency_seconds',r['metrics']['seconds']) for r in rows]
        measured=sum('task_latency_seconds' in r['metrics'] for r in rows)
        summary['task_latency_p50_seconds']=statistics.median(latencies)
        summary['task_latency_p95_seconds']=percentile95(latencies)
        summary['task_latency_measured_cases']=measured
        summary['task_latency_fallback_cases']=len(rows)-measured
        summary['task_latency_basis']='task_wall' if measured==len(rows) else ('inference_time_fallback' if not measured else 'mixed_task_wall_and_inference_time_fallback')
        summary['task_latency_note']='Task wall includes inference/queueing, agent loop and grading; excludes lane scheduling wait. Historical fallback sums inference time only.'
        wall=meta.get('eval_wall_seconds')
        if wall is not None and (type(wall) not in (int,float) or not __import__('math').isfinite(wall) or wall<=0):raise ValueError('invalid eval wall duration')
        summary['eval_wall_seconds']=wall
        summary['aggregate_throughput_tokens_s']=tokens/wall if wall else None
        summary['completed_tasks_per_wall_hour']=3600*len(rows)/wall if wall else None
        summary['summed_request_tokens_s']=summary['end_to_end_tokens_s']
        summary['throughput_note']='Aggregate throughput uses actual eval wall time, not summed overlapping request durations. Legacy end_to_end_tokens_s is tokens / summed request seconds.'
        summary['memory_scope']=meta.get('memory_scope','Inference server/worker process-tree RSS; sandbox graders excluded.')
    else:
        latencies=sorted(x['elapsed'] for x in measurements)
        summary['median_request_s']=statistics.median(latencies) if latencies else None
        summary['p95_request_s']=latencies[min(len(latencies)-1,int(.95*len(latencies)))] if latencies else None
    return summary

def safety(summary,rss_limit=36e9,swap_limit=2e9):
    require_sandbox()
    if summary['transport_errors']:raise ValueError('transport errors; stop escalation')
    if summary['peak_tree_rss_bytes'] is None or summary['peak_tree_rss_bytes']<=0:raise ValueError('RSS unavailable; cannot approve escalation')
    if summary['peak_tree_rss_bytes']>rss_limit:raise ValueError('RSS safety limit exceeded')
    if summary['system_swap_growth_bytes'] is None:raise ValueError('System swap unavailable; cannot approve concurrency escalation')
    if summary['system_swap_growth_bytes'] is not None and summary['system_swap_growth_bytes']>swap_limit:
        raise ValueError('system swap growth safety limit exceeded')
    return True

def percentile95(values):
    import math
    ordered=sorted(values)
    return ordered[max(0,math.ceil(.95*len(ordered))-1)] if ordered else None

def pass_summary(rows,trial):
    attempts=[r for r in rows if r['trial']==trial]
    correct=sum(r['status']=='correct' for r in attempts)
    return dict(trial=trial,cases=len(attempts),correct=correct,accuracy_pct=100*correct/len(attempts),accuracy_pct_95=bootstrap([100*int(r['status']=='correct') for r in attempts]))

def bootstrap(values):
    import random
    rng=random.Random(128);n=len(values)
    samples=sorted(statistics.mean(rng.choices(values,k=n)) for _ in range(10000))
    return [statistics.mean(values),samples[249],samples[9749]]

def decode_bootstrap(clusters):
    import random
    # Preserve all repeats and all turns of one task together.
    pairs=[(sum(r['metrics']['steps'] for r in g),sum(r['metrics']['decode_s'] for r in g)) for g in clusters]
    if any(seconds<=0 for steps,seconds in pairs):return None
    def rate(ps):return sum(p[0] for p in ps)/sum(p[1] for p in ps)
    rng=random.Random(128);vals=sorted(rate(rng.choices(pairs,k=len(pairs))) for _ in range(10000))
    return [rate(pairs),vals[249],vals[9749]]

def compare(directories):
    require_sandbox()
    summaries=[analyze(d) for d in directories]
    metadata=[json.loads((Path(d)/'run.json').read_text()) for d in directories]
    reference=metadata[0]
    if reference['operation']!='eval':raise ValueError('paired comparison requires scored/calibration eval runs, not profiles')
    keys=('operation','level','split','passes')
    if any(any(m[k]!=reference[k] for k in keys) for m in metadata):raise ValueError('comparison protocol mismatch')
    allrows=[records(Path(d)/'results.jsonl') for d in directories]
    maps=[{(r['trial'],r['id']):r for r in rows} for rows in allrows]
    for mapping in maps[1:]:
        for identity,row in maps[0].items():
            other=mapping[identity]
            # Incident turn counts legitimately vary; common turns must use common seeds/budgets.
            for a,b in zip(row['trace'],other['trace']):
                for key in ('seed','limit','sampling'):
                    if a['request'][key]!=b['request'][key]:raise ValueError('seed/budget/sampling mismatch')
    tasks,_=load(reference['level'],reference['split'])
    paired={}
    for j in range(1,len(maps)):
        delta=[100*statistics.mean((maps[j][trial,t['id']]['status']=='correct')-(maps[0][trial,t['id']]['status']=='correct') for trial in range(reference['passes'])) for t in tasks]
        paired[str(directories[j])+' minus '+str(directories[0])]=bootstrap(delta)
    return {'summaries':dict(zip(map(str,directories),summaries)),'paired_accuracy_pp_95':paired,'bootstrap':'10000 task-ID clusters, repeats retained; seed 128'}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('directories',nargs='+');p.add_argument('--safety',action='store_true');p.add_argument('--compare',action='store_true');args=p.parse_args()
    result=compare(args.directories) if args.compare else analyze(args.directories[0])
    if args.safety:safety(result)
    print(json.dumps(result,indent=2))
