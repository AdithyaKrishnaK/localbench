"""Export numeric-only historical evidence. Execute under SRT from repository root.
Raw source artifacts are deliberately not distributed with this repository.
"""
import csv
import hashlib
import json
import os
import statistics
from pathlib import Path

if not __debug__ or os.environ.get('SANDBOX_RUNTIME') != '1':
    raise RuntimeError('Historical export must run under SRT; no host fallback')

OUT = Path('results')
provenance = []
def read(path, jsonl=False):
    raw = Path(path).read_bytes()
    provenance.append({'artifact': path, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
    return [json.loads(line) for line in raw.splitlines()] if jsonl else json.loads(raw)
def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
def table(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)

full = read('full-v2-stats.json')
save('level01.json', {'summary': full['summary'], 'rows': full['rows'], 'metadata': {'tasks': 20, 'passes': 3, 'sampling': 'greedy', 'independent_runs': 1, 'bootstrap_samples': 10000, 'bootstrap_unit': 'task, all passes retained'}})
keys = ['attempts','correct','passes','seconds','tokens','calls','tool_errors','unmeasured_turns','accuracy_pct','accuracy_lo','accuracy_hi','decode','decode_lo','decode_hi','status_correct','status_wrong','status_truncated','status_invalid','status_turn_limit']
score = []
for model in ['v2','off','on']:
    data = read('hard/' + model + '-score-stats.json')
    summary = data['summary']
    score.append({'configuration': model, **{k: summary.get(k, 0) for k in keys}})
comparison = read('hard/dflash-comparison.json')
for row in score:
    assert all(comparison['metrics'][row['configuration']].get(k,0) == row[k] for k in keys)
save('level02.json', {'metadata': {'tasks': 40, 'passes': 1, 'independent_runs_per_configuration': 1, 'temperature': 0.3, 'standalone_token_cap': 2048, 'agent_turn_token_cap': 384, 'agent_turn_cap': 13, 'bootstrap_samples': 10000, 'bootstrap_unit': 'paired task'}, 'summary': score, 'paired_accuracy_pp_95': comparison['paired_accuracy_pp_95']})
table('level02.csv', score)
concurrency=[]
for mode in ['off','on']:
    for c in [1,2,3,4]:
        stem=f'hard/concurrency-{mode}-{c}'
        wall=read(stem+'.wall.json')['seconds']
        records=read(stem+'.out.graded', True)
        samples=read(stem+'-system.jsonl',True)
        valid=[x['result'] for x in records if 'result' in x]
        assert len(records)==10 and len(valid)==10
        tokens=sum(x['generated'] for x in valid)
        concurrency.append(dict(configuration=mode, concurrency=c, tasks=len(records), correct=sum(x.get('status')=='correct' for x in records), truncated=sum(x.get('status')=='truncated' for x in records), transport_errors=sum('error' in x for x in records), seconds=wall, generated_tokens=tokens, aggregate_tokens_per_second=tokens/wall, requests_per_second=len(records)/wall, median_request_seconds=statistics.median(x['elapsed'] for x in valid), median_ttft_seconds=statistics.median(x['ttft'] for x in valid), peak_tree_rss_GB=max(x['tree_rss_bytes'] for x in samples)/1e9, system_swap_growth_GB=(max(x.get('swap_bytes',0) for x in samples)-samples[0].get('swap_bytes',0))/1e9, telemetry_samples=len(samples), ac_samples=sum(x.get('on_ac')==1 for x in samples), battery_samples=sum(x.get('on_ac')==0 for x in samples)))
save('concurrency.json', {'metadata': {'independent_runs_per_configuration': 1, 'tasks': 10, 'split': 'calibration subset', 'token_cap': 512, 'warmups_per_configuration': 1, 'prefix_cache_entries': 0, 'confidence_intervals': False, 'memory_measure': 'sampled sum of process-tree RSS, decimal GB; not unique physical memory'}, 'summary': concurrency})
table('concurrency.csv',concurrency)
save('provenance.json', {'schema_version': 1, 'artifacts': provenance, 'policy': 'Allowlisted numeric evidence only; no prompts, answers, traces, absolute paths or tracking endpoints. Hashes refer to local historical inputs, not included files.'})
print(json.dumps({'level02': score,'concurrency': concurrency}, indent=2))
