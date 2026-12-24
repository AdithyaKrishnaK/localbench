"""Four operating-point frontier. Host launches only; all artifact interpretation is SRT-only."""
import argparse
import os
from pathlib import Path
import sys

# Direct script execution and module execution share the same source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

LABELS = ('Inkling Mini Pipeline V2', 'Neutrino-2', 'Glimmer · DFlash off', 'Glimmer · DFlash on')
CAVEATS = (
    'Observed operating points, not model-intrinsic rankings. Glimmer uses concurrency 3 / three passes; Inkling and Neutrino use concurrency 1 / one pass.',
    'Inkling is historical and mixed-power (AC and battery). New-run power is mixed or unknown; Neutrino overlapped maintenance CPU tests. No uniform-power, cold-start or causal speed claim.',
    'Latency is sum of request elapsed for each whole task/incident, including failures and truncations, not task wall time. Queueing depends on backend timing boundaries; runtime/tokenizer/model differences remain.',
    'All 40 scored tasks retained per pass with the same output budgets; wrong, invalid, truncated and turn-limited attempts remain in latency. Accuracy is a separate axis so cheap failures are not mistaken for useful speed.',
    '95% percentile intervals resample task clusters, keeping all repeated attempts together. They describe task composition, not repeated-run timing noise or template/training-contamination uncertainty.',
    'RAM is observed sampled inference-server/worker process-tree RSS in decimal GB, not footprint, MLX allocation or unique physical memory. Shared pages may be counted twice and sampling may miss peaks. No RAM confidence interval.',
    'Pareto status uses point estimates only: lower task p95 latency, lower peak RSS and higher accuracy, with at least one strict advantage. It is not statistical dominance.'
)


def guarded():
    from localbench.evals.grading import require_sandbox
    require_sandbox()


def finite(value, name, positive=False):
    import math
    if type(value) not in (int, float) or not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError('invalid numeric ' + name)
    return value


def percentile(values, fraction):
    import math
    ordered = sorted(values)
    if not ordered:
        raise ValueError('empty sample')
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize_clusters(clusters, samples=10000):
    """One cluster per task; retain every attempt, including failed/capped attempts."""
    guarded()
    import random
    import statistics
    if not clusters or any(not group for group in clusters):
        raise ValueError('empty task cluster')
    for group in clusters:
        for row in group:
            if type(row['correct']) is not int or row['correct'] not in (0, 1):
                raise ValueError('correct must be binary')
            finite(row['seconds'], 'task inference seconds', positive=True)
    prepared = [(sum(r['correct'] for r in g) / len(g), [r['seconds'] for r in g]) for g in clusters]
    def measure(groups):
        seconds = [s for _, values in groups for s in values]
        return (100 * sum(score for score, _ in groups) / len(groups),
                statistics.median(seconds), percentile(seconds, .95))
    point = measure(prepared)
    rng = random.Random(128)
    scores, medians, tails = [], [], []
    for _ in range(samples):
        a, b, c = measure(rng.choices(prepared, k=len(prepared)))
        scores.append(a); medians.append(b); tails.append(c)
    def interval(values):
        values.sort()
        # Match the historical 10,000-sample interval convention (indices 249/9749).
        return values[max(0, int(.025 * samples) - 1)], values[max(0, int(.975 * samples) - 1)]
    slo, shi = interval(scores); mlo, mhi = interval(medians); tlo, thi = interval(tails)
    return dict(accuracy_pct=point[0], accuracy_low_pct=slo, accuracy_high_pct=shi,
                task_inference_p50_seconds=point[1], task_inference_p50_low_seconds=mlo,
                task_inference_p50_high_seconds=mhi, task_inference_p95_seconds=point[2],
                task_inference_p95_low_seconds=tlo, task_inference_p95_high_seconds=thi,
                tasks=len(clusters), attempts=sum(map(len, clusters)), correct=sum(r['correct'] for g in clusters for r in g))


def mark_frontier(points):
    guarded()
    def dominates(a, b):
        av = (-a['accuracy_pct'], a['task_inference_p95_seconds'], a['peak_tree_rss_GB'])
        bv = (-b['accuracy_pct'], b['task_inference_p95_seconds'], b['peak_tree_rss_GB'])
        return all(x <= y for x, y in zip(av, bv)) and any(x < y for x, y in zip(av, bv))
    return [dict(p, empirical_frontier=not any(dominates(q, p) for j, q in enumerate(points) if i != j))
            for i, p in enumerate(points)]


def file_hash(path, label):
    import hashlib
    data = Path(path).read_bytes()
    return dict(artifact=label, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))


def reference_point(path, digest):
    guarded()
    import json
    value = json.loads(Path(path).read_text())
    expected = dict(schema_version=1, configuration='inkling_v2', level='level02', split='score', passes=1, concurrency=1, fixture_sha256=digest)
    if any(value.get(k) != v for k, v in expected.items()):
        raise ValueError('historical reference protocol mismatch')
    rows = value['rows']
    if len(rows) != 40 or {(r['trial'], r['task_index']) for r in rows} != {(0, i) for i in range(40)}:
        raise ValueError('historical reference must contain all 40 unique tasks')
    clusters = [[dict(correct=r['correct'], seconds=r['inference_seconds'])] for r in sorted(rows, key=lambda x: x['task_index'])]
    s = value['summary']
    if s['correct'] != sum(r['correct'] for r in rows) or s['tasks'] != 40 or s['passes'] != 1:
        raise ValueError('historical summary/rows mismatch')
    import math
    if not math.isclose(s['inference_seconds'], sum(r['inference_seconds'] for r in rows), rel_tol=1e-12):
        raise ValueError('historical latency mismatch')
    point = dict(configuration='inkling_v2', label=LABELS[0], passes=1, concurrency=1,
                 peak_tree_rss_GB=finite(s['peak_tree_rss_bytes'], 'historical tree RSS', True) / 1e9,
                 historical=True, power='mixed', ac_samples=s['ac_samples'], battery_samples=s['battery_samples'],
                 actual_eval_wall_seconds=None, aggregate_tokens_per_wall_second=None)
    return dict(point, **summarize_clusters(clusters))


def new_point(path, key, label, passes, concurrency, suite, digest):
    guarded()
    import json
    import math
    from localbench.report import analyze, records
    directory = Path(path)
    meta = json.loads((directory / 'run.json').read_text())
    expected = dict(operation='eval', level='level02', split='score', passes=passes)
    if any(meta.get(k) != v for k, v in expected.items()) or meta.get('concurrency', 1) != concurrency:
        raise ValueError('operating point metadata mismatch: ' + key)
    cfg = meta.get('config', {})
    if key.startswith('glimmer'):
        if meta.get('backend') != 'muse' or cfg.get('dflash', False) is not (key == 'glimmer_on'):
            raise ValueError('Glimmer backend/DFlash mismatch')
    elif meta.get('backend') != 'fermion':
        raise ValueError('Neutrino point requires actual Fermion backend')
    # Reuse the canonical report completeness/digest validation, not a second evaluator.
    analyzed = analyze(directory)
    rows = records(directory / 'results.jsonl')
    intended = {(trial, task['id']) for trial in range(passes) for task in suite}
    if len(rows) != 40 * passes or {(r['trial'], r['id']) for r in rows} != intended or any(r['digest'] != digest for r in rows):
        raise ValueError('incomplete operating point')
    byid = {task['id']: (idx, task) for idx, task in enumerate(suite)}
    groups = {task['id']: [] for task in suite}
    for row in rows:
        idx, task = byid[row['id']]
        trace = row['trace']
        if not trace or len(trace) > (13 if task['category'] == 'agent' else 1):
            raise ValueError('task turn budget mismatch')
        elapsed = 0
        for turn, item in enumerate(trace):
            req = item['request']
            if req.get('id') != row['id'] or req.get('seed') != 721123 + row['trial'] * 10000 + idx * 100 + turn or req.get('limit') != (384 if task['category'] == 'agent' else 2048) or req.get('sampling') != 'seeded':
                raise ValueError('task request protocol mismatch')
            elapsed += finite(item['result']['elapsed'], 'request elapsed', True)
        if not math.isclose(elapsed, finite(row['metrics']['seconds'], 'metrics seconds', True), rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError('task inference sum mismatch')
        correct = int(row['status'] == 'correct')
        if row['metrics']['correct'] != correct:
            raise ValueError('status/metric correctness mismatch')
        groups[row['id']].append(dict(correct=correct, seconds=elapsed))
    rss = finite(analyzed['peak_tree_rss_bytes'], 'sampled inference process-tree RSS', True)
    wall = analyzed.get('eval_wall_seconds')
    point = dict(configuration=key, label=label, passes=passes, concurrency=concurrency,
                 peak_tree_rss_GB=rss / 1e9, historical=False, power='mixed_or_unknown',
                 ac_samples=None, battery_samples=None, actual_eval_wall_seconds=wall,
                 aggregate_tokens_per_wall_second=analyzed.get('aggregate_throughput_tokens_s'))
    return dict(point, **summarize_clusters([groups[t['id']] for t in suite]))


def render_html(points):
    """Static SVG + semantic table; fixed labels, sanitized numbers, no external assets."""
    guarded()
    from html import escape
    colors = ['#355c9b', '#80521b', '#416747', '#754a82']
    def chart(memory=False):
        w, h = 540, 360
        left, right, top, bottom = 72, 25, 25, 65
        xmax = max(p['task_inference_p95_high_seconds'] for p in points) * 1.15
        ymax = max(p['peak_tree_rss_GB'] for p in points) * 1.2 if memory else 100
        sx = lambda v: left + v / xmax * (w-left-right)
        sy = lambda v: h-bottom-v/ymax*(h-top-bottom)
        title = 'RAM and tail latency' if memory else 'Accuracy and tail latency'
        out = [f'<svg role="img" aria-label="{title}; point numbers match the table" viewBox="0 0 {w} {h}"><title>{title}</title>']
        for i in range(5):
            v = i*ymax/4; y=sy(v)
            out.append(f'<path d="M{left},{y:.2f} H{w-right}" stroke="#d8dde2"/><text x="{left-9}" y="{y+4:.2f}" text-anchor="end">{v:.1f}</text>')
            v=i*xmax/4; x=sx(v)
            out.append(f'<text x="{x:.2f}" y="{h-bottom+24}" text-anchor="middle">{v:.0f}</text>')
        out.append(f'<path d="M{left},{top} V{h-bottom} H{w-right}" stroke="#334" fill="none"/><text x="{w/2}" y="{h-12}" text-anchor="middle">Task inference p95 (s) ↓</text>')
        ylabel='Peak sampled tree RSS (GB) ↓' if memory else 'Accuracy (%) ↑'
        out.append(f'<text transform="translate(18,{h/2}) rotate(-90)" text-anchor="middle">{ylabel}</text>')
        for i,p in enumerate(points):
            x=sx(p['task_inference_p95_seconds']); y=sy(p['peak_tree_rss_GB'] if memory else p['accuracy_pct']); color=colors[i]
            out.append(f'<path d="M{sx(p["task_inference_p95_low_seconds"]):.2f},{y:.2f} H{sx(p["task_inference_p95_high_seconds"]):.2f}" stroke="{color}" stroke-width="2"/>')
            if not memory:
                out.append(f'<path d="M{x:.2f},{sy(p["accuracy_low_pct"]):.2f} V{sy(p["accuracy_high_pct"]):.2f}" stroke="{color}" stroke-width="2"/>')
            shape = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="7" fill="{color}"/>' if p['empirical_frontier'] else f'<rect x="{x-6:.2f}" y="{y-6:.2f}" width="12" height="12" fill="white" stroke="{color}" stroke-width="2"/>'
            out.append(shape + f'<text x="{x+10:.2f}" y="{y-10:.2f}" font-weight="700">{i+1}</text>')
        return ''.join(out)+'</svg>'
    rows=[]
    for i,p in enumerate(points):
        rows.append('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in [i+1,p['label'],f'{p["passes"]} / {p["concurrency"]}',f'{p["correct"]}/{p["attempts"]}',f'{p["accuracy_pct"]:.1f} [{p["accuracy_low_pct"]:.1f}, {p["accuracy_high_pct"]:.1f}]',f'{p["task_inference_p50_seconds"]:.2f}',f'{p["task_inference_p95_seconds"]:.2f} [{p["task_inference_p95_low_seconds"]:.2f}, {p["task_inference_p95_high_seconds"]:.2f}]',f'{p["peak_tree_rss_GB"]:.3f}','Frontier' if p['empirical_frontier'] else 'Dominated'])+'</tr>')
    names=', '.join(p['label'] for p in points if p['empirical_frontier'])
    headers=['#','Operating point','Passes / c','Correct','Accuracy % [95%]','p50 (s)','p95 (s) [95%]','RSS (GB)','Point-estimate status']
    return '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Latency · RAM · accuracy frontier</title><style>body{font:17px/1.55 system-ui,sans-serif;color:#18212c;background:#fff;margin:38px auto;padding:0 28px;max-width:1240px}h1{font-size:32px;margin-bottom:8px}h2{font-size:22px}.lede{max-width:85ch}.plots{display:grid;grid-template-columns:1fr 1fr;gap:25px}svg{width:100%;font:13px system-ui}table{border-collapse:collapse;font-size:14px;width:100%}th,td{padding:10px 8px;text-align:left;border-bottom:1px solid #d8dde2}th{background:#f2f4f6}.table{overflow-x:auto}li{margin:10px 0}footer{border-top:1px solid #d8dde2;margin-top:28px;padding-top:16px;color:#45515f}@media print{body{margin:0}.plots{break-inside:avoid}}</style><main><h1>Latency · RAM · accuracy</h1><p class="lede"><strong>Empirical frontier: '+escape(names)+'.</strong> Descriptive operating-point comparison, not statistical dominance or a controlled model ranking.</p><div class="plots"><section><h2>Accuracy vs tail latency</h2>'+chart()+'</section><section><h2>RAM vs tail latency</h2>'+chart(True)+'</section></div><p>Filled circles = 3-axis point-estimate frontier; open squares = dominated. Numbers identify rows. Whiskers = task-cluster 95% intervals; RSS has no interval. Projections alone do not determine 3D dominance.</p><div class="table"><table><thead><tr>'+''.join('<th scope="col">'+escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div><h2>Read before interpreting</h2><ul>'+''.join('<li>'+escape(x)+'</li>' for x in CAVEATS)+'</ul><footer>10,000 task-cluster resamples · seed 128 · 40 tasks per pass · nearest-rank p95 · self-contained static SVG, no external resources. Artifact hashes and full numeric precision are in frontier.json.</footer></main></html>'


def export(args):
    guarded()
    import csv
    import json
    from localbench.evals.suites import load
    suite, digest = load('level02', 'score')
    if len(suite) != 40:
        raise ValueError('frontier requires the frozen 40-task scored suite')
    specs=[(args.neutrino,'neutrino',LABELS[1],1,1),
           (args.glimmer_off,'glimmer_off',LABELS[2],3,3),
           (args.glimmer_on,'glimmer_on',LABELS[3],3,3)]
    points=[reference_point(args.reference,digest)]
    provenance=[file_hash(args.reference,'inkling:reference.json')]
    for path,key,label,passes,concurrency in specs:
        points.append(new_point(path,key,label,passes,concurrency,suite,digest))
        provenance.extend(file_hash(Path(path)/name,key+':'+name) for name in ['run.json','results.jsonl','telemetry.jsonl'])
    points=mark_frontier(points)
    result=dict(schema_version=1,fixture_sha256=digest,bootstrap=dict(samples=10000,seed=128,unit='task ID with all repeated attempts retained',interval='percentile indices 249 and 9749'),latency_basis='sum request elapsed per whole task/incident; all outcomes retained',ram_basis='observed peak inference server/worker process-tree RSS, decimal GB, no CI',pareto='point estimates: minimize p95 and RSS, maximize accuracy; one strict inequality required',points=points,provenance=provenance,caveats=list(CAVEATS))
    out=Path(args.output)
    with (out/'frontier.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    with (out/'frontier.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    with (out/'frontier.html').open('x') as f:f.write(render_html(points))
    print('Wrote frontier.json, frontier.csv, frontier.html')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',required=True)
    parser.add_argument('--neutrino',required=True)
    parser.add_argument('--glimmer-off',required=True)
    parser.add_argument('--glimmer-on',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    if os.environ.get('SANDBOX_RUNTIME') == '1':
        export(args)
    else:
        # Host performs no artifact reads, statistics, grading or rendering.
        from localbench.runtime import sandbox_run
        output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
        sandbox_run('scripts.frontier',sys.argv[1:],output)


if __name__ == '__main__':
    main()
