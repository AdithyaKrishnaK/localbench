"""ARCHIVED one-time legacy migration helper; NOT a fresh-checkout command. Run only inside SRT from repository root.
No inference, execution of candidates, model files or downloaded dataset copies.
"""
import hashlib,json,os
if os.environ.get('SANDBOX_RUNTIME')!='1':raise RuntimeError('Run archive migration only inside SRT')
from pathlib import Path
out=Path('src/localbench/evals/data')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
provenance={}
for name in ['full-tasks.jsonl','full_eval.py','hard/suite.jsonl','hard/build.py','hard/core.py','hard/judge.py','slots.py','pipeline.py','bounded.py','packed.py','hard/aime.json']:
    provenance[name]=dict(sha256=digest(name))
rows=[]
tasks=[json.loads(l) for l in Path('full-tasks.jsonl').read_text().splitlines()]
for q in tasks:
    g,k=q['id'].split('-',1)
    if g=='knowledge': a=json.loads(Path(k+'.json').read_text())['rows'][12 if k=='mmlu' else 0]['row']['answer']
    elif g=='logic':a=json.loads(Path(k+'.json').read_text())['examples'][12]['target'].lower()
    elif g=='math':a=json.loads(Path('math.json').read_text())['rows'][int(k)]['row']['answer']
    elif g=='code':a=json.loads(Path('code.jsonl').read_text().splitlines()[int(k)])['output']
    elif g=='retrieval':a=q['prompt'].splitlines()[31+170*int(k)].split(' = ')[1]
    else:a=None
    rows.append(dict(q,category=g,answer=a,split='score'))
(out/'level01.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in rows))
(out/'level02.jsonl').write_bytes(Path('hard/suite.jsonl').read_bytes())
manifest={'levels':{n:{'sha256':digest(out/(n+'.jsonl'))} for n in ('level01','level02')},'legacy':provenance,'notes':['Level01 retains existing full suite prompts and grader semantics; code category is literal prediction, not candidate execution.','Level02 exact frozen suite: 40 score and 12 disjoint calibration tasks. AIME excerpts retain source URLs; complete downloaded AIME source deliberately excluded. Review upstream dataset/content terms before redistribution.','Original local experimental scripts adapted without importing legacy paths. No model weights included.']}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
