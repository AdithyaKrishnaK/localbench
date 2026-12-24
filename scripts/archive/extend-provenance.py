"""ARCHIVED migration helper: capture exact legacy answer source hashes."""
import hashlib,json,os
from pathlib import Path
if os.environ.get('SANDBOX_RUNTIME')!='1':raise RuntimeError('SRT required')
p=Path('src/localbench/evals/data/manifest.json');manifest=json.loads(p.read_text())
for name in ['mmlu.json','3600.json','8900.json','logical_deduction_five_objects.json','boolean_expressions.json','temporal_sequences.json','math.json','code.jsonl','tasks.py']:
    manifest['legacy'][name]={'sha256':hashlib.sha256(Path(name).read_bytes()).hexdigest()}
manifest['sources']=[
 {'level':'level01','groups':['knowledge'],'dataset':'TIGER-Lab/MMLU-Pro','url':'https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro','selection':'mmlu row12; 3600 and 8900 row0'},
 {'level':'level01','groups':['logic'],'dataset':'BIG-bench / BBH','url':'https://github.com/suzgunmirac/BIG-Bench-Hard','selection':'example12 of each named task'},
 {'level':'level01','groups':['math'],'dataset':'HuggingFaceH4/aime_2024','url':'https://huggingface.co/datasets/HuggingFaceH4/aime_2024','selection':'rows10,12,22'},
 {'level':'level01','groups':['code'],'dataset':'legacy code.jsonl snapshot','selection':'rows37,136,277,532','note':'Origin/license not established by local script; fixture excerpts only, not downloaded corpus.'},
 {'level':'level02','groups':['math'],'dataset':'HuggingFaceH4/aime_2024','url':'https://huggingface.co/datasets/HuggingFaceH4/aime_2024','selection':'rows7,12,14,1,17,18; row7 calibration; original problem source URLs retained in task records','fetch_url':'https://datasets-server.huggingface.co/first-rows?dataset=HuggingFaceH4%2Faime_2024&config=default&split=train'}]
manifest['notes'].append('Source identifiers/URLs are provenance, not a license grant. Review upstream rights before redistribution; full downloaded datasets intentionally omitted.')
p.write_text(json.dumps(manifest,indent=2)+'\n')
