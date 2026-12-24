"""Optional trusted fetch of original AIME dataset-server response; no grading.
Downloaded source is not distributed. Verify SHA before using generator in SRT.
"""
import argparse,hashlib,json,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('output');args=p.parse_args()
manifest=json.loads(Path('src/localbench/evals/data/manifest.json').read_text())
expected=manifest['legacy']['hard/aime.json']['sha256']
path=Path(args.output)
if path.exists():raw=path.read_bytes()
else:
    url='https://datasets-server.huggingface.co/first-rows?dataset=HuggingFaceH4%2Faime_2024&config=default&split=train'
    with urllib.request.urlopen(url,timeout=60) as f:raw=f.read(2_000_000)
if hashlib.sha256(raw).hexdigest()!=expected:
    raise SystemExit('Dataset server snapshot bytes changed; refusing frozen regeneration. Use the supplied task fixture; do not rewrite benchmark.')
if not path.exists():
    with path.open('xb') as f:f.write(raw)
print(expected,str(path))
