"""One owner for frozen task identities, split selection and integrity checks."""
import hashlib
import json
import re
from pathlib import Path

DATA = Path(__file__).parent / 'data'

def load(level, split='score'):
    if not isinstance(level,str) or not re.fullmatch(r'level[0-9]{2,}',level) or split not in ('score', 'cal'):
        raise ValueError('expected registered levelNN and score/cal')
    manifest = json.loads((DATA / 'manifest.json').read_text())
    if level not in manifest['levels']:
        raise ValueError('Unknown evaluation level: '+level)
    raw = (DATA / (level + '.jsonl')).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != manifest['levels'][level]['sha256']:
        raise ValueError('Frozen suite SHA256 mismatch: ' + level)
    rows = [dict(json.loads(line), level=level) for line in raw.splitlines()]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate task id')
    return [r for r in rows if r['split'] == split], digest

def calibration():
    rows, digest = load('level02', 'cal')
    return [r for r in rows if r['category'] != 'agent'][:10], digest
