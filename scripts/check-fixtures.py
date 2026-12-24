"""Offline fixture/provenance check; no legacy sources required in a clean clone."""
import os
if os.environ.get('SANDBOX_RUNTIME')!='1':raise RuntimeError('Use scripts/check-fixtures.sh; SRT required')
from localbench.evals.suites import load,calibration
for level,count in [('level01',20),('level02',40)]:
    rows,digest=load(level)
    if len(rows)!=count:raise ValueError('wrong score count')
    print(level,count,digest)
rows,digest=load('level02','cal')
if len(rows)!=12:raise ValueError('wrong calibration count')
score,_=load('level02')
if {r['id'] for r in rows}&{r['id'] for r in score}:raise ValueError('overlapping calibration')
if len(calibration()[0])!=10:raise ValueError('profile case count')
