"""One fail-closed launcher for tests, fixture checks/generation and CPU helpers.
Usage: python scripts/cpu.py unittest discover -s tests -v
       python scripts/cpu.py scripts.generate_level02 --aime /data/aime.json --output /data/suite.jsonl
Output paths must be inside LOCALBENCH_CPU_OUTPUT, if set; default private temporary staging.
"""
import os,sys,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from localbench.runtime import sandbox_run
if len(sys.argv)<2:raise SystemExit('Module and arguments required')
if os.environ.get('LOCALBENCH_CPU_OUTPUT'):
    # New output directory only: don't grant write access to an existing input tree.
    directory=Path(os.environ['LOCALBENCH_CPU_OUTPUT']).resolve();directory.mkdir(parents=True,exist_ok=False)
    sandbox_run(sys.argv[1],sys.argv[2:],directory)
else:
    with tempfile.TemporaryDirectory(prefix='localbench-cpu-') as directory:
        sandbox_run(sys.argv[1],sys.argv[2:],directory)
