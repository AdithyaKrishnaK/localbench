"""Thin trusted orchestration. All interpretation/grading/reporting runs inside SRT."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from .runtime import config, sandbox_command, sandbox_run, stop_process, worker, track_process, stop_all, inference_lock
from .telemetry import Monitor


def _metadata(directory,value):
    with (Path(directory)/'run.json').open('x') as f:json.dump(value,f,indent=2)


def _report(args,directory,safety=False):
    # Input results are read-only; sandbox writes only to a fresh private staging dir.
    with tempfile.TemporaryDirectory(prefix='localbench-report-') as staging:
        sandbox_run('localbench.report',[str(Path(directory).resolve())]+(['--safety'] if safety else []),staging,args.srt)


def evaluate(args,cfg):
    if getattr(args,'concurrency',1)>1:
        from .eval_concurrency import evaluate as concurrent_evaluate
        concurrent_evaluate(args,cfg)
        _report(args,Path(args.output).resolve())
        return
    run=Path(args.output).resolve();run.mkdir(parents=True,exist_ok=False)
    _metadata(run,dict(operation='eval',level=args.level,split=args.split,passes=args.passes,backend=cfg['backend'],config=cfg))
    command=sandbox_command('localbench.evals.agent',['eval','--level',args.level,'--split',args.split,'--passes',str(args.passes),'--output',str(run/'results.jsonl')],run,args.srt)
    with worker(cfg,run) as (inference,pid), Monitor(pid,run/'telemetry.jsonl'):
        agent=track_process(subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,start_new_session=True))
        try:
            while True:
                line=agent.stdout.readline(65537)
                if not line:break
                if len(line)>65536:raise ValueError('sandbox request too large')
                reply=inference.ask(json.loads(line))
                agent.stdin.write((json.dumps(reply)+'\n').encode());agent.stdin.flush()
            if agent.wait()!=0:raise RuntimeError('sandbox agent failed; incomplete results are not scores')
        finally:stop_process(agent)
    _report(args,run)


def profile(args,cfg,concurrency):
    run=Path(args.output).resolve();run.mkdir(parents=True,exist_ok=False)
    # Common calibration selection is CPU work, executed in SRT, not inference process.
    result=sandbox_run('localbench.evals.agent',['profile-requests'],run,args.srt,capture_output=True,text=True)
    requests=[json.loads(line) for line in result.stdout.splitlines()]
    if len(requests)!=10:raise ValueError('expected ten calibration cases')
    with worker(cfg,run,concurrency) as (inference,pid):
        warmup=inference.ask(dict(id='warmup',prompt='Reply only OK',limit=8,seed=982100))
        (run/'warmup.json').write_text(json.dumps(warmup))
        start=time.monotonic()
        def call(req):
            begin=time.monotonic()-start
            try:
                result=inference.ask(req)
                return dict(start=begin,end=time.monotonic()-start,request=req,result=result)
            except Exception as e:return dict(start=begin,end=time.monotonic()-start,request=req,id=req['id'],error=type(e).__name__+': '+str(e)[:500])
        with Monitor(pid,run/'telemetry.jsonl'), concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            with (run/'raw.jsonl').open('x') as f:
                for row in pool.map(call,requests):print(json.dumps(row),file=f,flush=True)
        elapsed=time.monotonic()-start
    _metadata(run,dict(operation='profile',concurrency=concurrency,backend=cfg['backend'],config=cfg,wall_seconds=elapsed,warmup_excluded=True,cases=10,token_limit=512))
    with (run/'raw.jsonl').open() as raw,(run/'results.jsonl').open('x') as out:
        sandbox_run('localbench.evals.agent',['profile-grade'],run,args.srt,stdin=raw,stdout=out)
    _report(args,run,safety=True)


def doctor(args):
    checks={'python':sys.version,'python_supported':sys.version_info>=(3,12),'srt':shutil.which('srt'),'models_installed_by_setup':False,'srt_policy_exists':Path(args.srt).is_file()}
    if args.config:
        cfg=config(args.config);checks['backend']=cfg['backend']
        if cfg['backend']=='inkling':
            python=os.environ.get('INKLING_PYTHON',cfg.get('python','python3'))
            env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parent.parent))
            try:
                result=subprocess.run([python,'-m','localbench.inferences.inkling.capability'],capture_output=True,text=True,env=env,timeout=30)
                checks['inkling']=json.loads(result.stdout);checks['backend_available']=result.returncode==0
            except (OSError,ValueError,subprocess.TimeoutExpired) as e:checks.update(backend_available=False,error=str(e))
        elif cfg['backend']=='muse':
            executable=os.path.expandvars(cfg.get('executable','muse-inference'))
            model=Path(os.path.expandvars(cfg['model'])).expanduser()
            checks.update(executable=executable,backend_available=bool(shutil.which(executable)) and model.is_file() and model.stat().st_size==16239454976,model_exists=model.is_file(),model_size=model.stat().st_size if model.is_file() else None,required_muse_version='0.1.0rc7',required_muse_python='3.12')
    print(json.dumps(checks,indent=2))
    return 0 if checks['srt'] and checks['srt_policy_exists'] and checks['python_supported'] and checks.get('backend_available',True) else 1


def main():
    os.environ.setdefault('LOCALBENCH_DATA',str(Path(os.environ.get('XDG_DATA_HOME',str(Path.home()/'.local/share')))/'localbench'))
    p=argparse.ArgumentParser(prog='localbench',description=__doc__)
    p.add_argument('--srt',default='configs/srt.json',help='SRT base settings (network always disabled for CPU work)')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('eval','profile'):
        q=sub.add_parser(name);q.add_argument('--config',required=True);q.add_argument('--output',required=True)
        if name=='eval':
            q.add_argument('--level',default='level02',help='Frozen level name registered in suite manifest (levelNN)');q.add_argument('--split',choices=['score','cal'],default='score');q.add_argument('--passes',type=int,choices=[1,3],default=1)
            q.add_argument('--concurrency',type=int,choices=[1,2,3,4],default=1,help='Independent eval agent lanes sharing one Muse server (default serial)')
        else:q.add_argument('--concurrency',type=int,choices=[1,2,3,4],default=1)
    q=sub.add_parser('report');q.add_argument('directory');q.add_argument('--safety',action='store_true')
    q=sub.add_parser('compare');q.add_argument('directories',nargs='+')
    q=sub.add_parser('doctor',aliases=['setup-check']);q.add_argument('--config')
    args=p.parse_args()
    import signal
    def cancelled(sig,frame):
        stop_all()
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,cancelled);signal.signal(signal.SIGINT,cancelled)
    try:
        if args.command in ('doctor','setup-check'):raise SystemExit(doctor(args))
        if args.command=='compare':
            with tempfile.TemporaryDirectory(prefix='localbench-compare-') as staging:
                sandbox_run('localbench.report',[*map(lambda d:str(Path(d).resolve()),args.directories),'--compare'],staging,args.srt)
        elif args.command=='report':_report(args,args.directory,args.safety)
        else:
            if not shutil.which('srt'):raise RuntimeError('SRT required; no host fallback')
            cfg=config(args.config)
            with inference_lock():
                if args.command=='eval':evaluate(args,cfg)
                else:profile(args,cfg,args.concurrency)
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError,TimeoutError) as error:
        p.exit(1,'localbench: '+str(error)+'\n')
