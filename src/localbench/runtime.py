"""Fail-closed sandbox launch and owned trusted inference process lifetimes."""
import contextlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time


_OWNED=[]
def track_process(p):
    _OWNED.append(p);return p

def stop_all():
    for p in reversed(_OWNED.copy()):stop_process(p)

@contextlib.contextmanager
def inference_lock():
    import fcntl
    data=Path(os.environ['LOCALBENCH_DATA']).expanduser();data.mkdir(parents=True,exist_ok=True)
    with (data/'.inference.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another localbench inference run owns the lock')
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)

def stop_process(p):
    if p in _OWNED:_OWNED.remove(p)
    if p.poll() is None:
        try:
            os.killpg(p.pid,signal.SIGTERM)
            p.wait(timeout=10)
        except ProcessLookupError:pass
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait()


def sandbox_command(module, args, run_dir, settings='configs/srt.json'):
    executable=shutil.which('srt')
    if not executable:raise RuntimeError('SRT executable required; install @anthropic-ai/sandbox-runtime. No host fallback.')
    run=Path(run_dir).resolve();run.mkdir(parents=True,exist_ok=True)
    config=json.loads(Path(settings).read_text())
    config['network']={'allowedDomains':[],'deniedDomains':[]}
    filesystem=config.setdefault('filesystem',{})
    filesystem['allowWrite']=[str(run)]
    # The launch settings and package sources are immutable even inside run_dir.
    source=Path(__file__).resolve().parent
    filesystem['denyWrite']=list(set(filesystem.get('denyWrite',[])+[str(source),str(Path(settings).resolve()),str(run/'sandbox.json')]))
    generated=run/'sandbox.json'
    if generated.exists():
        if generated.is_symlink() or generated.read_text()!=json.dumps(config):
            raise ValueError('sandbox settings already exist or differ')
    else:
        with generated.open('x') as f:f.write(json.dumps(config))
    # Source checkout and editable installs work without leaking caller PYTHONPATH.
    command='env '+shlex.join(['LOCALBENCH_SANDBOX=1','TMPDIR='+str(run),'PYTHONPATH='+str(source.parent),sys.executable,'-m',module,*map(str,args)])
    return [executable,'-s',str(generated),'-c',command]


def sandbox_run(module,args,run_dir,settings='configs/srt.json',**kwargs):
    return subprocess.run(sandbox_command(module,args,run_dir,settings),check=True,**kwargs)


def config(path):
    value=json.loads(Path(path).read_text())
    if value.get('backend') not in ('muse','fermion','inkling','jsonl','http'):
        raise ValueError('backend must be muse/fermion/inkling/jsonl/http')
    value['_path']=str(Path(path).resolve())
    return value


@contextlib.contextmanager
def worker(cfg,run_dir,concurrency=1):
    from .inferences.transport import HTTPWorker, FermionHTTPWorker, JSONLWorker
    if concurrency not in (1,2,3,4):raise ValueError('concurrency must be 1..4')
    server=None;adapter=None
    with open(Path(run_dir)/'inference.stderr','xb') as log:
        try:
            if cfg['backend']=='muse':
                model=Path(os.path.expandvars(cfg['model'])).expanduser().resolve()
                if not model.is_file():raise ValueError('missing Muse export; run scripts/download.sh')
                host='127.0.0.1';port=int(cfg.get('port',18473))
                with socket.socket() as probe:probe.bind((host,port)) # never attach to an occupied server
                command=[os.path.expanduser(os.path.expandvars(cfg.get('executable','muse-inference'))),'serve','--model',str(model),'--host',host,'--port',str(port),'--context','8192','--prefix-cache-entries','0','--concurrency',str(concurrency),'--dflash' if cfg.get('dflash',False) else '--no-dflash']
                server=track_process(subprocess.Popen(command,stdout=log,stderr=log,start_new_session=True))
                adapter=HTTPWorker(f'http://{host}:{port}/v1/')
                for _ in range(150):
                    if server.poll() is not None:raise RuntimeError('Muse exited; inspect inference.stderr')
                    try:adapter.ready();break
                    except (OSError,ValueError,KeyError,IndexError):time.sleep(1)
                else:raise TimeoutError('Muse readiness timeout')
            elif cfg['backend']=='fermion':
                if concurrency!=1:raise ValueError('Fermion Apple Silicon adapter currently supports concurrency=1 only')
                model=Path(os.path.expandvars(cfg['model'])).expanduser().resolve()
                if not model.is_file():raise ValueError('missing Neutrino-2 model; acquire verified weights separately')
                speculative=cfg.get('speculative',True)
                if type(speculative) is not bool:raise ValueError('speculative must be boolean')
                host='127.0.0.1';port=int(cfg.get('port',18474))
                effort=cfg.get('effort','medium')
                adapter=FermionHTTPWorker(f'http://{host}:{port}/v1/',effort=effort)
                command=[os.path.expanduser(os.path.expandvars(cfg.get('executable','.venv-fermion/bin/fermion'))),'serve','neutrino-2','--host',host,'--port',str(port),'--kv',cfg.get('kv','auto'),'--ctx',str(cfg.get('context','32k')),'--effort',effort]
                if speculative:
                    draft=Path(os.path.expandvars(cfg['draft'])).expanduser().resolve()
                    if not draft.is_file():raise ValueError('missing Neutrino-2 draft; acquire verified weights or set speculative=false')
                    command+=['--spec',str(draft)]
                    if cfg.get('force_spec',False):command+=['--force-spec']
                else:command+=['--no-spec']
                with socket.socket() as probe:probe.bind((host,port))
                # The CLI positional alias and --model cannot be combined. The
                # documented vendor override selects our existing local file.
                env=dict(os.environ,FERMION_NEUTRINO2_MODEL=str(model),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',FERMION_NO_PREFIX_AUTOWARM='1',COLLIDER_NO_PREFIX_CACHE='1')
                server=track_process(subprocess.Popen(command,stdout=log,stderr=log,start_new_session=True,env=env))
                for _ in range(150):
                    if server.poll() is not None:raise RuntimeError('Fermion exited; inspect inference.stderr')
                    try:adapter.ready();break
                    except (OSError,ValueError,KeyError,IndexError):time.sleep(1)
                else:raise TimeoutError('Fermion readiness timeout')
            elif cfg['backend']=='http':
                adapter=HTTPWorker(cfg['url']);adapter.ready()
            else:
                if concurrency!=1:raise ValueError('single-sequence JSONL workers require concurrency=1')
                if cfg['backend']=='inkling':
                    python=os.environ.get('INKLING_PYTHON',os.path.expandvars(cfg.get('python','python3')))
                    command=[python,'-m','localbench.inferences.inkling.bounded','--config',str(Path(cfg['_path']).resolve())]
                else:command=cfg['command']
                if not isinstance(command,list) or not all(isinstance(v,str) for v in command):raise ValueError('command must be a trusted argv list')
                with _pythonpath():
                    adapter=JSONLWorker(command,log)
            yield adapter,server.pid if server else getattr(getattr(adapter,'process',None),'pid',None)
        finally:
            if adapter:adapter.close()
            if server:stop_process(server)

@contextlib.contextmanager
def _pythonpath():
    previous=os.environ.get('PYTHONPATH')
    os.environ['PYTHONPATH']=str(Path(__file__).resolve().parent.parent)
    try:yield
    finally:
        if previous is None:os.environ.pop('PYTHONPATH',None)
        else:os.environ['PYTHONPATH']=previous
