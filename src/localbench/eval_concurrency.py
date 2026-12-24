"""Trusted concurrent relay: one Muse server, independent sandbox agent lanes.

The host never interprets tasks or grades responses. Canonical partitioning,
incident state, seeds, scoring and final result validation belong to SRT.
"""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import time
from .runtime import sandbox_command,sandbox_run,worker,track_process,stop_process,stop_all
from .telemetry import Monitor,sample
from .eval_safety import MemoryGate


def _relay(process,inference):
    try:
        while True:
            line=process.stdout.readline(65537)
            if not line:break
            if len(line)>65536:raise ValueError('sandbox request too large')
            reply=inference.ask(json.loads(line))
            process.stdin.write((json.dumps(reply)+'\n').encode());process.stdin.flush()
        if process.wait()!=0:raise RuntimeError('sandbox eval lane failed; incomplete shards are not scores')
    finally:
        stop_process(process)
        process.stdin.close();process.stdout.close()


def evaluate(args,cfg):
    count=args.concurrency
    if count not in (2,3,4):raise ValueError('concurrent evaluation requires 2..4 lanes')
    if cfg['backend']!='muse':raise ValueError('concurrent scored evaluation currently requires one owned Muse server')
    run=Path(args.output).resolve();run.mkdir(parents=True,exist_ok=False)
    metadata=dict(operation='eval',level=args.level,split=args.split,passes=args.passes,backend=cfg['backend'],config=cfg,concurrency=count,partition='canonical task index modulo concurrency; whole incident per lane',memory_scope='inference server process tree RSS; sandbox graders excluded',wall_scope='backend readiness to all agent lanes finished; startup and final merge/report excluded')
    with (run/'run.json').open('x') as f:json.dump(metadata,f,indent=2)
    commands=[]
    for lane in range(count):
        directory=run/f'shard-{lane}';directory.mkdir()
        command=sandbox_command('localbench.evals.agent',['eval','--level',args.level,'--split',args.split,'--passes',str(args.passes),'--shard-index',str(lane),'--shard-count',str(count),'--output',str(directory/'results.jsonl')],directory,args.srt)
        commands.append((directory,command))
    with worker(cfg,run,concurrency=count) as (inference,pid),Monitor(pid,run/'telemetry.jsonl'):
        started=time.monotonic();processes=[];logs=[];gate=MemoryGate()
        pool=concurrent.futures.ThreadPoolExecutor(max_workers=count)
        try:
            gate.check(sample(pid))
            for directory,command in commands:
                log=(directory/'agent.stderr').open('xb');logs.append(log)
                processes.append(track_process(subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,start_new_session=True)))
            futures=[pool.submit(_relay,process,inference) for process in processes]
            remaining=set(futures)
            while remaining:
                done,remaining=concurrent.futures.wait(remaining,timeout=.5,return_when=concurrent.futures.FIRST_COMPLETED)
                gate.check(sample(pid))
                for future in done:future.result()
            metadata['memory_safety']=gate.finish()
        except BaseException:
            # Kill lanes AND shared server before joining threads, to interrupt
            # blocked pipe/HTTP reads. The inference lock ensures exclusive work.
            stop_all()
            raise
        finally:
            for process in processes:stop_process(process)
            pool.shutdown(wait=True,cancel_futures=True)
            for log in logs:log.close()
        metadata['eval_wall_seconds']=time.monotonic()-started
    # Merge validates all shard files before exclusive final output creation.
    with (run/'run.complete.json').open('x') as f:json.dump(metadata,f,indent=2)
    (run/'run.complete.json').replace(run/'run.json')
    sandbox_run('localbench.evals.shards',[str(run),'--level',args.level,'--split',args.split,'--passes',str(args.passes),'--shard-count',str(count)],run,args.srt,stdout=subprocess.DEVNULL)
