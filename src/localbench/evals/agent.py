"""Runs in SRT. JSON requests only on stdout. No model-created commands."""
from .grading import Incident, grade, require_sandbox
from .suites import load, calibration
import json, sys, time

def evaluate(row,trial,idx,ask):
    require_sandbox()
    agent=Incident(row) if row['category']=='agent' else None
    prompt=row['prompt'];trace=[];status='turn_limit';start=time.monotonic()
    for turn in range(13 if agent else 1):
        request=dict(id=row['id'],prompt=prompt,limit=384 if agent else row.get('limit',2048),seed=721123+trial*10000+idx*100+turn)
        request['sampling']='greedy' if row.get('level')=='level01' else 'seeded'
        x=ask(request)
        if x['task']!=request['id']:raise ValueError('task mismatch')
        text=x.get('answer') or ''
        cap=x.get('finish')=='length'
        trace.append(dict(seed=request['seed'],request=request,result=x))
        if cap:status='truncated';break
        if time.monotonic()-start>1200:status='timeout';break
        if not agent:status=grade(row,text);break
        final,result=agent.step(text);trace[-1]['feedback']=result
        if final:status=final;break
        prompt+='\nAction: '+text[:220]+'\nResult: '+result+'\nNext JSON action:'
    xs=[a['result'] for a in trace];timed=[x for x in xs if x['ttft'] is not None and x['generated']>1 and x['ttft']<x['elapsed']]
    m=dict(correct=int(status=='correct'),turns=len(xs),calls=sum(bool(a.get("feedback")) for a in trace),errors=agent.errors if agent else 0,tokens=sum(x['generated'] for x in xs),seconds=sum(x['elapsed'] for x in xs),steps=sum(x['generated']-1 for x in timed),decode_s=sum(x['elapsed']-x['ttft'] for x in timed),unmeasured=len(xs)-len(timed),task_latency_seconds=time.monotonic()-start,peak_mlx=max(x.get('peak_mlx',0) for x in xs))
    return dict(id=row['id'],category=row['category'],trial=trial,status=status,metrics=m,trace=trace)

def ask(req):
    print(json.dumps(req),flush=True);return json.loads(input())
def main():
    require_sandbox()
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('operation', choices=['eval','profile-requests','profile-grade'])
    p.add_argument('--level',default='level02');p.add_argument('--split',default='score')
    p.add_argument('--passes',type=int,default=1);p.add_argument('--output')
    p.add_argument('--shard-index',type=int,default=0);p.add_argument('--shard-count',type=int,default=1)
    args=p.parse_args()
    if args.operation=='profile-requests':
        rows,digest=calibration()
        for i,r in enumerate(rows):print(json.dumps(dict(id=r['id'],prompt=r['prompt'],limit=512,seed=982113+i)),flush=True)
        return
    if args.operation=='profile-grade':
        rows,digest=calibration();byid={r['id']:r for r in rows}
        expected={r['id']:dict(id=r['id'],prompt=r['prompt'],limit=512,seed=982113+i) for i,r in enumerate(rows)}
        for line in sys.stdin:
            record=json.loads(line)
            req=record['request']
            if req!=expected.get(req.get('id')):raise ValueError('profile request protocol mismatch')
            if 'result' in record:
                v=record['result'];record['status']='truncated' if v.get('finish')=='length' else grade(byid[v['task']],v.get('answer') or '')
            else:record['status']='transport_error'
            record['digest']=digest
            print(json.dumps(record),flush=True)
        return
    rows,digest=load(args.level,args.split)
    if not rows:raise ValueError('split has no tasks')
    from .shards import partition
    selected=partition(rows,args.shard_index,args.shard_count)
    if args.passes not in (1,3):raise ValueError('passes must be 1 or 3')
    with open(args.output,'x') as f:
        for trial in range(args.passes):
            for idx,row in selected:
                result=evaluate(row,trial,idx,ask)
                result.update(digest=digest,level=args.level,split=args.split)
                if args.shard_count>1:result.update(shard_index=args.shard_index,shard_count=args.shard_count)
                print(json.dumps(result),file=f,flush=True)

if __name__=='__main__':main()
