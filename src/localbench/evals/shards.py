"""Sandbox-only canonical eval partitioning and fail-closed result merge.

Partition by original suite index, never renumber indices within a lane: seeded
protocol stays identical to serial evaluation. Each lane owns whole incidents.
"""
import json
from pathlib import Path
from .grading import require_sandbox
from .suites import load


def partition(rows, index, count):
    require_sandbox()
    if type(count) is not int or not 1<=count<=4 or type(index) is not int or not 0<=index<count:
        raise ValueError('shard index/count must select one of 1..4 lanes')
    return [(idx,row) for idx,row in enumerate(rows) if idx%count==index]


def merge(directory,level,split,passes,count):
    require_sandbox()
    if passes not in (1,3):raise ValueError('passes must be 1 or 3')
    rows,digest=load(level,split)
    partition(rows,0,count)
    byid={row['id']:(idx,row) for idx,row in enumerate(rows)}
    intended={(trial,row['id']) for trial in range(passes) for row in rows}
    collected={}
    directory=Path(directory)
    for lane in range(count):
        path=directory/f'shard-{lane}'/'results.jsonl'
        raw=path.read_text()
        if raw and not raw.endswith('\n'):raise ValueError('incomplete shard last line')
        for line in raw.splitlines():
            record=json.loads(line);identity=(record['trial'],record['id'])
            if identity not in intended or identity in collected:raise ValueError('unexpected/duplicate shard attempt')
            idx,row=byid[record['id']]
            if idx%count!=lane or record.get('shard_index')!=lane or record.get('shard_count')!=count:
                raise ValueError('wrong canonical shard membership')
            if record.get('digest')!=digest or record.get('level')!=level or record.get('split')!=split or record.get('category')!=row['category']:
                raise ValueError('shard suite/protocol mismatch')
            trace=record['trace']
            if not 1<=len(trace)<=(13 if row['category']=='agent' else 1):raise ValueError('invalid shard turn count')
            limit=384 if row['category']=='agent' else row.get('limit',2048)
            sampling='greedy' if level=='level01' else 'seeded'
            for turn,item in enumerate(trace):
                request=item['request'];seed=721123+record['trial']*10000+idx*100+turn
                if request['id']!=row['id'] or request['seed']!=seed or item['seed']!=seed or request['limit']!=limit or request['sampling']!=sampling:
                    raise ValueError('shard canonical seed/budget mismatch')
                if turn==0 and request['prompt']!=row['prompt']:raise ValueError('shard original prompt mismatch')
                if item['result']['task']!=row['id']:raise ValueError('shard response identity mismatch')
            if record['metrics']['correct']!=int(record['status']=='correct'):raise ValueError('shard score/status mismatch')
            collected[identity]=record
    if set(collected)!=intended:raise ValueError('incomplete shard collection; refusing scored result')
    # Validate everything before creating the final exclusive output.
    output=directory/'results.jsonl'
    with output.open('x') as f:
        for trial in range(passes):
            for row in rows:print(json.dumps(collected[trial,row['id']]),file=f)
    return len(collected)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('directory')
    parser.add_argument('--level',required=True);parser.add_argument('--split',required=True)
    parser.add_argument('--passes',type=int,required=True);parser.add_argument('--shard-count',type=int,required=True)
    args=parser.parse_args()
    print(merge(args.directory,args.level,args.split,args.passes,args.shard_count))
