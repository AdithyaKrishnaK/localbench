"""Trusted local MLX worker. JSONL requests via stdin; no tools, downloads or execution."""
import sys,time,json,collections
from pathlib import Path
import argparse,os
from .capability import check
parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
args=parser.parse_args();cfg=json.loads(Path(args.config).read_text())
check()
import mlx.core as mx
from mlx_vlm.utils import load_model
from tokenizers import Tokenizer
from .pipeline import install
capacity=cfg['capacity']
if len(capacity)!=24 or any(type(n)!=int or not 32<=n<=128 for n in capacity):raise ValueError('24 capacities in 32..128 required')
offload=Path(os.environ.get('INKLING_OFFLOAD',os.path.expandvars(cfg['offload']))).expanduser().resolve()
if not (offload/'resident-0001.safetensors').is_file() or len(list((offload/'experts').glob('layer_*.safetensors')))!=24:
 raise RuntimeError('Prepared immutable Inkling offload layout required: resident + 24 expert layers')
mx.set_cache_limit(128*1024**2)
model=load_model(offload,expert_cache_gb=8)
lm=model.language_model
tok=Tokenizer.from_file(str(offload/'tokenizer.json'))
snapshot=install(lm,capacity)
mx.clear_cache();print('ready',snapshot(),file=sys.stderr,flush=True)
for line in sys.stdin:
 from ..transport import request
 r=request(json.loads(line));hard_eval=r.get('sampling','seeded')!='greedy';task=r['id'];prompt=r['prompt'];limit=r['limit']
 assert isinstance(prompt,str) and 0<len(prompt)<=20000 and type(limit)==int and 1<=limit<=2048
 if hard_eval:
  assert type(r['seed'])==int and 1<=r['seed']<=2**31-1
  mx.random.seed(r['seed'])
 ids=tok.encode('<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>'+prompt+'<|end_message|>',add_special_tokens=False).ids
 assert len(ids)<=4096
 cache=lm.make_cache();pos=0;output=[];t=time.perf_counter();base=snapshot();mx.reset_peak_memory()
 def forward(batch):
  global pos,visits
  visits=collections.Counter();logits=lm(mx.array([batch]),cache=cache).logits
  last=logits[0,-1]
  token=(mx.random.categorical(last.astype(mx.float32)/0.3) if hard_eval else mx.argmax(last)).item();pos+=len(batch)

  return token
 phase='prefill'
 for i in range(0,len(ids),64): token=forward(ids[i:i+64])
 first=time.perf_counter();mid=snapshot();phase='decode';output.append(token)
 while len(output)<limit and output[-1]!=200006:
  output.append(forward([output[-1]]))
 end=time.perf_counter()
 assert snapshot()['calls']-mid['calls']==48*(len(output)-1)
 print(json.dumps(dict(task=task,tracing=False,mid=mid,tokens=output,prompt_tokens=len(ids),generated=len(output),ttft=first-t,elapsed=end-t,peak_mlx=mx.get_peak_memory(),before=base,after=snapshot(),finish='stop' if output[-1]==200006 else 'length',answer=tok.decode(output,skip_special_tokens=False).rpartition('<|message_model|><|content_text|>')[2].partition('<|end_message|>')[0])),flush=True)
