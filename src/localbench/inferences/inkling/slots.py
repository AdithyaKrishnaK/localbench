"""Single-stream prototype for this Inkling 2 Mini mixed MLX checkpoint only.
CPU readinto writes dedicated, contiguous shared buffers. Never run concurrently:
prior calls must have completed before overwriting a slot. Routing readback
is a dependency fence in this sequential model, not a general concurrency lock.
"""
import json,struct,time,collections
from pathlib import Path
import mlx.core as mx
import numpy as np
from .packed import Packed,OffloadedSwitchGLU

class Slots(Packed):
 def __init__(self,sm,capacity):
  assert 8<=capacity<=128 and sm.store.num_experts==128
  assert all(getattr(sm,k) is None for k in ['gate_scale','out_scale','gate_bias','up_bias','down_bias'])
  self.n=capacity;self.lid=sm.layer_id;self.lru=collections.OrderedDict();self.misses=self.hits=self.bytes=self.calls=0;self.load_s=0.
  self.f=open(sm.store._paths[self.lid],'rb',buffering=0);h=self.f.read(8);meta=json.loads(self.f.read(struct.unpack('<Q',h)[0]));start=self.f.tell()
  self.bank=[];self.blocks=[];self.slot_bytes=0
  for name in ('gate','up','down'):
   group,bits,mode=getattr(sm,name+'_quant');assert mode in ('nvfp4','mxfp8')
   def tensor(suffix,dtype,tag):
    entries=[meta[f'e{i}.{name}_proj.{suffix}'] for i in range(128)]
    shape=entries[0]['shape'];x=mx.zeros((capacity,*shape),dtype);a=np.asarray(x)
    assert a.flags.writeable and a.flags.c_contiguous and not a.flags.owndata
    size=a.nbytes//capacity;self.slot_bytes+=size
    assert all(t['shape']==shape and t['dtype']==tag and t['data_offsets'][1]-t['data_offsets'][0]==size for t in entries)
    self.blocks.append(([start+t['data_offsets'][0] for t in entries],[memoryview(a[i]).cast('B') for i in range(capacity)],size));return x
   weight=tensor('weight',mx.uint32,'U32');scales=tensor('scales',mx.uint8,'U8');g=None
   if mode=='nvfp4':
    # One global scalar per expert: convert to MLX scale convention once.
    g=mx.zeros((capacity,),mx.float32);ga=np.asarray(g);assert ga.flags.writeable and not ga.flags.owndata
    factors=[]
    for i in range(128):
     item=meta[f'e{i}.{name}_proj.weight_scale_2'];assert item['dtype']=='F32' and item['shape']==[]
     self.f.seek(start+item['data_offsets'][0]);factors.append(struct.pack('<f',2688.*struct.unpack('<f',self.f.read(4))[0]))
    self.blocks.append((factors,[memoryview(ga[i:i+1]).cast('B') for i in range(capacity)],0));self.slot_bytes+=4
   self.bank.append((weight,scales,dict(group_size=group,bits=bits,mode=mode,global_scale=g,transpose=True)))
 def fill(self,j,slot):
  for sources,buffers,size in self.blocks:
   if size:
    self.f.seek(sources[j]);got=self.f.readinto(buffers[slot]);
    if got!=size:raise IOError('short expert read')
    self.bytes+=size
   else:buffers[slot][:]=sources[j]
 def run(self,sm,x,ids):
  assert x.shape[0]==1 and ids.shape[-1]==8
  # Processing the current router output waits for the previous layer/pass.
  rows=ids.tolist()[0];unique=dict.fromkeys(i for row in rows for i in row);lru=self.lru
  if len(unique)>self.n:
   split=len(rows)//2;assert split>0
   left=self.run(sm,x[:,:split],ids[:,:split]);mx.eval(left)
   right=self.run(sm,x[:,split:],ids[:,split:]);return mx.concatenate([left,right],axis=1)
  missing=[];self.calls+=1
  for j in unique:
   if j in lru:lru.move_to_end(j)
   else:missing.append(j)
  self.hits+=len(unique)-len(missing);self.misses+=len(missing)
  if missing:
   t=time.perf_counter()
   for j in missing:
    slot=len(lru) if len(lru)<self.n else lru.popitem(last=False)[1]
    self.fill(j,slot);lru[j]=slot
   self.load_s+=time.perf_counter()-t
  local=mx.array([[[lru[j] for j in row] for row in rows]],dtype=mx.uint32)
  return self.apply(sm,x,local)

def install(lm,capacity):
 banks=[Slots(layer.mlp.switch_mlp,capacity if isinstance(capacity,int) else capacity[i]) for i,layer in enumerate(lm.model.layers)]
 OffloadedSwitchGLU.down_proj=None
 def invoke(sm,x,idx):return banks[sm.layer_id].run(sm,x,idx)
 OffloadedSwitchGLU.__call__=invoke
 def snapshot():
  result={k:sum(getattr(b,k) for b in banks) for k in ('hits','misses','calls','load_s','bytes')}
  result.update(resident_experts=sum(len(b.lru) for b in banks),resident_bytes=sum(len(b.lru)*b.slot_bytes for b in banks),budget_bytes=sum(b.n*b.slot_bytes for b in banks),evictions=sum(b.misses-len(b.lru) for b in banks),metadata_reloads=0)
  return result
 return snapshot
