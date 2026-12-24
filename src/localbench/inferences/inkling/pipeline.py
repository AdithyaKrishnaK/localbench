"""One sequence, one Metal stream. I/O threads never touch MLX or LRU state."""
import os,time,atexit
from concurrent.futures import ThreadPoolExecutor
import mlx.core as mx
from .slots import Slots,OffloadedSwitchGLU

class Pipeline(Slots):
 def __init__(self,sm,n,pool):
  super().__init__(sm,n)
  self.pool=pool;self.barriers=self.jobs=self.fast=0;self.tail_s=0.
  width=len(self.blocks)//3
  assert width in (2,3) and len(self.blocks)==3*width
  self.parts=[self.blocks[i*width:(i+1)*width] for i in range(3)]
  if n==128:
   # Immutable identity mapping; no CPU readback on any visit.
   for j in range(128):self.fill(j,j);self.lru[j]=j
   self.misses=128
 def read_part(self,k,work):
  fd=self.f.fileno()
  for expert,slot in work:
   for sources,views,size in self.parts[k]:
    if size:
     if os.preadv(fd,[views[slot]],sources[expert])!=size:raise IOError('short expert read')
    else:views[slot][:]=sources[expert]
 def run(self,sm,x,ids):
  if self.n==128:
   self.calls+=1;self.fast+=1;self.hits+=ids.size
   return self.apply(sm,x,ids)
  if x.shape[1]!=1:return super().run(sm,x,ids)
  assert ids.shape==(1,1,8)
  self.calls+=1;self.barriers+=1
  # Materialization depends on the preceding MoE; no writes into in-flight slots.
  row=ids.tolist()[0][0];lru=self.lru;missing=[]
  for j in row:
   if j in lru:lru.move_to_end(j)
   else:missing.append(j)
  self.hits+=8-len(missing);self.misses+=len(missing)
  if not missing:return self.apply(sm,x,mx.array([[[lru[j] for j in row]]],mx.uint32))
  work=[]
  for j in missing:
   slot=len(lru) if len(lru)<self.n else lru.popitem(last=False)[1]
   work.append((j,slot));lru[j]=slot
  self.bytes+=len(work)*sum(size for _,_,size in self.blocks);self.jobs+=1
  start=time.perf_counter()
  down=self.pool.submit(self.read_part,2,work);up=self.pool.submit(self.read_part,1,work)
  self.read_part(0,work)
  ix=mx.array([[[lru[j] for j in row]]],mx.uint32)
  def project(k,v):
   w,s,kw=self.bank[k]
   return mx.gather_qmm(v,w,s,None,rhs_indices=ix,**kw).astype(v.dtype)
  v=mx.expand_dims(x,(-2,-3));gate=project(0,v)
  if not up.done():mx.async_eval(gate)
  up.result();act=sm.activation(project(1,v),gate)
  if not down.done():mx.async_eval(act)
  t=time.perf_counter();down.result();end=time.perf_counter()
  self.tail_s+=end-t;self.load_s+=end-start
  return project(2,act).squeeze(-2)

def install(lm,cap):
 assert len(cap)==24 and all(type(n)==int and 32<=n<=128 for n in cap)
 pool=ThreadPoolExecutor(max_workers=2);atexit.register(pool.shutdown)
 banks=[Pipeline(layer.mlp.switch_mlp,cap[i],pool) for i,layer in enumerate(lm.model.layers)]
 OffloadedSwitchGLU.down_proj=None
 def invoke(sm,x,idx):return banks[sm.layer_id].run(sm,x,idx)
 OffloadedSwitchGLU.__call__=invoke
 def snapshot():
  result={k:sum(getattr(b,k) for b in banks) for k in ('hits','misses','calls','load_s','bytes','barriers','jobs','fast','tail_s')}
  result.update(resident_experts=sum(len(b.lru) for b in banks),resident_bytes=sum(len(b.lru)*b.slot_bytes for b in banks),budget_bytes=sum(b.n*b.slot_bytes for b in banks),evictions=sum(b.misses-len(b.lru) for b in banks),metadata_reloads=0)
  return result
 return snapshot
