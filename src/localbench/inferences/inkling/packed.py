"""Inkling 2 Mini, MLX-VLM 0.8.3. Experimental all-resident decode path only."""
import mlx.core as mx
from mlx_vlm.models.switch_layers import OffloadedSwitchGLU

class Packed:
    def __init__(self, sm):
        # Keep one contiguous table per projection; no CPU routing or per-step stack.
        assert isinstance(sm,OffloadedSwitchGLU) and sm.store.num_experts==128
        assert all(getattr(sm,k) is None for k in ['gate_scale','out_scale','gate_bias','up_bias','down_bias'])
        lid=sm.layer_id; store=sm.store;self.bank=[]
        selected=store.get_many(lid,range(128))
        for j,name in enumerate(['gate','up','down']):
            group,bits,mode=getattr(sm,name+'_quant'); assert mode in ('nvfp4','mxfp8')
            rows=[selected[i][j] for i in range(128)]
            assert all(s is not None and b is None for _,s,b in rows)
            w=mx.stack([r[0] for r in rows]);s=mx.stack([r[1] for r in rows]);glob=None
            gs=[store.global_scale(lid,i,name+'_proj') for i in range(128)]
            if any(v is not None for v,_ in gs):
                assert mode=='nvfp4' and all(v is not None and v.size==1 for v,_ in gs)
                glob=mx.stack([(2688./v if div else 2688.*v).reshape(()) for v,div in gs])
                mx.eval(glob)
            mx.eval(w,s)
            self.bank.append((w,s,dict(group_size=group,bits=bits,mode=mode,global_scale=glob,transpose=True)))
            # Retain unmodified stock compute for A/B using views of the same data.
            for suffix,tensor in [('weight',w),('scales',s)]:
                views=[v.squeeze(0) for v in mx.split(tensor,128,axis=0)];mx.eval(*views)
                for i,v in enumerate(views):store._maps[lid][f'e{i}.{name}_proj.{suffix}']=v
    def apply(self,sm,x,idx):
        def project(j,a):
            w,s,kw=self.bank[j]
            return mx.gather_qmm(a,w,s,None,rhs_indices=idx,**kw).astype(a.dtype)
        v=mx.expand_dims(x,(-2,-3));gate=project(0,v);up=project(1,v)
        return project(2,sm.activation(up,gate)).squeeze(-2)
