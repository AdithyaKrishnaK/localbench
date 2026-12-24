"""Gate the known experimental backend, not an arbitrary public pip clone."""
import importlib
import importlib.metadata
import json
import platform

EVIDENCE={'mlx-vlm':'0.8.3','mlx':'0.32.5','mlx-lm':'0.31.4.dev132','tokenizers':'0.23.3'}

def check():
    if platform.system()!='Darwin' or platform.machine() not in ('arm64','aarch64'):
        raise RuntimeError('Inkling Pipeline V2 requires Apple Silicon macOS and vendor MLX backend')
    try:
        mx=importlib.import_module('mlx.core')
        switch=importlib.import_module('mlx_vlm.models.switch_layers')
        importlib.import_module('mlx_vlm.models.inkling2.language')
        importlib.import_module('mlx_vlm.moe_offload')
        getattr(switch,'OffloadedSwitchGLU')
        for attr in ('gather_qmm','async_eval','set_cache_limit','reset_peak_memory'):getattr(mx,attr)
        versions={name:importlib.metadata.version(name) for name in EVIDENCE}
    except (ImportError,AttributeError,importlib.metadata.PackageNotFoundError) as error:
        raise RuntimeError('Missing experimental Inkling/moe_offload capability. Set INKLING_PYTHON to a vendor-provided supported environment; public pip mlx-vlm is NOT a reproducible replacement. '+str(error)) from error
    return {'available':True,'versions':versions,'observed_original_versions':EVIDENCE,'warning':'Version equality alone does not prove vendor source equivalence; model layout checked separately.'}

if __name__=='__main__':
    try:print(json.dumps(check()))
    except RuntimeError as e:print(json.dumps({'available':False,'error':str(e)}));raise SystemExit(1)
