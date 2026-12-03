import json
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity
from rl_engine.ops.rope.qknorm_scaled_rope import qknorm_scaled_rope
from rl_engine.ops.rope.rope_table import build_shared_rope_table
from rl_engine import _C
print("Standard extension", _C.__file__)
torch.manual_seed(501)
q,k = [torch.randn(32,h,128,device="cuda",dtype=torch.bfloat16,requires_grad=True) for h in (32,2)]
p = torch.arange(32,device="cuda")
cos,sin = build_shared_rope_table(32)
rows = []
for backend in ("cuda","triton"):
    for local in (False,True):
        def run():
            y,z = qknorm_scaled_rope(q,k,*( (p,cos,sin) if local else ()),is_local=local,backend=backend)
            torch.autograd.grad((y,z),(q,k),(torch.ones_like(y),torch.ones_like(z)))
            torch.cuda.synchronize()
        run()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            run()
        names = sorted({e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA})
        rows.append(dict(backend=backend,local=local,kernels=names))
        print(backend,local,names,flush=True)
Path("/workspace/evidence589-merged/trace.json").write_text(json.dumps(rows,indent=2))
