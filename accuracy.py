import json
from pathlib import Path
import torch
from tests.ops.rope.test_qknorm_scaled_rope_forward import _inputs, _upstream
from rl_engine.reference.rope.qknorm_scaled_rope import fp64_math
from rl_engine.ops.rope.qknorm_scaled_rope import qknorm_scaled_rope
rows = []
for t in (1, 128, 2048):
    q,k,p,c,s = _inputs(t)
    q.requires_grad_()
    k.requires_grad_()
    g = _upstream(q,k)
    for local in (False,True):
        leaves = tuple(x.detach().double().requires_grad_() for x in (q,k))
        y64 = fp64_math(*leaves,p,is_local=local)
        d64 = torch.autograd.grad(y64,leaves,tuple(x.double() for x in g))
        for backend in ("cuda","triton"):
            y = qknorm_scaled_rope(q,k,p,c,s,is_local=local,backend=backend)
            d = torch.autograd.grad(y,(q,k),g)
            fwd = [float((x.double()-ref).detach().norm()/ref.detach().norm()) for x,ref in zip(y,y64)]
            grad = [float(((x.double()-ref).norm(dim=-1)/ref.norm(dim=-1).clamp_min(1e-30)).max()) for x,ref in zip(d,d64)]
            assert max(fwd)<.02 and max(grad)<.03
            rows.append(dict(tokens=t,local=local,backend=backend,forward_qk=fwd,gradient_qk=grad))
Path("/workspace/evidence589-merged/accuracy.json").write_text(json.dumps(rows,indent=2))
