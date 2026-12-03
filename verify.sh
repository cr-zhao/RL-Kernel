set -eu
E=/workspace/evidence589-merged
cd /workspace/pr589-merged
source /venv/main/bin/activate
export PYTHONPATH=$PWD TORCH_CUDA_ARCH_LIST=8.0 RL_KERNEL_REQUIRE_EXT=1
python "$E/accuracy.py"
python -m pytest tests/build/test_extension_smoke.py -q -ra
python - <<'PY'
import os
from build_tools.extensions import get_extensions
import envs
for on in (False, True):
    os.environ[envs.KERNEL_ALIGN_USE_FAST_MATH] = str(int(on))
    flags = next(x for x in get_extensions() if x.name=="rl_engine._C").extra_compile_args["nvcc"]
    for f in ("--use_fast_math","-DRL_KERNEL_USE_FAST_MATH","-DRL_KERNEL_F2_FAST_MATH_BUILD"):
        assert (f in flags)==on, (on, f,flags)
    print("fast math",on,"extension flags verified")
PY
