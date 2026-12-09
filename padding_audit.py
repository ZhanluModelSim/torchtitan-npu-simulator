import sys
sys.path.insert(0, "/workspace/fix-wt")
sys.path.insert(0, "/workspace/fix-wt/experiments/simulator")
import math, torch
from torchtitan_npu.models.sys2mot.config_registry import sys2mot_student300b_multimodal
from torchtitan_npu.models.system3 import config_registry as s3cr

def audit(params, W, label):
    rows = []
    total = 0
    waste = 0
    for name, shape, dt in params:
        if not shape:
            continue
        d0 = shape[0]
        rest = math.prod(shape[1:]) if len(shape) > 1 else 1
        elem_bytes = 2 if dt in ("bfloat16", "float16") else 4
        real = d0 * rest
        padded = math.ceil(d0 / W) * W if d0 else 0
        w = (padded - d0) * rest
        total += real * elem_bytes
        waste += w * elem_bytes
        if w > 0 and w * elem_bytes > 1e6:
            rows.append((w * elem_bytes, name, tuple(shape), d0, padded))
    rows.sort(reverse=True)
    print(f"\n== {label} @ world={W}: total={total/1e9:.2f}GB waste={waste/1e9:.2f}GB ({100*waste/max(total,1):.1f}%)")
    for wb, name, shape, d0, padded in rows[:6]:
        print(f"   {wb/1e6:9.1f}MB  {name[:52]:52} {shape} d0={d0}->{padded} (x{padded/max(d0,1):.1f})")

# sys2mot: FSDP 管理=非专家非 host 表。用 meta 模型枚举。
from torchtitan_npu.models.sys2mot.model import GptOssModel as _  # noqa
torch.set_default_device("meta")
cfg = sys2mot_student300b_multimodal()
