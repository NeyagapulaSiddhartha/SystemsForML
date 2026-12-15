"""Conv2d (bias=False) and a ResNet-50 bottleneck vs CPU at batch 4 / 8 / 16 (16 > TILE_M=8 -> several batch tiles)."""
import sys, torch, torch.nn as nn
import torch._dynamo
import torch_openreg
from torchvision.models import resnet50

torch._dynamo.config.cache_size_limit = 128
dev = torch.device("npu:0")
cl = torch.channels_last
full = resnet50().eval()
#        name        IC   OC   H  K  s  p
CONVS = [("c7s2",    3,   64,  32, 7, 2, 3),
         ("c1x1",    64,  256, 8,  1, 1, 0),
         ("c3x3",    64,  64,  8,  3, 1, 1),
         ("c3x3s2",  128, 128, 8,  3, 2, 1),
         ("c1x1s2",  256, 512, 8,  1, 2, 0)]
batches = [int(b) for b in sys.argv[1:]] or [4, 8, 16]


def check(name, m, x):
    torch.manual_seed(0)
    m = m.eval().to(memory_format=cl)
    try:
        with torch.no_grad():
            ref = m(x)
            out = torch.compile(dynamic=False)(m.to(dev, memory_format=cl))(x.to(dev, memory_format=cl)).cpu()
            m.cpu()
        err = (out - ref).abs().max().item()
        bad = ((out - ref).abs() > 1e-3 + 1e-3 * ref.abs()).float().mean().item()
        print(f"CASE {name}: {'PASS' if bad == 0 else 'FAIL'} max_abs_err={err:.3e} bad_frac={bad:.4f} "
              f"ref_max={ref.abs().max().item():.2e}", flush=True)
    except Exception as e:
        print(f"CASE {name}: ERROR {type(e).__name__}: {str(e)[:200]}", flush=True)


for B in batches:
    for name, IC, OC, H, K, s, p in CONVS:
        torch.manual_seed(0)
        check(f"{name}_b{B}", nn.Conv2d(IC, OC, K, stride=s, padding=p, bias=False),
              torch.randn(B, IC, H, H).to(memory_format=cl))
    torch.manual_seed(0)
    check(f"layer2_0_b{B}", full.layer2[0], torch.randn(B, 256, 8, 8).to(memory_format=cl))
