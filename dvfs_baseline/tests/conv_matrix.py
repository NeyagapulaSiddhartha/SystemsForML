"""Conv2d (bias=False, as in ResNet) vs CPU for ResNet-50-like shapes. usage: conv_matrix.py [case names...]"""
import sys, torch, torch.nn as nn
import torch._dynamo
import torch_openreg

torch._dynamo.config.cache_size_limit = 128
dev = torch.device("npu:0")
cl = torch.channels_last
#        name          B  IC   OC   H  K  s  p
CASES = [("c7s2_b2",   2, 3,   64, 32, 7, 2, 3),
         ("c7s2_b1",   1, 3,   64, 32, 7, 2, 3),
         ("c7s1_b2",   2, 3,   64, 32, 7, 1, 3),
         ("c1x1_b2",   2, 64,  64, 16, 1, 1, 0),
         ("c1x1_b1",   1, 64,  64, 16, 1, 1, 0),
         ("c3x3_b2",   2, 64,  64, 16, 3, 1, 1),
         ("c3x3_b1",   1, 64,  64, 16, 3, 1, 1),
         ("c1x1up_b2", 2, 64,  256, 16, 1, 1, 0),
         ("c1x1dn_b2", 2, 256, 64, 16, 1, 1, 0),
         ("c3x3s2_b2", 2, 128, 128, 16, 3, 2, 1),
         ("c1x1s2_b2", 2, 256, 512, 16, 1, 2, 0),
         ("small3x3_b2", 2, 8, 16, 16, 3, 1, 1),
         ("small3x3s2_b2", 2, 8, 16, 16, 3, 2, 1)]
only = sys.argv[1:]
for name, B, IC, OC, H, K, s, p in CASES:
    if only and name not in only:
        continue
    torch.manual_seed(0)
    m = nn.Conv2d(IC, OC, K, stride=s, padding=p, bias=False).eval().to(memory_format=cl)
    x = torch.randn(B, IC, H, H).to(memory_format=cl)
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
