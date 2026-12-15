"""conv(no bias) + BN(eval) + ReLU, ResNet layer2-style 1x1 256->128 @56^2 and 3x3 64->64 @56^2.
argv: freeze(0/1) batch  -> prints CASE lines (CPU comparison is meaningful only in functional mode)."""
import sys, torch, torch.nn as nn
import torch._dynamo, torch._inductor.config as icfg
import torch_openreg

freeze, B = int(sys.argv[1]), int(sys.argv[2])
from torch.nn.utils.fusion import fuse_conv_bn_eval  # freeze=1: fold BN into conv weights+bias before compile
torch._dynamo.config.cache_size_limit = 64
dev, cl = torch.device("npu:0"), torch.channels_last
for name, IC, OC, H, K, p in [("c1x1_256-128", 256, 128, 56, 1, 0), ("c3x3_64-64", 64, 64, 56, 3, 1)]:
    torch.manual_seed(0)
    bn = nn.BatchNorm2d(OC)
    bn.running_mean.uniform_(-0.5, 0.5); bn.running_var.uniform_(0.5, 2.0)
    bn.weight.data.uniform_(0.5, 1.5); bn.bias.data.uniform_(-0.5, 0.5)
    m = nn.Sequential(nn.Conv2d(IC, OC, K, padding=p, bias=False), bn, nn.ReLU()).eval()
    x = torch.randn(B, IC, H, H)
    with torch.no_grad():
        ref = m(x)  # reference = original unfolded conv+BN+ReLU on CPU
    if freeze: m = nn.Sequential(fuse_conv_bn_eval(m[0], m[1]), nn.ReLU()).eval()
    with torch.no_grad():
        out = torch.compile(dynamic=False)(m.to(dev, memory_format=cl))(x.to(dev, memory_format=cl)).cpu()
    err = (out - ref).abs().max().item()
    print(f"CASE {name}_f{freeze}_b{B}: {'PASS' if torch.allclose(out, ref, rtol=1e-3, atol=1e-3) else 'FAIL'} max_abs_err={err:.3e}", flush=True)
