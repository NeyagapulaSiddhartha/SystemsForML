"""Compile each stage of the reduced ResNet-50 separately and compare against CPU."""
import sys, torch, torch.nn as nn
import torch_openreg
from torchvision.models import resnet50

torch.manual_seed(0)
dev = torch.device("npu:0")
full = resnet50().eval()
cl = torch.channels_last
stages = [
    ("conv1", full.conv1, (2, 3, 64, 64)),
    ("bn1_relu", nn.Sequential(full.bn1, full.relu), (2, 64, 32, 32)),
    ("maxpool", full.maxpool, (2, 64, 32, 32)),
    ("layer1_0", full.layer1[0], (2, 64, 16, 16)),
    ("layer2_0", full.layer2[0], (2, 256, 16, 16)),
    ("avgpool_fc", nn.Sequential(full.avgpool, nn.Flatten(), nn.Linear(512, 1000)), (2, 512, 8, 8)),
]
only = sys.argv[1:] or [s[0] for s in stages]
for name, m, shp in stages:
    if name not in only:
        continue
    m = m.eval().to(memory_format=cl)
    x = torch.randn(*shp).to(memory_format=cl)
    with torch.no_grad():
        ref = m(x)
        out = torch.compile(dynamic=False)(m.to(dev, memory_format=cl))(x.to(dev, memory_format=cl)).cpu()
        m.cpu()
    err = (out - ref).abs().max().item()
    print(f"STAGE {name}: {'PASS' if torch.allclose(out, ref, rtol=1e-3, atol=1e-3) else 'FAIL'} "
          f"max_abs_err={err:.3e} ref_max={ref.abs().max().item():.3e}", flush=True)
