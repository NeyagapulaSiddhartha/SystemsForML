"""Compile+simulate representative ResNet-50 convs at batch 8 (timing mode); one TOGSim log per conv, in this order."""
import torch, torch.nn as nn
import torch._dynamo
import torch_openreg

torch._dynamo.config.cache_size_limit = 64
dev = torch.device("npu:0")
cl = torch.channels_last
#        name                 IC    OC   H_in K  s  p
CASES = [("conv3x3_64-64_56",   64,   64,  56, 3, 1, 1),
         ("conv1x1_256-128_56", 256,  128, 56, 1, 1, 0),
         ("conv3x3_256-256_14", 256,  256, 14, 3, 1, 1),
         ("conv3x3_512-512_7",  512,  512, 7,  3, 1, 1),
         ("conv1x1_512-2048_7", 512,  2048, 7, 1, 1, 0),
         ("conv1x1_2048-512_7", 2048, 512, 7,  1, 1, 0)]
for name, IC, OC, H, K, s, p in CASES:
    torch.manual_seed(0)
    m = nn.Conv2d(IC, OC, K, stride=s, padding=p, bias=False).eval()
    x = torch.randn(8, IC, H, H)
    with torch.no_grad():
        torch.compile(dynamic=False)(m.to(dev, memory_format=cl))(x.to(dev, memory_format=cl))
    print("DONE", name, flush=True)
