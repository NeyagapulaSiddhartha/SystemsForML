"""ResNet-50 (torchvision, eval, channels_last) on the PyTorchSim npu device.
usage: resnet50.py check   -> reduced ResNet-50 (stem, maxpool, first bottleneck of layer1 and layer2 incl. the
                              stride-2 downsample, avgpool, fc) on 2x3x64x64, compared against CPU
                              (run with functional mode on; covers every op type of the full network)
       resnet50.py B       -> full ResNet-50 forward on batch B x 3 x 224 x 224 (timing run)

BatchNorm is folded into the preceding conv (weights + bias) before compiling, as inference deployment does
(e.g. Ascend's ATC). Unfolded, Inductor fuses the BN epilogue into the conv template, which broadcasts each
per-channel BN vector into a full output-tile scratchpad buffer per tile -> 4 extra tile buffers, smaller tiles,
~2x slower convs (BASELINE_IMPLEMENTATION_PLAN.md H.9). Inductor's own freezing pass fails on this backend.
The check compares the folded model on the npu against the ORIGINAL unfolded model on CPU."""
import sys, torch, torch.nn as nn
import torch_openreg
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision.models import resnet50


def fold_bn(model):
    """Fold every (conv, bn) pair of a torchvision ResNet into the conv; the bn becomes Identity."""
    pairs = [(model, "conv1", "bn1")]
    for layer in (model.layer1, model.layer2, model.layer3, model.layer4):
        for blk in layer:
            pairs += [(blk, f"conv{i}", f"bn{i}") for i in (1, 2, 3)]
            if blk.downsample is not None:
                pairs.append((blk.downsample, "0", "1"))
    for parent, c, b in pairs:
        setattr(parent, c, fuse_conv_bn_eval(getattr(parent, c), getattr(parent, b)))
        setattr(parent, b, nn.Identity())
    return model


torch.manual_seed(0)
dev = torch.device("npu:0")
full = resnet50().eval()
for mod in full.modules():   # non-trivial BN statistics so the fold is actually exercised by the check
    if isinstance(mod, nn.BatchNorm2d):
        mod.running_mean.uniform_(-0.5, 0.5); mod.running_var.uniform_(0.5, 2.0)
        mod.weight.data.uniform_(0.5, 1.5); mod.bias.data.uniform_(-0.5, 0.5)
if sys.argv[1] == "check":
    sub = lambda mdl: nn.Sequential(mdl.conv1, mdl.bn1, mdl.relu, mdl.maxpool, mdl.layer1[0], mdl.layer2[0],
                                    mdl.avgpool, nn.Flatten(), fc).eval()
    fc = nn.Linear(512, 1000)
    x = torch.randn(2, 3, 64, 64).to(memory_format=torch.channels_last)
    with torch.no_grad():
        ref = sub(full).to(memory_format=torch.channels_last)(x)          # original, unfolded, on CPU
        m = sub(fold_bn(full))
        out = torch.compile(dynamic=False)(m.to(dev, memory_format=torch.channels_last))(
            x.to(dev, memory_format=torch.channels_last))
    ok = torch.allclose(out.cpu(), ref, rtol=1e-3, atol=1e-3)
    print("ResNet-50 check", "PASSED" if ok else "FAILED", float((out.cpu() - ref).abs().max()))
else:
    B = int(sys.argv[1])
    full = fold_bn(full)
    x = torch.randn(B, 3, 224, 224)
    with torch.no_grad():
        out = torch.compile(dynamic=False)(full.to(dev, memory_format=torch.channels_last))(
            x.to(dev, memory_format=torch.channels_last))
    print("done resnet50", tuple(out.shape))
