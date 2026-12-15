"""BERT-base encoder layer (batched multi-head attention, GELU) on the PyTorchSim npu device.
usage: bert_layer.py check   -> small shape, compare against CPU (run with functional mode on)
       bert_layer.py B S     -> BERT-base layer (768, 12 heads, 3072) on batch B x seq S (timing run)"""
import sys, math, torch, torch.nn as nn, torch.nn.functional as F
import torch_openreg

class BertLayer(nn.Module):
    def __init__(s, d=768, h=12, ff=3072):
        super().__init__()
        s.h, s.dk = h, d // h
        s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4))
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.f1, s.f2 = nn.Linear(d, ff), nn.Linear(ff, d)
    def forward(s, x):
        B, S, D = x.shape
        sp = lambda t: t.view(B, S, s.h, s.dk).transpose(1, 2)
        q, k, v = sp(s.q(x)), sp(s.k(x)), sp(s.v(x))
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(s.dk)
        ctx = torch.matmul(att.softmax(dim=-1), v).transpose(1, 2).reshape(B, S, D)
        x = s.ln1(x + s.o(ctx))
        return s.ln2(x + s.f2(F.gelu(s.f1(x))))

torch.manual_seed(0)
dev = torch.device("npu:0")
if sys.argv[1] == "check":
    m, x = BertLayer(128, 2, 512), torch.randn(2, 64, 128)
    ref = m(x)
    out = torch.compile(dynamic=False)(m.to(dev))(x.to(dev))
    ok = torch.allclose(out.cpu(), ref, rtol=1e-3, atol=1e-3)
    print("BERT layer check", "PASSED" if ok else "FAILED", float((out.cpu() - ref).abs().max()))
else:
    B, S = int(sys.argv[1]), int(sys.argv[2])
    m, x = BertLayer(), torch.randn(B, S, 768)
    out = torch.compile(dynamic=False)(m.to(dev))(x.to(dev))
    print("done bert layer", tuple(out.shape))
