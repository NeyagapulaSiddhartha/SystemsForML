"""THE FIX: a single dma_start cannot move more bytes than its DRAM buffer holds.
Cap PER DESCRIPTOR INSTANCE (not chip-wide): repeats across cores/subgraphs may legitimately
re-fetch the same buffer, but one transfer of a 3 KB vector is 3 KB, not a 128 KB tile."""

import os
_E = os.environ.get
SYSML_ROOT  = _E("SYSML_ROOT",  os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYSML_RUNS  = _E("SYSML_RUNS",  os.path.join(SYSML_ROOT, "runs"))
PYTORCHSIM  = _E("PYTORCHSIM",  os.path.join(SYSML_ROOT, "PytorchSim"))
LLVM_SRC    = _E("LLVM_SRC",    os.path.join(SYSML_ROOT, "llvm_src"))
import json, math, os, re, sys, glob, statistics as st
sys.path.insert(0, SYSML_ROOT + "/ours/model")
import ir_extract as ie, perf_model_mlir as pmm
DB = SYSML_ROOT + "/dvfs_baseline"
RUNS = [("bert", SYSML_RUNS + "/baseline_bert_b4s512", f"{DB}/results/ascend910_bert_b4s512/profile.json"),
        ("resnet",SYSML_RUNS + "/baseline_resnet50_b8", f"{DB}/results/ascend910_resnet50_b8/profile.json")]
RESP = re.compile(r"Core \[(\d+)\] : DMA active_cycles: \d+, DMA idle_cycles: \d+, DRAM BW: [\d.]+ GB/s \((\d+) responses\)")
def sim_bytes(log):
    last = {}
    for m in RESP.finditer(open(log).read()): last[int(m.group(1))] = int(m.group(2))
    return sum(last.values()) * 32

def old(dmas, nc, rd): return sum(d["bytes"]*d["reps"] for d in dmas) * nc * rd
def new(dmas, nc, rd):
    return sum(min(d["bytes"], d["foot"] or d["bytes"]) * d["reps"] for d in dmas) * nc * rd

rows = []
for wl, RUN, PROF in RUNS:
    mc = ie.Machine(f"{RUN}/sweep/asc_f1800.yml")
    for r in json.load(open(PROF)):
        log = f"{RUN}/sweep/f1800/{r['trace'].replace('.trace','.log')}"; tr = f"{RUN}/log/{r['trace']}"
        if not (os.path.exists(log) and os.path.exists(tr)): continue
        m = re.search(r"dump/([a-z0-9]+)", open(tr).read())
        if not m: continue
        mls = [x for x in glob.glob(f"{RUN}/dump/{m.group(1)}/*.mlir") if "_sample" not in x]
        if not mls: continue
        try: j = pmm.characterize(mls[0], mc)
        except Exception: continue
        p = pmm.model(j, mc); nc = min(j["subgraphs"], mc.num_cores); s = sim_bytes(log)
        if s == 0: continue
        rows.append(dict(wl=wl, label=r["label"], old=old(j["dmas"],nc,p["rounds"])/s,
                         new=new(j["dmas"],nc,p["rounds"])/s, sim=s))

def summ(tag, sub):
    print(f"  {tag} (n={len(sub)})")
    for k in ("old","new"):
        v=[r[k] for r in sub]; lg=[abs(math.log(max(x,1e-9))) for x in v]
        print(f"    {'requested (current)' if k=='old' else 'capped at footprint':22s} "
              f"median {st.median(v):5.2f}  geomean-|log| {math.exp(st.mean(lg)):5.2f}x  "
              f"within20% {sum(1 for x in v if .8<=x<=1.25):3d}/{len(v)}  range {min(v):.2f}-{max(v):.2f}")
summ("ALL", rows)
for wl in ("bert","resnet"): summ(wl, [r for r in rows if r["wl"]==wl])
print("\n  kernels the cap changes by >5%:")
ch = sorted([r for r in rows if abs(r['new']/r['old']-1) > .05], key=lambda x:-abs(x['old']-1))
for r in ch: print(f"    {r['wl'][:3]} {r['label'][:24]:24s} {r['old']:5.2f} -> {r['new']:5.2f}")
print(f"\n  ({len(ch)} kernels changed, {len(rows)-len(ch)} untouched)")
