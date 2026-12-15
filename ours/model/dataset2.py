"""Dataset for fitting on the quantity the DVFS decision actually consumes: TOTAL CYCLES
T(f) = max(c_core, b_mem*f), over ALL kernels -- not b over the memory-dominated subset."""

import os
_E = os.environ.get
SYSML_ROOT  = _E("SYSML_ROOT",  os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYSML_RUNS  = _E("SYSML_RUNS",  os.path.join(SYSML_ROOT, "runs"))
PYTORCHSIM  = _E("PYTORCHSIM",  os.path.join(SYSML_ROOT, "PytorchSim"))
LLVM_SRC    = _E("LLVM_SRC",    os.path.join(SYSML_ROOT, "llvm_src"))
import glob, json, os, re, sys
sys.path.insert(0, SYSML_ROOT + "/ours/model")
import ir_extract as ie, perf_model_mlir as pmm
DB = SYSML_ROOT + "/dvfs_baseline"
RUNS = [("bert", SYSML_RUNS + "/baseline_bert_b4s512", f"{DB}/results/ascend910_bert_b4s512/profile.json"),
        ("resnet",SYSML_RUNS + "/baseline_resnet50_b8", f"{DB}/results/ascend910_resnet50_b8/profile.json")]
RESP = re.compile(r"Core \[(\d+)\] : DMA active_cycles: \d+, DMA idle_cycles: \d+, DRAM BW: [\d.]+ GB/s \((\d+) responses\)")
def sim_bytes(log):
    last = {}
    for m in RESP.finditer(open(log).read()): last[int(m.group(1))] = int(m.group(2))
    return sum(last.values())*32
out = []
for wl, RUN, PROF in RUNS:
    mc = ie.Machine(f"{RUN}/sweep/asc_f1800.yml")
    for r in json.load(open(PROF)):
        tr = f"{RUN}/log/{r['trace']}"; log = f"{RUN}/sweep/f1800/{r['trace'].replace('.trace','.log')}"
        if not os.path.exists(tr): continue
        m = re.search(r"dump/([a-z0-9]+)", open(tr).read())
        if not m: continue
        mls = [x for x in glob.glob(f"{RUN}/dump/{m.group(1)}/*.mlir") if "_sample" not in x]
        if not mls: continue
        try: j = pmm.characterize(mls[0], mc)
        except Exception: continue
        p = pmm.model(j, mc); nc = min(j["subgraphs"], mc.num_cores)
        Bp = sum(d["bytes"]*d["reps"] for d in j["dmas"])
        out.append(dict(wl=wl, label=r["label"], c_core=p["c_core"], ncore=nc, rounds=p["rounds"],
                        totB=Bp*nc, capB=sum(min(d["bytes"],d["foot"] or d["bytes"])*d["reps"]
                                             for d in j["dmas"])*nc,
                        wrun=(sum(d["run"]*d["bytes"]*d["reps"] for d in j["dmas"])/max(Bp,1)) or 4.0,
                        sim=sim_bytes(log) if os.path.exists(log) else 0,
                        cyc={int(k): v for k, v in r["cycles"].items()}))
json.dump(out, open(os.path.dirname(os.path.abspath(__file__))+"/dataset2.json","w"), indent=1)
print(f"{len(out)} kernels with c_core + measured cycles at all 9 frequencies")
