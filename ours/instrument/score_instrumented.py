"""Score an instrumented workload with the BASELINE's own power model (Eq. 11/15).

Both the instrumented and the all-1800 reference runs come from real TOGSim execution of
the compiled artefacts, so nothing here is a model prediction: activity ratios and cycles
are measured, and only the W/J conversion uses the paper's power equations.

usage: score_instrumented.py <instr_dir> <aicore_anchor_w> <p_other_w> [label]
"""

import os
_E = os.environ.get
SYSML_ROOT  = _E("SYSML_ROOT",  os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYSML_RUNS  = _E("SYSML_RUNS",  os.path.join(SYSML_ROOT, "runs"))
PYTORCHSIM  = _E("PYTORCHSIM",  os.path.join(SYSML_ROOT, "PytorchSim"))
LLVM_SRC    = _E("LLVM_SRC",    os.path.join(SYSML_ROOT, "llvm_src"))
import glob, importlib.util, json, os, re, sys

spec = importlib.util.spec_from_file_location(
    "dp", SYSML_ROOT + "/dvfs_baseline/dvfs_pipeline.py")
dp = importlib.util.module_from_spec(spec); spec.loader.exec_module(dp)

TOT = re.compile(r"Total execution cycles:\s*(\d+)")
RES = re.compile(r"core residency: (\d+) MHz")
SA  = re.compile(r"Core \[0\] : Systolic array \[0\].*?active_cycles: (\d+)")
VU  = re.compile(r"Core \[0\] : Vector unit utilization\(%\): [\d.]+, active cycle: (\d+)")
DM  = re.compile(r"Core \[0\] : DMA active_cycles: (\d+)")


def read_dir(d):
    out = {}
    for lg in glob.glob(os.path.join(d, "*.log")):
        t = open(lg).read(); m = TOT.search(t)
        if not m: continue
        cyc = int(m.group(1)); cyc = cyc if cyc else 1
        g = lambda p: (lambda x: int(x[-1]) if x else 0)(p.findall(t))
        out[os.path.basename(lg)[:-4]] = dict(
            cycles=cyc, mhz=int(RES.search(t).group(1)) if RES.search(t) else 1800,
            ratios={"systolic": min(1.0, g(SA)/cyc), "vector": min(1.0, g(VU)/cyc),
                    "dma": min(1.0, g(DM)/cyc)})
    return out


def main(instr_dir, anchor_w, other_w, label="workload"):
    man = json.load(open(os.path.join(instr_dir, "manifest.json")))
    new, base = read_dir(os.path.join(instr_dir, "logs")), read_dir(os.path.join(instr_dir, "baselogs"))

    src = open(SYSML_ROOT + "/dvfs_baseline/dvfs_pipeline.py").read()
    class A: pass
    a = A()
    for m in re.finditer(r'add_argument\("--([a-z-]+)"[^)]*?default=([^,)]+)', src):
        n = m.group(1).replace("-", "_"); v = m.group(2).strip()
        try: v = eval(v)
        except Exception: v = v.strip('"')
        setattr(a, n, v)
    a.aicore_anchor_w = float(anchor_w); a.p_other_w = float(other_w)
    pm = dp.PowerModel(a)

    segs_b = [(pm.activity(base[e["kernel"]]["ratios"]), 1800,
               base[e["kernel"]]["cycles"]/1800) for e in man if e["kernel"] in base]
    pm.calibrate(segs_b)                       # anchor = all-1800 reference, as the paper does
    segs_n = [(pm.activity(new[e["kernel"]]["ratios"]), new[e["kernel"]]["mhz"],
               new[e["kernel"]]["cycles"]/new[e["kernel"]]["mhz"]) for e in man if e["kernel"] in new]

    Tb = sum(d for _, _, d in segs_b); Tn = sum(d for _, _, d in segs_n)
    pb, sb, _, _ = pm.solve(segs_b); pn, sn, _, _ = pm.solve(segs_n)
    t_low = sum(d for _, f, d in segs_n if f < 1800)
    print(f"=== {label} (real simulated execution of the instrumented artefacts) ===")
    print(f"  iteration time : {Tn:9.1f} us  vs all-1800 {Tb:9.1f} us   perf loss {100*(Tn/Tb-1):+6.2f}%")
    print(f"  time below 1800: {t_low:9.1f} us ({100*t_low/Tn:4.1f}% of the iteration)")
    print(f"  AICore power   : {pn:9.2f} W   vs {pb:9.2f} W            {100*(pn/pb-1):+6.2f}%")
    print(f"  SoC power      : {sn:9.2f} W   vs {sb:9.2f} W            {100*(sn/sb-1):+6.2f}%")
    print(f"  AICore ENERGY  : {100*((pn*Tn)/(pb*Tb)-1):+6.2f}%     SoC energy {100*((sn*Tn)/(sb*Tb)-1):+6.2f}%")
    print(f"  PPW (AICore)   : {100*((Tb/Tn)*(pb/pn)-1):+6.2f}%")


if __name__ == "__main__":
    main(*sys.argv[1:5])
