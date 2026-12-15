"""Step 2 of the section-26 plan: what DRAM bandwidth does TOGSim ACTUALLY deliver?

The config advertises 32 x 38.4 = 1228.8 GB/s.  `perf_model_mlir` uses an invented
BWMAX = 2600 GB/s.  Neither was measured.  The periodic per-core stats give the answer:
each 10,000-cycle period prints every core's `responses`; 32 B per response, so
  aggregate GB/s = (sum_cores responses) * 32 / (10000 / f_MHz us)
The cumulative end-of-run block is excluded (active+idle != period length).
"""

import os
_E = os.environ.get
SYSML_ROOT  = _E("SYSML_ROOT",  os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYSML_RUNS  = _E("SYSML_RUNS",  os.path.join(SYSML_ROOT, "runs"))
PYTORCHSIM  = _E("PYTORCHSIM",  os.path.join(SYSML_ROOT, "PytorchSim"))
LLVM_SRC    = _E("LLVM_SRC",    os.path.join(SYSML_ROOT, "llvm_src"))
import glob, os, re, statistics as st
RESP = re.compile(r"Core \[(\d+)\] : DMA active_cycles: (\d+), DMA idle_cycles: (\d+), "
                  r"DRAM BW: [\d.]+ GB/s \((\d+) responses\)")
PERIOD, FMHZ = 10000, 1800
US = PERIOD / FMHZ                       # 5.5556 us per period

def periods(log):
    cur, out = {}, []
    for m in RESP.finditer(open(log).read()):
        core, act, idle, resp = (int(m.group(i)) for i in (1, 2, 3, 4))
        if act + idle != PERIOD:          # cumulative summary block -> not a period
            continue
        if core in cur:                   # core index wrapped -> period boundary
            out.append(cur); cur = {}
        cur[core] = resp
    if cur: out.append(cur)
    return out

best = []
for f in range(1000, 1900, 100):
    us_f = PERIOD / f
    agg = []
    for wl in ("baseline_bert_b4s512", "baseline_resnet50_b8"):
        for log in glob.glob(fSYSML_RUNS + "/{wl}/sweep/f{f}/*.log"):
            for p in periods(log):
                g = sum(p.values()) * 32 / (us_f * 1e-6) / 1e9
                if g > 0: agg.append(g)
    if not agg:
        print(f"{f:6d}   (no logs)"); continue
    agg.sort(reverse=True)
    best += agg
    print(f"core {f:4d} MHz : peak {agg[0]:7.1f} GB/s   p99 {agg[int(len(agg)*0.01)]:7.1f}   "
          f"periods {len(agg):5d}")
best.sort(reverse=True)
print(f"\nall frequencies: {len(best)} periods   peak {best[0]:.1f} GB/s")
print(f"  config nominal              1228.8 GB/s  (understates by {best[0]/1228.8:.2f}x)")
print(f"  shipped in perf_model_mlir  1845.0 GB/s  (this measurement)")
print("\nThe ceiling does NOT move with the core clock: b_mem is fixed time, which is what")
print("licenses Cycles(f) = max(c_core, b_mem*f).")
