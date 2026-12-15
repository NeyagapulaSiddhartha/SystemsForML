"""Sensitivity of the ours-vs-baseline DVFS result to the ASSUMED power constants.

Two questions, deliberately separated:
  SCORING  -- fixed policies (chosen under defaults), vary the constants used to score.
              "If my constants are wrong, is the number I report wrong?"
  DECISION -- vary the constants inside the GA, then score the resulting policy with the
              FIXED default constants.  "If my constants are wrong, do I choose badly?"

Everything is evaluated against MEASURED TOGSim cycles and MEASURED activity.
"""

import os
_E = os.environ.get
SYSML_ROOT  = _E("SYSML_ROOT",  os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYSML_RUNS  = _E("SYSML_RUNS",  os.path.join(SYSML_ROOT, "runs"))
PYTORCHSIM  = _E("PYTORCHSIM",  os.path.join(SYSML_ROOT, "PytorchSim"))
LLVM_SRC    = _E("LLVM_SRC",    os.path.join(SYSML_ROOT, "llvm_src"))
import json, importlib.util, re, subprocess, os, sys
R  = SYSML_ROOT
S  = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("dp", f"{R}/dvfs_baseline/dvfs_pipeline.py")
dp = importlib.util.module_from_spec(spec); spec.loader.exec_module(dp)
SRC   = open(f"{R}/dvfs_baseline/dvfs_pipeline.py").read()
MEAS  = f"{R}/dvfs_baseline/results/ascend910_bert_b4s512/profile.json"
OURSP = f"{R}/ours/results/profile_final_bert.json"
FREQS = dp.FREQS
LAYERS = 1      # one BERT layer, matching the evaluation in the report

def defaults(**over):
    class A: pass
    a = A()
    for m in re.finditer(r'add_argument\("--([a-z-]+)"[^)]*?default=([^,)]+)', SRC):
        n = m.group(1).replace("-", "_"); v = m.group(2).strip()
        try: v = eval(v)
        except Exception: v = v.strip('"')
        setattr(a, n, v)
    a.layers = LAYERS; a.classifier = "slope"; a.interval_us = 148.0; a.alpha_mode = "interp"
    for k, v in over.items(): setattr(a, k, v)
    return a

layer = json.load(open(MEAS))
def make_ops(pm):
    ops = []
    for _ in range(LAYERS):
        for r in layer:
            ops.append({"cycles": {int(f): v for f, v in r["cycles"].items()},
                        "act": {f: pm.activity({k: r["ratios_by_f"][str(f)][k]
                                                for k in ("systolic","vector","dma")}) for f in FREQS}})
    return ops

def scorer(**over):
    """A PowerModel calibrated on the measured all-1800 run under these constants."""
    a = defaults(**over); pm = dp.PowerModel(a); ops = make_ops(pm)
    pm.calibrate([(o["act"][1800], 1800, o["cycles"][1800]/1800) for o in ops])
    def sc(fs):
        segs = [(o["act"][f], f, o["cycles"][f]/f) for o, f in zip(ops, fs)]
        T = sum(d for _,_,d in segs); p,_,_,_ = pm.solve(segs); return T, p
    Tb, Ab = sc([1800]*len(ops))
    def rep(fs):
        T, P = sc(fs)
        return dict(loss=100*(T/Tb-1), en=100*((P*T)/(Ab*Tb)-1), ppw=100*((Tb/T)*(Ab/P)-1))
    return rep, len(ops)

def ga(profile, tag, **over):
    out = f"{S}/{tag}.json"
    cmd = ["python3", f"{R}/dvfs_baseline/dvfs_pipeline.py", "--profile", profile,
           "--layers", str(LAYERS), "--classifier", "slope", "--interval-us", "148",
           "--alpha-mode", "interp", "--json-out", out, "--quiet"]
    for k, v in over.items(): cmd += [f"--{k.replace('_','-')}", str(v)]
    subprocess.run(cmd, check=True, capture_output=True)
    fs = []
    for st in json.load(open(out))["policy"]: fs += [st["f"]]*st["n_ops"]
    return fs

CASES = [("DEFAULT", {})]
for v in (10., 15., 25., 30., 40.):  CASES.append((f"idle_w {v:g}",         dict(idle_w=v)))
for v in (0., .25, .75, 1.):         CASES.append((f"idle_dyn_share {v:g}", dict(idle_dyn_share=v)))
for s in ((1,.25,.1),(1,.75,.5),(1,1,1),(1,.5,.75)):
    CASES.append((f"w {s[0]:g}/{s[1]:g}/{s[2]:g}", dict(w_sa=s[0], w_vu=s[1], w_dma=s[2])))
for v in (.0875, .35, .5):           CASES.append((f"k_c_per_w {v:g}",      dict(k_c_per_w=v)))
for v in (3., 8.):                   CASES.append((f"p_dt_w {v:g}",         dict(p_dt_w=v)))
for v in (.70, .78):                 CASES.append((f"v_lo {v:g}",           dict(v_lo=v)))
for v in (.78, .86):                 CASES.append((f"v_hi {v:g}",           dict(v_hi=v)))

rep0, N = scorer()
fb0, fo0 = ga(MEAS, "b_def"), ga(OURSP, "o_def")

print("=" * 104)
print("SCORING SENSITIVITY  -- policies fixed (chosen under defaults); scoring constants vary")
print(f"{'perturbation':22s} {'base en':>9s} {'ours en':>9s} {'gap':>7s}   {'base ppw':>9s} {'ours ppw':>9s}")
print("-" * 104)
for nm, ov in CASES:
    rep, _ = scorer(**ov); b, o = rep(fb0), rep(fo0)
    print(f"{nm:22s} {b['en']:+8.2f}% {o['en']:+8.2f}% {o['en']-b['en']:+6.2f}   "
          f"{b['ppw']:+8.2f}% {o['ppw']:+8.2f}%")

print()
print("=" * 104)
print("DECISION SENSITIVITY -- constants perturbed INSIDE the GA; scored with DEFAULT constants")
print(f"{'perturbation':22s} {'base en':>9s} {'ours en':>9s} {'gap':>7s}   {'base loss':>9s} {'ours loss':>9s}  {'dFreq':>6s}")
print("-" * 104)
for nm, ov in CASES:
    fb, fo = ga(MEAS, "b_t", **ov), ga(OURSP, "o_t", **ov)
    b, o = rep0(fb), rep0(fo)
    d = sum(1 for x, y in zip(fo, fo0) if x != y)
    print(f"{nm:22s} {b['en']:+8.2f}% {o['en']:+8.2f}% {o['en']-b['en']:+6.2f}   "
          f"{b['loss']:8.2f}% {o['loss']:8.2f}%  {d:4d}/{N}")
