"""Score the FULL COMPILER PATH: both the DVFS policy and the all-1800 reference are real
TOGSim executions of compiler-emitted artefacts, built by the same pipeline with the same
config.  Only the frequency attribute written into the IR differs.

Supersedes score_instrumented.py for route B, which keyed logs by dump id -- wrong when
distinct kernels share one cached artefact (BERT: q/k/v/out_proj) -- and took its reference
from the baseline-config sweep logs, so config differences were scored as DVFS effects.

usage: score_fullpath.py <work_dir> <aicore_anchor_w> <p_other_w> [label]
"""
import glob, importlib.util, json, os, re, sys

_E = os.environ.get
SYSML_ROOT = _E("SYSML_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_DVFS_PIPELINE = os.path.join(SYSML_ROOT, "dvfs_baseline", "dvfs_pipeline.py")

spec = importlib.util.spec_from_file_location("dp", _DVFS_PIPELINE)
dp = importlib.util.module_from_spec(spec); spec.loader.exec_module(dp)

TOT = re.compile(r"Total execution cycles:\s*(\d+)")
RES = re.compile(r"core residency: (\d+) MHz")
# Activity must be CHIP-WIDE.  Reading Core [0] alone treats all 32 cores as running at
# core 0's utilisation, over-weighting dynamic power by 32/ncore (up to 8x) on kernels that
# occupy few cores.  Sum every core and every array, then divide by the full chip.
SA = re.compile(r"Core \[(\d+)\] : Systolic array \[(\d+)\] utilization\(%\): [\d.]+, active_cycles: (\d+)")
VU = re.compile(r"Core \[(\d+)\] : Vector unit utilization\(%\): [\d.]+, active cycle: (\d+)")
DM = re.compile(r"Core \[(\d+)\] : DMA active_cycles: (\d+)")
NCORE, NARRAY = 32, 16


def read_one(path):
    t = open(path).read()
    m = TOT.search(t)
    if not m:
        return None
    c = max(1, int(m.group(1)))
    # TOGSim prints per-core stats EVERY core_stats_print_period_cycles AND a final cumulative
    # block.  Summing every match therefore adds the periodic snapshots to the cumulative
    # total (q_proj: 51,080 DMA cycles instead of 27,588).  Keep only the LAST line per core
    # (and per array), which is the cumulative one, then normalise by the whole chip.
    sa = sum({(x[0], x[1]): int(x[2]) for x in SA.findall(t)}.values())
    vu = sum({x[0]: int(x[1]) for x in VU.findall(t)}.values())
    dm = sum({x[0]: int(x[1]) for x in DM.findall(t)}.values())
    r = RES.search(t)
    return dict(cycles=c, mhz=int(r.group(1)) if r else 1800,
                ratios={"systolic": min(1.0, sa / (c * NCORE * NARRAY)),
                        "vector":   min(1.0, vu / (c * NCORE)),
                        "dma":      min(1.0, dm / (c * NCORE))})


def side(work, variant):
    """logs keyed by OUTKEY, so kernels sharing one artefact stay distinct."""
    man = json.load(open(os.path.join(work, f"instr_{variant}", "manifest.json")))
    out = []
    for e in man:
        key = e.get("outkey", e["kernel"])
        p = os.path.join(work, f"instr_{variant}", "logs", key + ".log")
        d = read_one(p) if os.path.exists(p) else None
        if d:
            out.append((e, d))
    return out


def main(work, anchor_w, other_w, label="workload"):
    src = open(_DVFS_PIPELINE).read()
    class A: pass
    a = A()
    for m in re.finditer(r'add_argument\("--([a-z-]+)"[^)]*?default=([^,)]+)', src):
        n = m.group(1).replace("-", "_"); v = m.group(2).strip()
        try: v = eval(v)
        except Exception: v = v.strip('"')
        setattr(a, n, v)
    a.aicore_anchor_w = float(anchor_w); a.p_other_w = float(other_w)
    pm = dp.PowerModel(a)

    ref, dvfs = side(work, "ref"), side(work, "dvfs")
    if len(ref) != len(dvfs):
        print(f"  WARNING: {len(dvfs)} dvfs vs {len(ref)} reference artefacts")
    segs_b = [(pm.activity(d["ratios"]), 1800, d["cycles"] / 1800) for _, d in ref]
    pm.calibrate(segs_b)
    segs_n = [(pm.activity(d["ratios"]), d["mhz"], d["cycles"] / d["mhz"]) for _, d in dvfs]

    Tb = sum(x for _, _, x in segs_b); Tn = sum(x for _, _, x in segs_n)
    pb, sb, _, _ = pm.solve(segs_b); pn, sn, _, _ = pm.solve(segs_n)
    low = sum(x for _, f, x in segs_n if f < 1800)
    nset = sum(1 for e, _ in dvfs if e["core_mhz"] < 1800)
    print(f"=== {label} ===   {len(dvfs)} kernels, {nset} clocked below 1800")
    print(f"  iteration time : {Tn:9.1f} us  vs all-1800 {Tb:9.1f} us   perf loss {100*(Tn/Tb-1):+6.2f}%")
    print(f"  time below 1800: {low:9.1f} us ({100*low/Tn:4.1f}% of the iteration)")
    print(f"  AICore power   : {pn:9.2f} W   vs {pb:9.2f} W            {100*(pn/pb-1):+6.2f}%")
    print(f"  AICore ENERGY  : {100*((pn*Tn)/(pb*Tb)-1):+6.2f}%     SoC energy "
          f"{100*((sn*Tn)/(sb*Tb)-1):+6.2f}%")
    print(f"  PPW (AICore)   : {100*((Tb/Tn)*(pb/pn)-1):+6.2f}%")

    bad = [(e["label"], e["core_mhz"], d["mhz"]) for e, d in dvfs if e["core_mhz"] != d["mhz"]]
    print(f"  control: requested frequency applied in {len(dvfs)-len(bad)}/{len(dvfs)} kernels"
          + ("" if not bad else f"   MISMATCHES: {bad[:5]}"))


if __name__ == "__main__":
    main(*sys.argv[1:5])
