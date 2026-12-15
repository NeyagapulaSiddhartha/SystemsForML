"""Score both policies (baseline and ours) against a common all-1800 reference, where all
three are real TOGSim executions of instrumented artefacts built by the same pipeline.

Cycles and activity ratios are MEASURED; only the W/J conversion is modelled, with the
baseline's own Eq. 11/15 and its published anchors, identical for both rows.

usage: score_two.py <work_dir> <aicore_anchor_w> <p_other_w> [label]
"""
import importlib.util, json, os, re, sys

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


def read(path):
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


def side(work, v):
    man = json.load(open(os.path.join(work, f"i_{v}", "manifest.json")))
    out = []
    for e in man:
        p = os.path.join(work, f"i_{v}", "logs", e.get("outkey", e["kernel"]) + ".log")
        d = read(p) if os.path.exists(p) else None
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

    ref = side(work, "1800")
    segs_b = [(pm.activity(d["ratios"]), 1800, d["cycles"] / 1800) for _, d in ref]
    pm.calibrate(segs_b)
    Tb = sum(x for _, _, x in segs_b)
    pb, sb, _, _ = pm.solve(segs_b)

    print(f"=== {label}: real instrumented execution, {len(ref)} kernels ===")
    print(f"{'policy':34s} {'loss':>8s} {'AICore':>8s} {'AICore E':>9s} {'SoC E':>8s} {'PPW':>8s} {'runs':>5s}")
    for v, name, runs in (("base", "baseline (Wang et al., profiled)", "2-3"),
                          ("ours", "OURS (compile-time)", "0")):
        rows = side(work, v)
        segs = [(pm.activity(d["ratios"]), d["mhz"], d["cycles"] / d["mhz"]) for _, d in rows]
        T = sum(x for _, _, x in segs)
        p, s, _, _ = pm.solve(segs)
        bad = sum(1 for e, d in rows if e["core_mhz"] != d["mhz"])
        print(f"{name:34s} {100*(T/Tb-1):7.2f}% {100*(p/pb-1):7.2f}% "
              f"{100*((p*T)/(pb*Tb)-1):+8.2f}% {100*((s*T)/(sb*Tb)-1):+7.2f}% "
              f"{100*((Tb/T)*(pb/p)-1):+7.2f}% {runs:>5s}"
              + ("" if bad == 0 else f"   !! {bad} frequency mismatches"))
        from collections import Counter
        print(f"{'':34s}   policy: {dict(sorted(Counter(e['core_mhz'] for e, _ in rows).items()))}")
    print(f"{'all-1800 reference':34s} {0:7.2f}% {0:7.2f}% {0:+8.2f}% {0:+7.2f}% {0:+7.2f}%"
          f"      ({Tb:.1f} us, {pb:.2f} W)")


if __name__ == "__main__":
    main(*sys.argv[1:5])
