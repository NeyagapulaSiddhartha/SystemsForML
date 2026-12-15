#!/usr/bin/env python3
"""Part A / D.4 aggregator + Fig. 12 classifier for the PyTorchSim (TOGSim) DVFS baseline.

Inputs (all produced by running a torch.compile'd model on the `npu` device):
  --wrapper  Inductor wrapper .py (has `def call(args)` + kernel definitions with `origins={...}`)
  --order    text file listing the per-launch `.trace` files in chronological launch order
  --sweep    FREQ=DIR pairs: TOGSim logs of re-running each trace at that core frequency
             (log file name == trace file name with .log), e.g. 1050=sweep/f1050 600=sweep/f600
  --ref-freq frequency (MHz) whose logs play the role of the "profiler" for classification

What it does
  1. Launch -> operator: walks call() in the wrapper; every kernel call is one TOGSim launch.
     Kernel origins (aten ops fused into the kernel) come from the kernel definition.
  2. Per-core aggregation: parses per-core stats from each TOGSim log (last occurrence wins);
     kernel cycles = TOGSim "Total execution cycles"; also reports core load imbalance.
  3. Fig. 12 classification from "pipeline ratios" = unit active cycles / total cycles:
        sum(ratios) < 1  -> no-pipeline          (HFC/LFC: see --nopipe-as)
        max(ratio)  < T  -> latency-bound        (T=0.8 in the paper)         -> HFC
        max is DMA       -> uncore-bound (Ld/St)                              -> LFC
        else             -> core-bound (systolic / vector)                    -> HFC
  4. Ground truth from the frequency sweep: measured slowdown going from the top to the bottom
     frequency vs the ideal 1/f slowdown; a kernel is *measured-sensitive* if slowdown is close
     to ideal and *measured-insensitive* if time barely changes.
"""
import argparse, ast, json, re, sys
from pathlib import Path

CORE_LINE = re.compile(r"Core \[(\d+)\] : (.*)")


# ----------------------------------------------------------------------------- wrapper parsing
def parse_wrapper(path):
    src = Path(path).read_text()
    # kernel definitions: <name> = custom_async_compile.mlir('''...''', ... origins={...}, arg_attributes=[...]
    kernels = {}
    for m in re.finditer(r"^(\w+) = custom_async_compile\.mlir\(", src, re.M):
        name = m.group(1)
        end = src.find("vlen=", m.end())
        body = src[m.end():end]
        o = re.search(r"origins=(\{[^}]*\})", body)
        ls = re.search(r"loop_size=(\[[^\]]*\]|None)", body)
        kernels[name] = {
            "origins": sorted(ast.literal_eval(o.group(1))) if o else [],
            "loop_size": ast.literal_eval(ls.group(1)) if ls else None,
        }
    # call sequence
    call_src = src[src.index("def call(args):"):src.index("def benchmark_compiled_module")]
    # template kernels with a Python-side wrapper (e.g. conv: input padding/permute) are called as wrapper_<name>(...)
    seq = re.findall(r"^\s+(?:wrapper_)?((?:mlir|extension)_kernel_\d+)\(", call_src, re.M)
    return kernels, seq


# ----------------------------------------------------------------------------- log parsing
def parse_log(path):
    """Return dict: total_cycles, per-core stats (last occurrence of each stat wins)."""
    cores, total = {}, None
    for line in Path(path).read_text(errors="replace").splitlines():
        m = re.search(r"Total execution cycles: (\d+)", line)
        if m:
            total = int(m.group(1))
        m = CORE_LINE.search(line)
        if not m:
            continue
        c, rest = int(m.group(1)), m.group(2)
        d = cores.setdefault(c, {"sa_active": {}})
        if (x := re.match(r"Systolic array \[(\d+)\] utilization\(%\): ([\d.]+), active_cycles: (\d+), idle_cycles: (\d+)", rest)):
            d["sa_active"][int(x.group(1))] = int(x.group(3))
        elif (x := re.match(r"DMA active_cycles: (\d+), DMA idle_cycles: (\d+), DRAM BW: ([\d.]+) GB/s", rest)):
            d["dma_active"], d["dram_bw"] = int(x.group(1)), float(x.group(3))
        elif (x := re.match(r"Vector unit utilization\(%\): ([\d.]+), active cycle: (\d+)", rest)):
            d["vu_active"] = int(x.group(2))
        elif (x := re.match(r"Total_cycles: (\d+)", rest)):
            d["cycles"] = int(x.group(1))
        elif (x := re.match(r"COMP\s+inst_count: (\d+) \(GEMM: (\d+), Vector: (\d+)\)", rest)):
            d["gemm_inst"], d["vec_inst"] = int(x.group(2)), int(x.group(3))
    return {"total": total, "cores": cores}


def ratios(core):
    """Pipeline ratios of one core. systolic = mean over arrays (they work in parallel on one pipeline)."""
    cyc = max(core.get("cycles", 0), 1)
    sa = core["sa_active"]
    sa_ratio = (sum(sa.values()) / len(sa) / cyc) if sa else 0.0
    return {"systolic": sa_ratio,
            "vector": core.get("vu_active", 0) / cyc,
            "dma": core.get("dma_active", 0) / cyc}


# ----------------------------------------------------------------------------- classification
def classify(r, lat_thresh=0.8):
    if sum(r.values()) < 1.0:
        return "no-pipeline"
    if max(r.values()) < lat_thresh:
        return "latency"
    top = max(r, key=r.get)
    return "uncore" if top == "dma" else "core"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wrapper", required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--base", required=True, help="dir that the paths in --order are relative to")
    ap.add_argument("--sweep", nargs="+", required=True, metavar="FREQ=DIR")
    ap.add_argument("--ref-freq", type=int, default=1050)
    ap.add_argument("--lat-thresh", type=float, default=0.8)
    ap.add_argument("--labels", help="optional JSON list of human labels, one per launch")
    ap.add_argument("--json-out")
    a = ap.parse_args()

    kernels, seq = parse_wrapper(a.wrapper)
    traces = [Path(a.base) / l.strip() for l in Path(a.order).read_text().splitlines() if l.strip()]
    if len(seq) != len(traces):
        sys.exit(f"call() has {len(seq)} kernel calls but {len(traces)} traces were launched")
    labels = json.loads(Path(a.labels).read_text()) if a.labels else [None] * len(seq)
    sweep = {int(f): Path(d) for f, d in (s.split("=") for s in a.sweep)}
    freqs = sorted(sweep)
    fmax, fmin = freqs[-1], freqs[0]

    rows = []
    for i, (kname, tr) in enumerate(zip(seq, traces)):
        logs = {f: parse_log(sweep[f] / (tr.stem + ".log")) for f in freqs}
        ref = logs[a.ref_freq]
        per_core = {c: ratios(v) | {"cycles": v.get("cycles")} for c, v in ref["cores"].items()}
        # Fig. 12 ratios = mean over the cores that actually ran the kernel (the paper's per-AICore pipeline
        # utilisation); idle cores would otherwise dilute every ratio (e.g. 8 of 32 cores active -> ratios / 4).
        keys = ("systolic", "vector", "dma")
        busy = {c: pc for c, pc in per_core.items() if any(pc[k] > 0 for k in keys)} or per_core
        r = {k: sum(pc[k] for pc in busy.values()) / len(busy) for k in keys}
        def mean_ratios(lg):
            pcs = [ratios(v) for v in lg["cores"].values() if v.get("cycles")]
            return {k: sum(p[k] for p in pcs) / max(len(pcs), 1) for k in keys}
        ratios_by_f = {f: mean_ratios(logs[f]) for f in freqs}
        active_cores = {f: sum(1 for v in logs[f]["cores"].values()
                               if v.get("dma_active", 0) or v.get("vu_active", 0) or sum(v["sa_active"].values()))
                        for f in freqs}
        cyc = {f: logs[f]["total"] for f in freqs}
        t = {f: cyc[f] / f for f in freqs}               # microseconds (cycles / MHz)
        slow = t[fmin] / t[fmax]                          # measured slowdown at lowest frequency
        ideal = fmax / fmin
        sens = (slow - 1) / (ideal - 1)                   # 1.0 = fully frequency-bound, 0.0 = insensitive
        cc = [pc["cycles"] for pc in per_core.values()]
        cls = classify(r, a.lat_thresh)
        rows.append({
            "idx": i, "label": labels[i] or kname, "kernel": kname,
            "origins": kernels[kname]["origins"], "trace": tr.name,
            "ratios": r, "class": cls, "ratios_by_f": ratios_by_f, "active_cores": active_cores,
            "pred_group": "HFC" if cls in ("core", "latency") else ("LFC" if cls == "uncore" else "n/a"),
            "cycles": cyc, "time_us": t, "slowdown_at_min": slow, "sensitivity": sens,
            "core_imbalance": (max(cc) - min(cc)) / max(cc) if cc else 0.0,
            "dram_bw_gbs": {c: v.get("dram_bw") for c, v in ref["cores"].items()},
        })

    # ---- report
    print(f"classification profile @ {a.ref_freq} MHz; sensitivity = measured (slowdown-1)/(ideal-1) "
          f"between {fmax} and {fmin} MHz, ideal slowdown {fmax/fmin:.2f}x\n")
    hdr = f"{'#':>2} {'label':<22}{'SA':>6}{'VU':>6}{'DMA':>6}  {'class':<12}{'grp':<4}" \
          + "".join(f"{f:>9}" for f in freqs) + f"{'T@min/T@max':>12}{'sens':>7}{'imbal':>7}"
    print(hdr + "   (cycles per frequency)")
    for r in rows:
        print(f"{r['idx']:>2} {r['label']:<22}{r['ratios']['systolic']:>6.2f}{r['ratios']['vector']:>6.2f}"
              f"{r['ratios']['dma']:>6.2f}  {r['class']:<12}{r['pred_group']:<4}"
              + "".join(f"{r['cycles'][f]:>9}" for f in freqs)
              + f"{r['slowdown_at_min']:>12.2f}{r['sensitivity']:>7.2f}{r['core_imbalance']:>7.3f}")

    tot = {f: sum(r["time_us"][f] for r in rows) for f in freqs}
    print("\nlayer time (us): " + ", ".join(f"{f}MHz={tot[f]:.1f}" for f in freqs))
    print("\ntime share by predicted class @", a.ref_freq, "MHz:")
    for c in ("core", "latency", "uncore", "no-pipeline"):
        s = sum(r["time_us"][a.ref_freq] for r in rows if r["class"] == c)
        n = sum(1 for r in rows if r["class"] == c)
        print(f"  {c:<12} {n:>2} launches  {100*s/tot[a.ref_freq]:5.1f}% of time")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(rows, indent=1, default=str))
        print("wrote", a.json_out)


if __name__ == "__main__":
    main()
