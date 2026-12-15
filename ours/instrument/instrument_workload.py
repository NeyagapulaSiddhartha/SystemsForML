"""Compile-time DVFS instrumentation, end to end (compile-time).

  1. CHARACTERIZE  compile-time model over each kernel's IR   (ours/model)
  2. DECIDE        frequency per kernel from the GA policy computed on the predicted profile
  3. INSTRUMENT    inject a kernel-prologue set_freq_node into each tile_graph.onnx
  4. (TOGSim then applies the frequency when the kernel runs)

usage: instrument_workload.py <run_dir> <ga_policy.json> <measured_profile.json> <out_dir>
"""
import json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inject_setfreq import inject


def main(run_dir, ga_json, profile_json, out_dir):
    prof = json.load(open(profile_json))
    pol  = json.load(open(ga_json))["policy"]
    # expand stage policy -> one frequency per kernel launch (one iteration's worth)
    freqs = []
    for st in pol:
        freqs += [st["f"]] * st["n_ops"]
    n = len(prof)
    if len(freqs) % n:
        print(f"warning: {len(freqs)} op slots not a multiple of {n} kernels"); 
    freqs = freqs[:n]                      # first iteration/layer
    os.makedirs(out_dir, exist_ok=True)
    manifest = []
    for r, f in zip(prof, freqs):
        tr = os.path.join(run_dir, "log", r["trace"])
        trace_txt = open(tr).read()
        m = re.search(r"dump/([a-z0-9]+)", trace_txt)
        if not m: continue
        kd = os.path.join(run_dir, "dump", m.group(1))
        src = os.path.join(kd, "tile_graph.onnx")
        if not os.path.exists(src): continue
        # distinct kernels can share one cached artefact -> key outputs by profile index
        outkey = f"{len(manifest):03d}_{m.group(1)}"
        dst_dir = os.path.join(out_dir, outkey); os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, "tile_graph.onnx")
        inject(src, dst, core=f)
        # the kernel's OWN runtime attribute dir, from its trace: one artefact has several
        # (runtime_0000..0004) and they set different base addresses.  Hard-coding 0000
        # silently simulates the wrong memory .
        parts = trace_txt.strip().split("\n")[0].split(",")
        attr = parts[5] if len(parts) >= 7 else os.path.join(kd, "runtime_0000", "attribute", "0")
        manifest.append(dict(label=r["label"], kernel=m.group(1), outkey=outkey, core_mhz=f,
                             onnx=dst, attribute=attr, trace=r["trace"]))
    # one trace file per kernel, mirroring how the sweep runs them
    for e in manifest:
        with open(os.path.join(out_dir, e.get("outkey", e["kernel"]) + ".trace"), "w") as fh:
            fh.write(f"LAUNCH_KERNEL,0,0,0,{e['onnx']},{e['attribute']},0\n")
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    from collections import Counter
    print(f"instrumented {len(manifest)} kernels -> {out_dir}")
    print("frequency distribution:", dict(sorted(Counter(e['core_mhz'] for e in manifest).items())))
    return manifest


if __name__ == "__main__":
    main(*sys.argv[1:5])
