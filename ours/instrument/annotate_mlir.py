"""Write the compile-time DVFS decision back into each kernel's MLIR, then recompile.

This closes the loop: the characterization's chosen frequency becomes an attribute on
`func.func @kernel`, the patched -test-tile-operation-graph turns it into a SetFreqNode,
tog_generator emits a `set_freq_node`, and TOGSim applies it.  Nothing is patched after
the compiler runs.

usage: annotate_mlir.py <run_dir> <ga_policy.json> <measured_profile.json> <out_dir>
"""

import os
_E = os.environ.get
SYSML_ROOT  = _E("SYSML_ROOT",  os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYSML_RUNS  = _E("SYSML_RUNS",  os.path.join(SYSML_ROOT, "runs"))
PYTORCHSIM  = _E("PYTORCHSIM",  os.path.join(SYSML_ROOT, "PytorchSim"))
LLVM_SRC    = _E("LLVM_SRC",    os.path.join(SYSML_ROOT, "llvm_src"))
import json, os, re, subprocess, sys

LLVM = os.environ.get("TORCHSIM_LLVM_PATH", LLVM_SRC + "/build/bin")
PIPE = ("builtin.module(func.func(test-loop-padding{{timing_mode=1}},"
        "dma-fine-grained{{systolic-array-size={A}}},global-idx{{vlen={V}}}),"
        "test-pytorchsim-to-vcix{{systolic-array-size={A} vlen={V}}},"
        "func.func(test-tile-operation-graph{{vectorlane={A} sample-mode=0}}))")


def annotate(mlir_text, mhz, domain="core"):
    i = mlir_text.index("func.func @kernel")
    j = mlir_text.index("{", mlir_text.index(")", i))
    attr = f'attributes {{torchsim_freq_mhz = {int(mhz)} : i64, torchsim_freq_domain = "{domain}"}} '
    return mlir_text[:j] + attr + mlir_text[j:]


def main(run_dir, ga_json, profile_json, out_dir, array=16, vlen=256):
    prof = json.load(open(profile_json))
    freqs = []
    for st in json.load(open(ga_json))["policy"]:
        freqs += [st["f"]] * st["n_ops"]
    freqs = freqs[:len(prof)]
    os.makedirs(out_dir, exist_ok=True)
    man = []
    for idx, (r, f) in enumerate(zip(prof, freqs)):
        tr = os.path.join(run_dir, "log", r["trace"])
        trace_txt = open(tr).read()
        m = re.search(r"dump/([a-z0-9]+)", trace_txt)
        if not m: continue
        # The kernel's OWN runtime attribute directory, taken from its trace.  One compiled
        # artefact is launched with several of them (runtime_0000..0004) -- that is how
        # q_proj/k_proj/v_proj/out_proj share a dump dir but read different tensors.  Hard-coding
        # runtime_0000 silently simulates the wrong addresses: q_proj then reports 92,704 cycles
        # instead of 78,282, which was mis-attributed to SETFREQ overhead .
        parts = trace_txt.strip().split("\n")[0].split(",")
        attr = parts[5] if len(parts) >= 7 else os.path.join(
            run_dir, "dump", m.group(1), "runtime_0000", "attribute", "0")
        kd = os.path.join(run_dir, "dump", m.group(1))
        mls = [x for x in os.listdir(kd) if x.endswith(".mlir") and "_sample" not in x]
        if not mls: continue
        # Distinct kernels can share ONE cached artefact (BERT: q/k/v/out_proj all compile to
        # the same dump dir).  Keying the output by the dump id alone made them overwrite each
        # other, so only the last kernel's frequency survived.  Key by profile index instead.
        outkey = f"{idx:03d}_{m.group(1)}"
        kdir = os.path.join(out_dir, outkey); os.makedirs(kdir, exist_ok=True)
        src = os.path.join(kd, mls[0])
        ann = os.path.join(kdir, "kernel_annotated.mlir")
        open(ann, "w").write(annotate(open(src).read(), f))
        # recompile: the patched TOG pass emits the SetFreqNode
        tog = os.path.join(kdir, "tog.py")
        cmd = [os.path.join(LLVM, "mlir-opt"),
               f"--pass-pipeline={PIPE.format(A=array, V=vlen)}", ann, "-o", os.devnull]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        open(tog, "w").write(res.stdout)
        man.append(dict(label=r["label"], kernel=m.group(1), outkey=outkey, core_mhz=f, tog=tog,
                        mlir=ann, trace=r["trace"],
                        attribute=attr,
                        has_node="SetFreqNode" in res.stdout))
    json.dump(man, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    ok = sum(1 for e in man if e["has_node"])
    from collections import Counter
    print(f"annotated+recompiled {len(man)} kernels -> {out_dir}")
    print(f"  SetFreqNode emitted by the compiler in {ok}/{len(man)}")
    print(f"  frequencies: {dict(sorted(Counter(e['core_mhz'] for e in man).items()))}")
    return man


if __name__ == "__main__":
    main(*sys.argv[1:5])
