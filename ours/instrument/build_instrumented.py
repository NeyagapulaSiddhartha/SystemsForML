"""Turn compiler-emitted TOGs (with SetFreqNode) into runnable tile_graph.onnx.

The gem5 compute cycles are carried over from the kernel's existing tile_graph.onnx so the
timing stays real; the only difference from the original artefact is the SETFREQ node that
the compiler emitted from the IR attribute.
"""

import os
_E = os.environ.get
SYSML_ROOT  = _E("SYSML_ROOT",  os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYSML_RUNS  = _E("SYSML_RUNS",  os.path.join(SYSML_ROOT, "runs"))
PYTORCHSIM  = _E("PYTORCHSIM",  os.path.join(SYSML_ROOT, "PytorchSim"))
LLVM_SRC    = _E("LLVM_SRC",    os.path.join(SYSML_ROOT, "llvm_src"))
import json, os, sys
sys.path.insert(0, PYTORCHSIM)
import onnx
from AsmParser.tog_generator import tog_generator


def compute_cycles_from(onnx_path):
    """(cycle, overlapping_cycle) per compute node, in graph order."""
    m = onnx.load(onnx_path)
    out = []
    for n in m.graph.node:
        if n.op_type != "compute_node": continue
        c = [a.i for a in n.attribute if a.name == "torchsim_cycle"]
        o = [a.i for a in n.attribute if a.name == "torchsim_overlapping_cycle"]
        out.append((c[0] if c else 10, o[0] if o else 0))
    return out


def restore_overlap(dst_onnx, pairs):
    """generate_tile_graph recomputes overlap from x_offset/w_offset, which are not
    recoverable per kernel.  Write the original (cycle, overlap) pairs back instead."""
    m = onnx.load(dst_onnx); i = 0
    for n in m.graph.node:
        if n.op_type != "compute_node": continue
        if i >= len(pairs): break
        for a in n.attribute:
            if a.name == "torchsim_cycle": a.i = pairs[i][0]
            elif a.name == "torchsim_overlapping_cycle": a.i = pairs[i][1]
        i += 1
    onnx.save(m, dst_onnx)


def main(annot_dir, run_dir, out_dir):
    man = json.load(open(os.path.join(annot_dir, "manifest.json")))
    os.makedirs(out_dir, exist_ok=True)
    built, bad = [], 0
    for e in man:
        orig = os.path.join(run_dir, "dump", e["kernel"], "tile_graph.onnx")
        if not os.path.exists(orig): bad += 1; continue
        cycles = compute_cycles_from(orig)
        kdir = os.path.join(out_dir, e.get("outkey", e["kernel"])); os.makedirs(kdir, exist_ok=True)
        dst = os.path.join(kdir, "tile_graph.onnx")
        try:
            g = tog_generator([e["label"]])
            g.load_file(e["tog"])
            n_comp = sum(1 for v in g.node_dict.values() if type(v).__name__ == "compute_node")
            if n_comp != len(cycles):
                bad += 1; continue                     # node order changed: skip rather than guess
            g.generate_tile_graph(name=dst, cycle_list=[c for c, _ in cycles], x_offset=0,
                                  w_offset=0, vector_lane=16)
            restore_overlap(dst, cycles)
        except Exception:
            bad += 1; continue
        m = onnx.load(dst)
        if not any(n.op_type == "set_freq_node" for n in m.graph.node): bad += 1; continue
        with open(os.path.join(out_dir, e.get("outkey", e["kernel"]) + ".trace"), "w") as fh:
            fh.write(f"LAUNCH_KERNEL,0,0,0,{dst},{e['attribute']},0\n")
        built.append(dict(e, onnx=dst))
    json.dump(built, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    print(f"built {len(built)}/{len(man)} instrumented artefacts ({bad} skipped) -> {out_dir}")
    return built


if __name__ == "__main__":
    main(*sys.argv[1:4])
