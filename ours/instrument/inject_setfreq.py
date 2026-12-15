"""Inject a kernel-prologue SETFREQ into a compiled tile_graph.onnx.

This is the "lowering" half of the compile-time DVFS method, analogous to prior compile-time CPU work's
CoreToLLVM/UncoreToLLVM: the characterization decides a frequency, and this writes it
into the compiled artefact so the hardware (here TOGSim) applies it when the kernel runs.

TOGSim contract (TOGSim/src/TileGraphParser.cc:765):
    op_type = "set_freq_node"
    attrs   : torchsim_freq_domain = "core" | "uncore"   (string)
              torchsim_freq_mhz    = <int>
    position: outside every loop -> we prepend, so the parser sees loop depth 0.

usage: inject_setfreq.py <in.onnx> <out.onnx> --core 1400 [--uncore 1800]
"""
import argparse, onnx


def make_set_freq(domain: str, mhz: int) -> onnx.NodeProto:
    n = onnx.helper.make_node("set_freq_node", inputs=[], outputs=[],
                              name=f"set_freq_{domain}_{mhz}")
    a = n.attribute.add(); a.name = "torchsim_freq_domain"
    a.type = onnx.AttributeProto.STRING; a.s = domain.encode()
    b = n.attribute.add(); b.name = "torchsim_freq_mhz"
    b.type = onnx.AttributeProto.INT;    b.i = int(mhz)
    return n


def inject(in_path, out_path, core=None, uncore=None):
    model = onnx.load(in_path)
    nodes = list(model.graph.node)
    # drop any SETFREQ already present, then prepend ours (kernel prologue)
    nodes = [n for n in nodes if n.op_type != "set_freq_node"]
    new = []
    if core:   new.append(make_set_freq("core", core))
    if uncore: new.append(make_set_freq("uncore", uncore))
    del model.graph.node[:]
    model.graph.node.extend(new + nodes)
    onnx.save(model, out_path)
    return len(new), len(nodes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--core", type=int); ap.add_argument("--uncore", type=int)
    a = ap.parse_args()
    n_new, n_old = inject(a.inp, a.out, a.core, a.uncore)
    print(f"injected {n_new} set_freq_node(s) before {n_old} existing nodes -> {a.out}")
