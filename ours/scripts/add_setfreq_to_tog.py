"""Copy a TOG (tile_graph.onnx) and put SETFREQ nodes in front of it (kernel-level, before the outermost loop).

usage: python add_setfreq_to_tog.py <in.onnx> <out.onnx> [core=<MHz>] [uncore=<MHz>]

Each request becomes  set_freq_node {torchsim_freq_domain: "core"|"uncore", torchsim_freq_mhz: MHz}.
This is the node the compiler-side instrumentation will emit; the script lets the simulator side be tested on
already-compiled kernels.
"""
import sys

import onnx
from onnx import helper


def set_freq_node(domain, mhz, idx):
    return helper.make_node("set_freq_node", inputs=[], outputs=[], name=f"set_freq_{domain}_{idx}",
                            torchsim_freq_domain=domain, torchsim_freq_mhz=int(mhz))


def main():
    src, dst, reqs = sys.argv[1], sys.argv[2], sys.argv[3:]
    m = onnx.load(src)
    nodes = []
    for i, r in enumerate(reqs):
        domain, mhz = r.split("=")
        assert domain in ("core", "uncore"), r
        nodes.append(set_freq_node(domain, mhz, i))
    old = list(m.graph.node)
    del m.graph.node[:]
    m.graph.node.extend(nodes + old)
    onnx.save(m, dst)
    print(f"{dst}: {len(nodes)} set_freq_node + {len(old)} nodes")


if __name__ == "__main__":
    main()
