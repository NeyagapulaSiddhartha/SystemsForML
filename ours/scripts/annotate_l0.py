"""Annotate an already-compiled kernel's TOG with L0 operand sizes (wrapper around AsmParser/l0_annotate.py,
which the frontend also runs on every new kernel).

usage: python annotate_l0.py <kernel_dump_dir> <out.onnx> [--print]
"""

import os
_E = os.environ.get
SYSML_ROOT  = _E("SYSML_ROOT",  os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYSML_RUNS  = _E("SYSML_RUNS",  os.path.join(SYSML_ROOT, "runs"))
PYTORCHSIM  = _E("PYTORCHSIM",  os.path.join(SYSML_ROOT, "PytorchSim"))
LLVM_SRC    = _E("LLVM_SRC",    os.path.join(SYSML_ROOT, "llvm_src"))
import sys

sys.path.insert(0, PYTORCHSIM)
from AsmParser.l0_annotate import main  # noqa: E402

if __name__ == "__main__":
    main()
