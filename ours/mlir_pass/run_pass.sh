#!/bin/bash
# Run the cost-model pass over a kernel's .mlir, in the same pipeline position as
# -test-tile-operation-graph.  Usage: run_pass.sh <kernel.mlir> [out.json]
LLVM=${TORCHSIM_LLVM_PATH:-${SYSML_BASE}/torchsim_deps/riscv-llvm/riscv-llvm/bin}
PLUGIN=$(dirname "$0")/build/PyTorchSimCostModel.so
PIPE='builtin.module(func.func(test-loop-padding{timing_mode=1},dma-fine-grained{systolic-array-size=16},global-idx{vlen=256}),test-pytorchsim-to-vcix{systolic-array-size=16 vlen=256},pytorchsim-cost-model)'
"$LLVM/mlir-opt" --load-pass-plugin="$PLUGIN" --pass-pipeline="$PIPE" "$1" -o /dev/null 2>&1
