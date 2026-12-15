# Deciding NPU DVFS at Compile Time

Artifact for the course project report of the same name.

We pick a per-kernel core frequency for an NPU using only the kernel's MLIR, without ever
running it, and compare against a reimplementation of the runtime method of Wang et al.
(ASPLOS '25), which profiles each operator at two or three frequencies.

## What is here

```
ours/mlir_pass/      C++ MLIR analysis pass: extracts the cost model from the IR
ours/model/          performance model, bandwidth measurement, fitting, sensitivity sweep
ours/instrument/     writes the decision back into the IR, builds and scores the runs
ours/instrument/patches/   patches for LLVM/MLIR and PyTorchSim (SetFreqNode support)
ours/results/        the outputs quoted in the report
dvfs_baseline/       our reimplementation of the Wang et al. runtime method
report/              report.tex and report.pdf
```

## Two ways to reproduce

The full pipeline needs a simulator and about 2 GB of compiled kernels, which cannot be
shipped here. So the artifact is arranged in two tiers. **Tier 1 needs nothing but Python**
and covers the model and policy claims. Tier 2 reproduces the measured energy numbers and
needs the simulator.

---

## Tier 1: no external dependencies (Python 3 only)

The measured profiles are included, so everything from the frequency decision onward runs
directly. This reproduces the frequency policies, the model-versus-measurement comparison and
the sensitivity analysis.

### Frequency policy chosen by each method

```bash
# the runtime baseline, from measured profiles (what it gets after its profiling runs)
python3 dvfs_baseline/dvfs_pipeline.py \
  --profile dvfs_baseline/results/ascend910_bert_b4s512/profile.json \
  --layers 1 --classifier slope --interval-us 148 --alpha-mode interp \
  --aicore-anchor-w 56.2 --p-other-w 205.6 --json-out /tmp/ga_base.json

# ours, from the compile-time profile (no kernel was executed to produce this)
python3 dvfs_baseline/dvfs_pipeline.py \
  --profile ours/results/profile_final_bert.json \
  --layers 1 --classifier slope --interval-us 148 --alpha-mode interp \
  --aicore-anchor-w 56.2 --p-other-w 205.6 --json-out /tmp/ga_ours.json
```

### Sensitivity to the assumed power constants

```bash
python3 ours/model/sweep_power_constants.py
```
46 runs, a few minutes. Varies every assumed constant, first in scoring only and then inside
the search, and reports how far the result moves.

### Model accuracy

```bash
python3 ours/model/fit2.py      # needs ours/model/dataset2.json, included
```
Reports the typical error of `Cycles(f) = max(c_core, b_mem*f)` against measured cycles over
all 95 executed kernels at all nine frequencies, and the ablation of each bandwidth term.

---

## Tier 2: full reproduction (needs the simulator)

### Requirements

| Needed | Why | Note |
|---|---|---|
| PyTorchSim / TOGSim | runs the kernels | build per its own instructions |
| A patched `mlir-opt` | emits `SetFreqNode` from the IR attribute | apply `ours/instrument/patches/llvm_setfreq_tog.patch` |
| Patched `AsmParser` | serializes `set_freq_node` | apply `ours/instrument/patches/pytorchsim_setfreq_tog.patch` |
| Compiled kernel dumps and 9-frequency sweep logs | the measured ground truth | ~2 GB per workload, produced by compiling each model through PyTorchSim and sweeping `core_freq_mhz` |

### Environment

```bash
source <pytorchsim>/setup_env.sh
# setup_env.sh points TORCHSIM_LLVM_PATH at an UNPATCHED mlir-opt with no SetFreqNode
# support, and the failure is silent: zero nodes are emitted and the pipeline continues.
# Re-export it AFTER sourcing:
export TORCHSIM_LLVM_PATH=<your patched llvm build>/bin
```

### Build the MLIR pass

```bash
cd ours/mlir_pass && cmake -B build -DMLIR_DIR=<llvm build>/lib/cmake/mlir && cmake --build build
```

### Reproduce each table in the report

```bash
# cost model validation
python3 ours/mlir_pass/validate_pass.py <bert_run> <resnet_run> 0

# DRAM ceiling, flat across frequency
python3 ours/model/peakbw.py

# the main results table, one workload at a time
bash ours/instrument/rerun25.sh bert
bash ours/instrument/rerun25.sh gpt2decode
bash ours/instrument/rerun25.sh resnet

# the full compiler path (IR attribute, not post-compile injection)
bash ours/instrument/rerun27.sh bert
```

Paths to the kernel dumps are set at the top of each script.

## The null control

Every end-to-end run builds a third variant in which all kernels are set to 1800 MHz, so the
instrumentation is applied but changes nothing. It must reproduce the original artefacts
exactly, and the script prints whether it did:

```
rebuilt@1800 == original@1800 in 23/23 kernels
```

This control is cheap and it caught two defects during development that a lot of analysis had
missed. We would run it before trusting any instrumentation result.

Each run also checks that the frequency actually requested for each kernel is the frequency
the simulator reports.

## Known limitations

These are stated in the report and repeated here so nobody is surprised by them.

- The effective-bandwidth constants were fitted against measured sweeps of BERT and ResNet,
  the same kernels used in the evaluation. There is no held-out split. GPT-2 decode was the
  only genuinely out-of-sample workload.
- Predicted DMA bytes are accurate on BERT but under-counted on ResNet convolutions. The cause
  is not resolved.
- Absolute watts come from the reference paper's published measurements, since the simulator
  has no power model. Both compared methods use identical constants.
- The genetic search was run with a single seed and its variance is not characterised.
- The cost model's exact compute and barrier counts are validated on GEMM kernels; vector-only
  kernels are not covered by that check.
- All workloads run in fp32, while the modelled accelerator's cube is an fp16 datapath. At
  fp16 DRAM traffic roughly halves while systolic work does not, so kernels become more
  compute-bound and there is less DVFS headroom than reported here.
