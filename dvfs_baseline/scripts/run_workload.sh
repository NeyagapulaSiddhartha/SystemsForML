#!/usr/bin/env bash
# Compile + simulate one PyTorch script on PyTorchSim (Inductor -> MLIR -> TOGSim).
#
# usage: run_workload.sh <out_dir> <togsim_config.yml> <python_script> [script args...]
#
#   <out_dir>/dump  Inductor/MLIR dump (incl. the wrapper .py with the kernel launch order)
#   <out_dir>/log   one TOGSim .trace + .log per kernel launch
#   <out_dir>/run.out  script stdout/stderr, last line "exit <rc> secs <s>"
#
# Use a SHORT out_dir for functional runs (pytorchsim_functional_mode: 1): Spike's proxy kernel limits the
# argument list to 2048 bytes and kernels with many tensors pass long dump paths (e.g. ${SYSML_RUNS}/x).
set -u
[ $# -ge 3 ] || { sed -n 2,13p "$0"; exit 2; }
OUT=$(realpath -m "$1"); CFG=$(realpath "$2"); PY=$(realpath "$3"); shift 3
PTS=${PYTORCHSIM_ROOT:-${PYTORCHSIM}}
PYBIN=${PYBIN:-${CONDA_HOME}/envs/pytorchsim/bin/python}
source "$PTS/setup_env.sh" >/dev/null 2>&1
mkdir -p "$OUT/dump" "$OUT/log"
export PATH=$(dirname "$PYBIN"):$PATH TORCHSIM_DUMP_PATH=$OUT/dump TORCHSIM_LOG_PATH=$OUT/log TOGSIM_CONFIG=$CFG
cd "$OUT"; s=$(date +%s)
"$PYBIN" "$PY" "$@" > "$OUT/run.out" 2>&1; rc=$?
echo "exit $rc secs $(($(date +%s) - s))" >> "$OUT/run.out"
grep -E "PASSED|FAILED|^CASE|^STAGE|^done" "$OUT/run.out"
echo "traces: $(ls "$OUT"/log/*.trace 2>/dev/null | wc -l)   $(tail -1 "$OUT/run.out")"
exit $rc
