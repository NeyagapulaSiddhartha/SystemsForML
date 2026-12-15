#!/usr/bin/env bash
# Re-run section 27 (the full compiler path) with the REFITTED model constants
# (BWMAX 1845 GB/s measured, R0 40, N0 24).  Section 27's numbers used the old BWMAX = 2600.
#
# Two things the first attempt got wrong, both fixed here:
#   (a) setup_env.sh re-points TORCHSIM_LLVM_PATH at the UNPATCHED release build, which has no
#       SetFreqNode support.  annotate_mlir then emits 0 nodes SILENTLY.  Re-export AFTER it.
#   (b) the all-1800 reference must come from the SAME artefacts through the SAME config,
#       not from the baseline-config sweep logs -- otherwise config differences are scored as
#       DVFS effects.  Here it is a second instrumented build with every kernel forced to 1800.
#
#   usage: rerun27.sh <bert|resnet>
set -eu
WL=${1:-bert}
S=${SCRATCH:-$(dirname "$0")/../../.scratch}
P=${SYSML_ROOT}
SIM=${TOGSIM_BIN:-${PYTORCHSIM}/TOGSim/build/bin/Simulator}
CFG=$P/ours/configs/ascend910_ours.yml

if [ "$WL" = bert ]; then
  RUN=${SYSML_RUNS}/baseline_bert_b4s512
  MEAS=$P/dvfs_baseline/results/ascend910_bert_b4s512/profile.json
  LAYERS=12; INTERVAL=148; ANCHOR=56.2; OTHER=205.6
else
  RUN=${SYSML_RUNS}/baseline_resnet50_b8
  MEAS=$P/dvfs_baseline/results/ascend910_resnet50_b8/profile.json
  LAYERS=1; INTERVAL=54; ANCHOR=43.8; OTHER=188.9
fi
W=$S/r27_$WL; rm -rf "$W"; mkdir -p "$W"
source ${PYTORCHSIM}/setup_env.sh >/dev/null 2>&1 || true
export TORCHSIM_LLVM_PATH=${LLVM_SRC}/build/bin   # see (a) above

echo "== 1. GA on the refitted compile-time profile =="
python3 $P/dvfs_baseline/dvfs_pipeline.py --profile $S/prof_${WL}_new.json \
  --layers $LAYERS --classifier slope --interval-us $INTERVAL --alpha-mode interp \
  --aicore-anchor-w $ANCHOR --p-other-w $OTHER --json-out $W/ga.json --quiet

# an all-1800 policy with the same shape, for the reference build
python3 - "$W/ga.json" "$W/ga1800.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for st in d["policy"]: st["f"] = 1800
json.dump(d, open(sys.argv[2], "w"))
PY

for V in dvfs ref; do
  GA=$W/ga.json; [ $V = ref ] && GA=$W/ga1800.json
  echo "== 2.$V annotate the IR and recompile =="
  python3 $P/ours/instrument/annotate_mlir.py "$RUN" "$GA" "$MEAS" "$W/annot_$V"
  echo "== 3.$V build instrumented artefacts =="
  python3 $P/ours/instrument/build_instrumented.py "$W/annot_$V" "$RUN" "$W/instr_$V"
  echo "== 4.$V simulate =="
  mkdir -p "$W/instr_$V/logs"
  ls "$W"/instr_$V/*.trace | xargs -P 24 -I{} sh -c \
    'b=$(basename "{}" .trace); "'"$SIM"'" --config "'"$CFG"'" --models_list "{}" > "'"$W"'/instr_'"$V"'/logs/$b.log" 2>&1'
done

echo "== 5. score (both sides are real simulated execution of compiler-emitted artefacts) =="
python3 $P/ours/instrument/score_fullpath.py "$W" $ANCHOR $OTHER "$WL refit-1845 full compiler path"
