#!/usr/bin/env bash
# Re-run section 25 (the definitive table) after the two bugs of the project notes / 31.2:
#   - distinct kernels sharing one cached artefact overwrote each other's frequency
#   - the runtime attribute directory was hard-coded to runtime_0000
# Both policies (baseline = GA on the measured profile, ours = GA on the compile-time profile)
# are instrumented into tile_graph.onnx and really executed; a third all-1800 build is the
# reference AND the null control (it must reproduce the original cycles exactly).
#
#   usage: rerun25.sh <bert|resnet> [ours_profile.json]
set -eu
WL=${1:-bert}
P=${SYSML_ROOT}
S=${SCRATCH:-$(dirname "$0")/../../.scratch}
SIM=${TOGSIM_BIN:-${PYTORCHSIM}/TOGSim/build/bin/Simulator}
CFG=$P/ours/configs/ascend910_ours.yml

if [ "$WL" = bert ]; then
  RUN=${SYSML_RUNS}/baseline_bert_b4s512
  MEAS=$P/dvfs_baseline/results/ascend910_bert_b4s512/profile.json
  # ONE transformer layer (the unit that repeats 12x).  With LAYERS=12 the GA plans 276 ops
  # but instrument_workload.py can only realise 23 (one artefact per kernel), so freqs[:23]
  # silently truncated a globally-balanced schedule and penalised the BASELINE far more than
  # us: its loss went 0.94% -> 5.14% purely from the slicing.  LAYERS=1 removes the
  # truncation for both arms and is the only fair comparison at this granularity.
  LAYERS=1; INTERVAL=148; ANCHOR=56.2; OTHER=205.6
elif [ "$WL" = gpt2decode ]; then
  # GPT-2 DECODE, batch 1, seq 512: one token step.  Contrast with BERT (prefill): decode is
  # weight-streaming and memory-bound, prefill is GEMM and compute-bound.
  # No published AICore anchor exists for GPT-2; we reuse BERT's, since it is the same
  # transformer block on the same core.  Stated as an assumption in the report.
  RUN=${SYSML_RUNS}/edge_gpt2_decode_b1s512
  MEAS=$RUN/profile.json
  LAYERS=1; INTERVAL=148; ANCHOR=56.2; OTHER=205.6
else
  RUN=${SYSML_RUNS}/baseline_resnet50_b8
  MEAS=$P/dvfs_baseline/results/ascend910_resnet50_b8/profile.json
  LAYERS=1; INTERVAL=54; ANCHOR=43.8; OTHER=188.9
fi
OURSP=${2:-$S/prof_${WL}_new.json}
W=$S/r25_$WL; rm -rf "$W"; mkdir -p "$W"
source ${PYTORCHSIM}/setup_env.sh >/dev/null 2>&1 || true

ga() {  # ga <profile> <out>
  python3 $P/dvfs_baseline/dvfs_pipeline.py --profile "$1" --layers $LAYERS \
    --classifier slope --interval-us $INTERVAL --alpha-mode interp \
    --aicore-anchor-w $ANCHOR --p-other-w $OTHER --json-out "$2" --quiet
}
echo "== policies =="
ga "$MEAS"  "$W/ga_base.json"      # baseline: needs the profiling runs
ga "$OURSP" "$W/ga_ours.json"      # ours: compile-time only
python3 - "$W/ga_base.json" "$W/ga_1800.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for st in d["policy"]: st["f"] = 1800
json.dump(d, open(sys.argv[2], "w"))
PY

for V in base ours 1800; do
  echo "== instrument: $V =="
  python3 $P/ours/instrument/instrument_workload.py "$RUN" "$W/ga_$V.json" "$MEAS" "$W/i_$V"
  mkdir -p "$W/i_$V/logs"
  ls "$W"/i_$V/*.trace | xargs -P 24 -I{} sh -c \
    'b=$(basename "{}" .trace); "'"$SIM"'" --config "'"$CFG"'" --models_list "{}" > "'"$W"'/i_'"$V"'/logs/$b.log" 2>&1'
done

echo "== null control: the all-1800 build must reproduce the originals =="
python3 - "$W" "$RUN" <<'PY'
import json, os, re, sys
W, RUN = sys.argv[1], sys.argv[2]
TOT = re.compile(r"Total execution cycles:\s*(\d+)")
man = json.load(open(os.path.join(W, "i_1800", "manifest.json")))
bad = []
for e in man:
    a = int(TOT.search(open(f"{W}/i_1800/logs/{e['outkey']}.log").read()).group(1))
    b = int(TOT.search(open(f"{RUN}/sweep/f1800/{e['trace'].replace('.trace','.log')}").read()).group(1))
    if a != b: bad.append((e["label"], a, b))
print(f"  rebuilt@1800 == original@1800 in {len(man)-len(bad)}/{len(man)} kernels")
for x in bad[:6]: print("    MISMATCH", x)
PY

echo "== score =="
python3 $P/ours/instrument/score_two.py "$W" $ANCHOR $OTHER "$WL"
