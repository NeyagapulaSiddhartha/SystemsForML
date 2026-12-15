#!/usr/bin/env bash
# Baseline-isolation check for ours-dev simulator changes: the current TOGSim binary, run with the BASELINE
# config (no dvfs_enable), must reproduce the saved baseline cycles of every kernel trace exactly.
#
# usage: regress_baseline.sh [freqs="1800 1000"] [parallel_jobs=100]
#   checks ${SYSML_RUNS}/baseline_resnet50_b8 (72 traces) and baseline_bert_b4s512 (23 traces)
#   against their saved sweep/f<F>/*.log (from freq_sweep.sh with the baseline simulator).
#   Prints "<run> f<F>: mismatches k/N" and exits 1 if any k > 0.
set -u
FREQS=${1:-"1800 1000"}; P=${2:-100}
export SIM=${TOGSIM_BIN:-${PYTORCHSIM}/TOGSim/build/bin/Simulator}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/regress.XXXX"); export OUT
source ${PYTORCHSIM}/setup_env.sh >/dev/null 2>&1
rc=0
for RUN in ${SYSML_RUNS}/baseline_resnet50_b8 ${SYSML_RUNS}/baseline_bert_b4s512; do
  export RUN
  for F in $FREQS; do mkdir -p "$OUT/$(basename $RUN)/f$F"; done
  for F in $FREQS; do while read -r t; do echo "$F $t"; done < "$RUN/order.txt"; done |
    xargs -P "$P" -L 1 sh -c 'b=$(basename "$1" .trace); cd "$RUN"; "$SIM" --config "$RUN/sweep/asc_f$0.yml" --models_list "$RUN/$1" > "$OUT/$(basename $RUN)/f$0/$b.log" 2>&1'
  for F in $FREQS; do
    bad=0; n=0
    while read -r t; do b=$(basename "$t" .trace); n=$((n + 1))
      x=$(grep "Total execution cycles" "$RUN/sweep/f$F/$b.log" | awk '{print $NF}')
      y=$(grep "Total execution cycles" "$OUT/$(basename $RUN)/f$F/$b.log" | awk '{print $NF}')
      if [ -z "$x" ] || [ "$x" != "$y" ]; then bad=$((bad + 1)); echo "  MISMATCH $b f$F saved=$x now=$y"; fi
    done < "$RUN/order.txt"
    echo "$(basename $RUN) f$F: mismatches $bad/$n"
    [ $bad -eq 0 ] || rc=1
  done
done
rm -rf "$OUT"
[ $rc -eq 0 ] && echo "BASELINE REGRESSION: PASS" || echo "BASELINE REGRESSION: FAIL"
exit $rc
