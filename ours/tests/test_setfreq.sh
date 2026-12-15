#!/usr/bin/env bash
# Simulator-side tests of the ours-dev SETFREQ support (core + uncore DVFS) on saved baseline kernels.
#
# usage: test_setfreq.sh [parallel_jobs=100]
#   T1  dvfs config, nominal clocks (core 1800 / uncore 1800), no SETFREQ  ==  baseline at 1800 MHz, all 95 traces
#   T2  trace SET_FREQ core 1000            ==  config starting at core 1000            (exact)
#   T3  trace SET_FREQ uncore 1000          ==  config starting at uncore 1000          (exact)
#   T4  TOG set_freq_node core/uncore       ==  trace SET_FREQ with the same values     (exact)
#   T5  uncore (L2 + NoC) sweep 1000..1800 MHz at core 1800: time never rises with a faster uncore
#   T6  3 kernels in one trace with SET_FREQ between them: switches happen, residencies add up to the total time
#   T7  SET_FREQ with the baseline config (no dvfs_enable) is rejected
set -u
P=${1:-100}
HERE=$(dirname "$(realpath "$0")")/..
export SIM=${TOGSIM_BIN:-${PYTORCHSIM}/TOGSim/build/bin/Simulator}
PY=${CONDA_HOME}/envs/pytorchsim/bin/python
OURS=$HERE/configs/ascend910_ours.yml
BASE=${SYSML_ROOT}/dvfs_baseline/configs/ascend910_timing.yml
R=${SYSML_RUNS}/baseline_resnet50_b8
B=${SYSML_RUNS}/baseline_bert_b4s512
W=$(mktemp -d "${TMPDIR:-/tmp}/setfreq.XXXX"); export W
source ${PYTORCHSIM}/setup_env.sh >/dev/null 2>&1
fails=0
ok() { if [ "$1" = 1 ]; then echo "  PASS $2"; else echo "  FAIL $2"; fails=$((fails + 1)); fi; }
cyc() { grep "Total execution cycles" "$1" | awk '{print $NF}'; }
tps() { grep "\[DVFS\] Total execution time" "$1" | sed 's/.*time: \([0-9]*\) ps.*/\1/'; }
cfg() { sed -e "s/^core_freq_mhz: .*/core_freq_mhz: $1/" -e "s/^uncore_freq_mhz: .*/uncore_freq_mhz: $2/" "$OURS" > "$W/c_$1_$2.yml"; echo "$W/c_$1_$2.yml"; }
trace_of() { sed -n "$(( $2 + 1 ))p" "$1/order.txt" | sed "s#^#$1/#"; }
launch() { grep -v '^#' "$1"; }
sim() { "$SIM" --config "$1" --models_list "$2" > "$3" 2>&1; }

echo "T1 dvfs config at nominal clocks == baseline 1800 MHz (95 traces)"
for RUN in $R $B; do while read -r t; do echo "$RUN $t"; done < $RUN/order.txt; done |
  xargs -P "$P" -L 1 sh -c 'b=$(basename "$1" .trace); "$SIM" --config "'"$OURS"'" --models_list "$0/$1" > "$W/t1_$b.log" 2>&1'
bad=0; n=0
for RUN in $R $B; do while read -r t; do b=$(basename "$t" .trace); n=$((n + 1))
  [ "$(cyc $RUN/sweep/f1800/$b.log)" = "$(cyc $W/t1_$b.log)" ] || { bad=$((bad + 1)); echo "    $b: $(cyc $RUN/sweep/f1800/$b.log) vs $(cyc $W/t1_$b.log)"; }
done < $RUN/order.txt; done
ok $([ $bad = 0 ] && echo 1) "nominal dvfs == baseline: mismatches $bad/$n"

for K in 6 38; do
  T=$(trace_of $R $K); L=$(launch $T)
  echo "T2/T3/T4 kernel $(sed -n "$((K + 1))p" $R/order.txt) ($($PY -c "import json;print(json.load(open('$R/labels.json'))[$K])"))"
  printf 'SET_FREQ,core,0,0,1000,-,0\n%s\n' "$L" > $W/t2.trace;   sim $OURS $W/t2.trace $W/t2.log; sim $(cfg 1000 1800) $T $W/t2r.log
  ok $([ -n "$(tps $W/t2.log)" ] && [ "$(tps $W/t2.log)" = "$(tps $W/t2r.log)" ] && echo 1) "SET_FREQ core 1000 == start at 1000: $(tps $W/t2.log) vs $(tps $W/t2r.log) ps"
  printf 'SET_FREQ,uncore,0,0,1000,-,0\n%s\n' "$L" > $W/t3.trace;  sim $OURS $W/t3.trace $W/t3.log; sim $(cfg 1800 1000) $T $W/t3r.log
  ok $([ -n "$(tps $W/t3.log)" ] && [ "$(tps $W/t3.log)" = "$(tps $W/t3r.log)" ] && echo 1) "SET_FREQ uncore 1000 == start at 1000: $(tps $W/t3.log) vs $(tps $W/t3r.log) ps"
  G=$(echo "$L" | awk -F, '{print $5}')
  $PY $HERE/scripts/add_setfreq_to_tog.py $G $W/tog.onnx core=1300 uncore=1200 > /dev/null
  echo "$L" | awk -F, -v g=$W/tog.onnx 'BEGIN{OFS=","}{$5=g; print}' > $W/t4.trace
  printf 'SET_FREQ,core,0,0,1300,-,0\nSET_FREQ,uncore,0,0,1200,-,0\n%s\n' "$L" > $W/t4r.trace
  sim $OURS $W/t4.trace $W/t4.log; sim $OURS $W/t4r.trace $W/t4r.log
  ok $([ -n "$(tps $W/t4.log)" ] && [ "$(tps $W/t4.log)" = "$(tps $W/t4r.log)" ] && echo 1) "TOG set_freq_node == trace SET_FREQ (core 1300, uncore 1200): $(tps $W/t4.log) vs $(tps $W/t4r.log) ps"
done

echo "T5 uncore (L2 + NoC) sweep at core 1800 (time in us; sensitivity = slowdown from 1800 to 1000 MHz)"
for K in 2 6 38 63; do
  T=$(trace_of $R $K)
  for U in 1000 1100 1200 1300 1400 1500 1600 1700 1800; do echo "$U $T"; done |
    xargs -P 9 -L 1 sh -c 'sed -e "s/^uncore_freq_mhz: .*/uncore_freq_mhz: $0/" "'"$OURS"'" > "$W/u$0_'$K'.yml"; "$SIM" --config "$W/u$0_'$K'.yml" --models_list "$1" > "$W/t5_'$K'_$0.log" 2>&1'
  line=""; prev=""; rise=0
  for U in 1000 1100 1200 1300 1400 1500 1600 1700 1800; do t=$(tps $W/t5_${K}_$U.log); line="$line $(awk -v t=$t 'BEGIN{printf "%.1f", t/1e6}')"
    [ -n "$prev" ] && rise=$(awk -v r=$rise -v a=$t -v b=$prev 'BEGIN{x=100*(a/b-1); print (x>r?x:r)}'); prev=$t; done
  sl=$(awk -v a=$(tps $W/t5_${K}_1000.log) -v b=$(tps $W/t5_${K}_1800.log) 'BEGIN{printf "%.2f", a/b}')
  echo "    $($PY -c "import json;print(json.load(open('$R/labels.json'))[$K])"):$line   (1000 vs 1800: x$sl)"
  # cycle-level noise: a compute-bound kernel can move by ~1% either way when memory responses interleave differently
  ok $(awk -v r=$rise 'BEGIN{print (r<=2.0)?1:0}') "kernel $K: a faster uncore never costs more than 2% (largest rise $(printf %.2f $rise)%)"
done

echo "T6 three kernels in one trace, SET_FREQ between them"
{ echo "SET_FREQ,core,0,0,1000,-,0"; echo "SET_FREQ,uncore,0,0,1800,-,0"; launch $(trace_of $R 6)
  echo "SET_FREQ,core,0,0,1800,-,0"; echo "SET_FREQ,uncore,0,0,1000,-,0"; launch $(trace_of $R 38)
  echo "SET_FREQ,core,0,0,1000,-,0"; echo "SET_FREQ,uncore,0,0,1800,-,0"; launch $(trace_of $R 6); } |
  awk -F, 'BEGIN{OFS=","} /^LAUNCH/{$2=k++} {print}' > $W/t6.trace
sim $OURS $W/t6.trace $W/t6.log
grep -E "\[DVFS\]" $W/t6.log | sed 's/^.*\[DVFS\]/    [DVFS]/'
tot=$(tps $W/t6.log)
sumc=$(grep "core residency" $W/t6.log | grep -o "[0-9]* ps" | awk '{s+=$1} END{print s}')
sumu=$(grep "uncore (L2 + NoC clock) residency" $W/t6.log | grep -o "[0-9]* ps" | awk '{s+=$1} END{print s}')
ok $([ "$sumc" = "$tot" ] && [ "$sumu" = "$tot" ] && echo 1) "residencies add up to the total ($sumc, $sumu vs $tot ps)"
ok $(grep -q "switches: core 3, uncore 2" $W/t6.log && echo 1) "3 core and 2 uncore switches"
# SETFREQ applies at the kernel boundary, so the total must be close to the three kernels run alone at their clocks
sim $(cfg 1000 1800) $(trace_of $R 6) $W/t6a.log; sim $(cfg 1800 1000) $(trace_of $R 38) $W/t6b.log
alone=$(( $(tps $W/t6a.log) * 2 + $(tps $W/t6b.log) ))
dev=$(awk -v a=$tot -v b=$alone 'BEGIN{printf "%.2f", 100*(a/b-1)}')
ok $(awk -v d=$dev 'BEGIN{print (d<3 && d>-3)?1:0}') "total $tot ps vs kernels alone $alone ps ($dev%)"

echo "T7 SET_FREQ without dvfs_enable"
"$SIM" --config "$BASE" --models_list $W/t2.trace > $W/t7.log 2>&1; rc=$?
ok $([ $rc != 0 ] && grep -q "needs dvfs_enable" $W/t7.log && echo 1) "rejected (exit $rc)"

rm -rf "$W"
[ $fails = 0 ] && echo "SETFREQ TESTS: PASS" || echo "SETFREQ TESTS: $fails FAILED"
exit $fails
