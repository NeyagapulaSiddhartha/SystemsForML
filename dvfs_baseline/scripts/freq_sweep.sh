#!/usr/bin/env bash
# Re-simulate every kernel trace of a run at the 9 Ascend core frequencies (1000..1800 MHz), uncore fixed.
#
# usage: freq_sweep.sh <run_dir> <timing_config.yml> [parallel_jobs=100]
#
# Reads <run_dir>/log/*.trace (from run_workload.sh, timing mode), writes
#   <run_dir>/order.txt              kernel launch order (sorted trace names = launch order)
#   <run_dir>/sweep/asc_f<F>.yml     config copy with core_freq_mhz: F
#   <run_dir>/sweep/f<F>/<trace>.log TOGSim log per trace and frequency
# and checks that the 1800 MHz rerun reproduces the compile-time cycles exactly (simulator is deterministic).
set -u
[ $# -ge 2 ] || { sed -n 2,11p "$0"; exit 2; }
export RUN=$(realpath "$1"); CFG=$(realpath "$2"); P=${3:-100}
export SIM=${TOGSIM_BIN:-${PYTORCHSIM}/TOGSim/build/bin/Simulator}
FREQS="1000 1100 1200 1300 1400 1500 1600 1700 1800"
cd "$RUN"; ls log/*.trace | sort > order.txt; N=$(wc -l < order.txt); echo "traces: $N"
for F in $FREQS; do mkdir -p sweep/f$F; sed "s/^core_freq_mhz: .*/core_freq_mhz: $F/" "$CFG" > sweep/asc_f$F.yml; done
s=$(date +%s)
for F in $FREQS; do while read -r t; do echo "$F $t"; done < order.txt; done |
  xargs -P "$P" -L 1 sh -c 'b=$(basename "$1" .trace); "$SIM" --config "$RUN/sweep/asc_f$0.yml" --models_list "$RUN/$1" > "$RUN/sweep/f$0/$b.log" 2>&1'
echo "sweep secs $(( $(date +%s) - s ))"
for F in $FREQS; do printf "f%s:%s " "$F" "$(grep -l 'Total execution cycles' sweep/f$F/*.log 2>/dev/null | wc -l)"; done; echo
bad=0
while read -r t; do b=$(basename "$t" .trace)
  x=$(grep "Total execution cycles" "log/$b.log" | awk '{print $NF}'); y=$(grep "Total execution cycles" "sweep/f1800/$b.log" | awk '{print $NF}')
  [ "$x" != "$y" ] && bad=$((bad + 1))
done < order.txt
echo "1800 MHz rerun mismatches vs compile run: $bad/$N   (must be 0)"
