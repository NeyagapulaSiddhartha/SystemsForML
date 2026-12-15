#!/usr/bin/env bash
# Part A: per-launch profile (cycles at 9 frequencies, SA/VU/DMA activity, Fig. 12 class, measured sensitivity).
#
# usage: profile_run.sh <run_dir> [labels.json]
#   needs <run_dir>/dump (wrapper), <run_dir>/order.txt and <run_dir>/sweep (from freq_sweep.sh)
#   writes <run_dir>/profile.json (input of dvfs_pipeline.py) and prints the table
#   WRAPPER=<path> overrides the auto-detected Inductor wrapper (the dumped .py that contains "def call").
set -u
[ $# -ge 1 ] || { sed -n 2,8p "$0"; exit 2; }
RUN=$(realpath "$1"); LAB=${2:-}
HERE=$(dirname "$(realpath "$0")")/..
W=${WRAPPER:-$(grep -l "def call" $(find "$RUN/dump/.torchinductor" -name "*.py") 2>/dev/null)}
[ "$(echo "$W" | wc -w)" = 1 ] || { echo "found $(echo "$W" | wc -w) wrappers, set WRAPPER=<path>:"; echo "$W"; exit 1; }
SW=""; for F in 1000 1100 1200 1300 1400 1500 1600 1700 1800; do SW="$SW $F=$RUN/sweep/f$F"; done
python3 "$HERE/togsim_profile.py" --wrapper "$W" --order "$RUN/order.txt" --base "$RUN" ${LAB:+--labels "$LAB"} \
  --ref-freq 1800 --sweep $SW --json-out "$RUN/profile.json"
