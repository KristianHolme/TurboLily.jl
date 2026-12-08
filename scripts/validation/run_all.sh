#!/usr/bin/env bash
# Runs every validation case on every code that applies, one after the other on one GPU, then
# the analysis. Usage (repository root, GPU host):
#
#     scripts/validation/run_all.sh GPU [SCALE] [CASE...]
#
# Logs: $TURBOLILY_VALIDATION_DIR (default scripts/validation/runs)/logs/CASE_CODE_sSCALE.log.
# TurboLily runs once per backend (generic and tiled), so both are validated on any GPU.
set -u
gpu=${1:?usage: run_all.sh GPU [SCALE] [CASE...]}
scale=${2:-1}
shift $(( $# >= 2 ? 2 : 1 ))
cases=${*:-cylinder100 tgv1600 sphere100 sphere300 sphere3700}
out=${TURBOLILY_VALIDATION_DIR:-scripts/validation/runs}
mkdir -p "$out/logs"
run() {   # case code [backend]
    local log="$out/logs/$1_$2${3:+_$3}_s$scale.log"
    echo "$(date +%H:%M) start $1 $2 ${3:-} (log $log)"
    CUDA_VISIBLE_DEVICES=$gpu TURBOLILY_BACKEND=${3:-} julia --project=scripts/validation scripts/validation/run.jl "$1" "$2" "$scale" > "$log" 2>&1 \
        && echo "$(date +%H:%M) done  $1 $2 ${3:-}" || echo "$(date +%H:%M) FAILED $1 $2 ${3:-} (see $log)"
}
for c in $cases; do
    run "$c" wl
    run "$c" tl generic
    run "$c" tl tiled
    if [[ $c == sphere* ]]; then
        run "$c" bsbc
        run "$c" tlbiot generic
        run "$c" tlbiot tiled
    fi
done
julia --project=scripts/validation scripts/validation/analyze.jl > "$out/logs/analyze.log" 2>&1 && echo "summary: $out/summary.md"
echo DONE
