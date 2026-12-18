#!/usr/bin/env bash
# Collect empirical streaming bandwidth and Nsight Compute Roofline counters at 512x256x256.
# Requires developed checkpoints in CKPTDIR (created by develop.jl / run_all.sh).
# Usage:
#   bash scripts/speedup-attribution/run_roofline.sh [GPU] [OUTDIR] [CKPTDIR]
set -euo pipefail
cd "$(dirname "$0")"

GPU="${1:-0}"
OUTDIR="${2:-data/roofline}"
CKPTDIR="${3:-data/ckpt}"
NCU_CLOCK_CONTROL="${NCU_CLOCK_CONTROL:-base}"
mkdir -p "$OUTDIR"
export CUDA_VISIBLE_DEVICES="$GPU"

NCU="${NCU:-$(command -v ncu || true)}"
[ -n "$NCU" ] || { echo "error: ncu not found in PATH" >&2; exit 1; }

julia --project=. stream_bw.jl > "$OUTDIR/stream_bw.txt"

SECS="--section SpeedOfLight --section SpeedOfLight_HierarchicalSingleRooflineChart --section SpeedOfLight_HierarchicalHalfRooflineChart --section SpeedOfLight_HierarchicalDoubleRooflineChart"
METRICS="lts__t_sector_hit_rate.pct,l1tex__t_sector_hit_rate.pct,launch__registers_per_thread,launch__block_size,launch__grid_size,sm__warps_active.avg.pct_of_peak_sustained_active,sm__issue_active.avg.pct_of_peak_sustained_elapsed"

for spec in \
    "sphere_turbo_tiled:sphere:turbo:tiled" \
    "sphere_turbo_generic:sphere:turbo:generic" \
    "sphere_ref_auto:sphere:ref:auto" \
    "biot_turbo_tiled:biot:turbo:tiled" \
    "biot_turbo_generic:biot:turbo:generic" \
    "biot_ref_auto:biot:ref:auto"
do
    IFS=: read -r tag case impl bk <<< "$spec"
    "$NCU" --profile-from-start off --clock-control "$NCU_CLOCK_CONTROL" --graph-profiling node \
        $SECS --metrics "$METRICS" -f -o "$OUTDIR/ncu_${tag}" \
        julia --project=. prof_roofline.jl "$case" "$impl" "$bk" "$CKPTDIR" "$OUTDIR" \
        > "$OUTDIR/ncu_${tag}.log" 2>&1
    "$NCU" --import "$OUTDIR/ncu_${tag}.ncu-rep" --csv --page raw \
        > "$OUTDIR/ncu_${tag}_raw.csv" 2>&1
done
