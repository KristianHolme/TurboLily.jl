#!/usr/bin/env bash
# Run the full 60-run multi-seed physical validation ensemble matrix on a single GPU.
# Usage:
#   bash scripts/validation/run_ensembles.sh [GPU] [OUTDIR]
set -euo pipefail
cd "$(dirname "$0")"

GPU="${1:-0}"
OUTDIR="${2:-runs}"
LOGDIR="$OUTDIR/logs"
mkdir -p "$OUTDIR" "$LOGDIR"
export CUDA_VISIBLE_DEVICES="$GPU"

run_case() {
    local case=$1 code=$2 scale=$3 seed=$4 bk=$5
    local tag="${case}_${code}${bk:+_$bk}_s${scale}_seed${seed}"
    [ -f "$OUTDIR/${tag}.jld2" ] && return 0
    if [ -n "$bk" ]; then
        TURBOLILY_BACKEND="$bk" julia --project=. run_ens.jl "$case" "$code" "$scale" "$seed" - "$OUTDIR" > "$LOGDIR/${tag}.log" 2>&1
    else
        julia --project=. run_ens.jl "$case" "$code" "$scale" "$seed" - "$OUTDIR" > "$LOGDIR/${tag}.log" 2>&1
    fi
}

run_sym() {
    local N=$1 code=$2 seed=$3 bk=$4
    local tag="tgv_sym_${code}${bk:+_$bk}_N${N}_seed${seed}"
    [ -f "$OUTDIR/${tag}.jld2" ] && return 0
    if [ -n "$bk" ]; then
        TURBOLILY_BACKEND="$bk" julia --project=. run_tgv_sym.jl "$N" "$code" "$seed" "$OUTDIR" > "$LOGDIR/${tag}.log" 2>&1
    else
        julia --project=. run_tgv_sym.jl "$N" "$code" "$seed" "$OUTDIR" > "$LOGDIR/${tag}.log" 2>&1
    fi
}

# 1. cylinder100 (2D: generic only)
for s in 0 1 2; do
    run_case cylinder100 wl 1 $s ""
    run_case cylinder100 tl 1 $s generic
done
run_case cylinder100 wl 2 0 ""
run_case cylinder100 tl 2 0 generic

# 2. full periodic tgv1600
run_case tgv1600 wl 1 0 ""
run_case tgv1600 wl 1 1 ""
run_case tgv1600 tl 1 0 generic
run_case tgv1600 tl 1 0 tiled
run_case tgv1600 wl 2 0 ""
run_case tgv1600 tl 2 0 generic
run_case tgv1600 tl 2 0 tiled

# 3. steady sphere100
for c in "wl:" "tl:generic" "tl:tiled" "bsbc:" "tlbiot:generic" "tlbiot:tiled"; do
    run_case sphere100 "${c%%:*}" 1 0 "${c##*:}"
done

# 4. periodic sphere300
for s in 0 1 2; do
    run_case sphere300 wl 1 $s ""
    run_case sphere300 tl 1 $s tiled
    run_case sphere300 bsbc 1 $s ""
    run_case sphere300 tlbiot 1 $s tiled
done
run_case sphere300 tl 1 0 generic
run_case sphere300 tlbiot 1 0 generic

# 5. turbulent sphere3700 (free-slip BCs)
for s in 0 1 2 3 4; do
    run_case sphere3700 wl 1 $s ""
    run_case sphere3700 tl 1 $s tiled
done
run_case sphere3700 tl 1 0 generic
run_case sphere3700 tl 1 1 generic

# 6. turbulent sphere3700 (Biot-Savart BCs)
for s in 0 1 2 3 4; do
    run_case sphere3700 bsbc 1 $s ""
    run_case sphere3700 tlbiot 1 $s tiled
done
run_case sphere3700 tlbiot 1 0 generic
run_case sphere3700 tlbiot 1 1 generic
run_case sphere3700 tlbiot 2 0 tiled

# 7. symmetric 1/8 TGV Re=1600
run_sym 64  wl 0 ""
run_sym 64  tl 0 generic
run_sym 64  tl 0 tiled

run_sym 128 wl 0 ""
run_sym 128 wl 1 ""
run_sym 128 tl 0 generic
run_sym 128 tl 0 tiled

run_sym 256 wl 0 ""
run_sym 256 wl 1 ""
run_sym 256 tl 0 generic
run_sym 256 tl 0 tiled
