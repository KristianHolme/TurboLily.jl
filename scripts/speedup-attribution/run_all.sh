#!/usr/bin/env bash
# Develop all checkpoints and run all bench.jl variants, then momentum_split.jl. Two queues,
# on GPUs $1 and $2; the reference and TurboLily runs of one case and size always share a GPU.
# Set INCLUDE_NOTILED=1 to also benchmark turbo:notiled (:generic on tiled-capable GPUs).
#   bash scripts/speedup-attribution/run_all.sh 0 1
set -u
cd "$(dirname "$0")"
mkdir -p data/logs
ENV=.

PLAIN="ref:native ref:ph turbo:native turbo:ph turbo:nographs turbo:noreg"
[ "${INCLUDE_NOTILED:-0}" = "1" ] && PLAIN="$PLAIN turbo:notiled"
BIOT="$PLAIN turbo:fullfmm turbo:fullvort"
MOVING="ref:native ref:ph turbo:native turbo:ph"
[ "${INCLUDE_NOTILED:-0}" = "1" ] && MOVING="$MOVING turbo:notiled"

group() { # case n variants
    local case=$1 n=$2; shift 2
    [ -f "data/ckpt/${case}_${n}.jld2" ] ||
        julia --project=$ENV develop.jl "$case" "$n" 3 > "data/logs/develop_${case}_${n}.log" 2>&1
    for iv in "$@"; do
        local impl=${iv%%:*} var=${iv##*:}
        local tag="${case}_${n}_${impl}_${var}"
        [ -f "data/runs/${tag}.jld2" ] && continue
        julia --project=$ENV bench.jl "$case" "$n" "$impl" "$var" > "data/logs/${tag}.log" 2>&1 ||
            echo "FAILED $tag" >> data/logs/failed.txt
    done
}

queue() { # gpu groups...
    export CUDA_VISIBLE_DEVICES=$1; shift
    for g in "$@"; do
        eval "group $g"
    done
}

queue $1 "sphere 512 $PLAIN" "sphere 64 $PLAIN" "sphere 256 $PLAIN" "sphere 128 $PLAIN" \
    "sphere-moving 128 $MOVING" "sphere-moving 256 $MOVING" &
queue $2 "biot 512 $BIOT" "biot 64 $BIOT" "biot 256 $BIOT" "biot 128 $BIOT" \
    "biot-moving 128 $MOVING" "biot-moving 256 $MOVING" &
wait
export CUDA_VISIBLE_DEVICES=$1
julia --project=$ENV momentum_split.jl 256 > data/logs/momentum_split_256.log 2>&1 &
export CUDA_VISIBLE_DEVICES=$2
julia --project=$ENV momentum_split.jl 512 > data/logs/momentum_split_512.log 2>&1 &
wait
echo done
