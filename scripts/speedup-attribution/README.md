# Speedup attribution and Roofline scripts

Instrumentation, ablation, Roofline capture, and plotting scripts used to decompose
TurboLily's step-time speedup relative to WaterLily (`58ca859`, PR `#417` fixing the
`v1.12.0` `project_source` regression) and BiotSavartBCs (`1.2.0`).

> **v1 pin:** `Project.toml` pins `WaterLily` to `58ca859` under `[sources]` to match
> the v1 paper reference. Post-v1 runs should drop that override and use exact
> registered releases.

## Contents

- `Project.toml`: GPU benchmarking environment (`TurboLily`, `WaterLily = 58ca859`, `BiotSavartBCs = =1.2.0`, `NVTX`).
- `bench_setup.jl`, `phases.jl`: shared `Re = 3700` sphere configurations, thin NVTX phase wrapper for `WaterLily`/`BiotSavartBCs`, and CUPTI kernel-name phase attribution for unmodified `TurboLily.sim_step!`.
- `develop.jl`: advances each grid size to a shared developed-flow checkpoint.
- `bench.jl`, `momentum_split.jl`: collects median step wall times (`>= 2 s` warmup, checkpoint reset before each repeat), per-phase device timings, host gaps, and `noreg`/`notiled` ablations, along with `metadata.toml` + `Manifest.toml`.
- `run_all.sh`: runs the checkpoint + attribution + momentum-split sweep across two GPUs.
- `stream_bw.jl`, `prof_roofline.jl`, `run_roofline.sh`: empirical streaming-bandwidth microbenchmark and Nsight Compute (`ncu`) Roofline capture.
- `analysis.jl`, `roofline_analysis.jl`: exports CSV tables (default `data/speedup-attribution/`) and SVG figures (default `plots/figures/v1/`, runs with `scripts/analysis`).

## Usage

On a GPU host:

```sh
julia --project=scripts/speedup-attribution -e 'using Pkg; Pkg.instantiate()'
bash scripts/speedup-attribution/run_all.sh 0 1
bash scripts/speedup-attribution/run_roofline.sh 0
```

On any machine (CPU-only plotting/tables):

```sh
julia --project=scripts/analysis -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts/analysis scripts/speedup-attribution/analysis.jl a10 [RUNDIR] [FIGDIR] [TABDIR]
julia --project=scripts/analysis scripts/speedup-attribution/roofline_analysis.jl [RESDIR] [FIGDIR] [TABDIR]
```
