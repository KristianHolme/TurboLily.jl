# Benchmarks

Public step-time and V-cycle scaling benchmarks comparing `TurboLily` against
`WaterLily` (`58ca859`, PR `#417` fixing the `v1.12.0` `project_source` regression)
and `BiotSavartBCs` (`1.2.0`).

> **v1 pin:** `Project.toml` pins `WaterLily` to `58ca859` under `[sources]` to match
> the v1 paper reference. Post-v1 benchmarks should drop that override and use exact
> registered releases.

## Scripts

- `suite.jl`: Runs `WaterLily-Benchmarks` 3D cases (from `TURBOLILY_BENCH_DIR` or
  `dev/eco/bench-gpu`, with a built-in fallback when `--standalone` is set) or custom
  `case:p` targets using unmodified `sim_step!`. Warms up `>= 50` steps and `>= 2.0 s`,
  resets to the checkpoint before every repeat, and records `median_ms`, `min_ms`, `std_ms`.
- `vcycles.jl`: Measures default (`tol=2e-3`) and forced (`tol=0`, `itmx = 1, 2, 4, 8`)
  multigrid V-cycle scaling on the `Re = 3700` sphere (`sphere` and `biot`).

## Usage

On a GPU host:

```sh
julia --project=scripts/benchmarks -e 'using Pkg; Pkg.instantiate()'
CUDA_VISIBLE_DEVICES=3 julia --project=scripts/benchmarks scripts/benchmarks/suite.jl --impl ref
CUDA_VISIBLE_DEVICES=3 julia --project=scripts/benchmarks scripts/benchmarks/suite.jl --impl turbo
CUDA_VISIBLE_DEVICES=3 julia --project=scripts/benchmarks scripts/benchmarks/vcycles.jl
```

Outputs are written to `data/benchmarks/` as CSV tables alongside `*_metadata.toml`
and `Manifest.toml`.
