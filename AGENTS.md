# TurboLily

CUDA-only, Float32 rewrite of the WaterLily time step and the BiotSavartBCs projection, behind WaterLily's API (`TurboLily.Simulation`, `TurboLily.BiotSimulation`). See `README.md` for usage and speedups.

## Layout

- `src/`: `flow.jl` (momentum step), `poisson.jl` (multigrid), `biot.jl` (Biot-Savart FMM), `measure.jl`, `util.jl` (reductions, index helpers), and `src/tiled/` (`tiled.jl`, `mom_tiled.jl`, `poisson_tiled.jl`, `biot_tiled.jl`, `ptx.jl`).
- `test/runtests.jl`: steps every case side by side with WaterLily / BiotSavartBCs on CPU and requires agreement to the solver tolerance, on both backends (`:generic` and `:tiled`, forced on any GPU; `TURBOLILY_TEST_BACKENDS=generic` limits it). Also checks that repeated runs give the same bits (Biot-Savart cases: to a tolerance, its boundary update uses float atomics). Needs a GPU. Helpers and case constructors are in `test/setup.jl`. To run a single test file, use `using TestEnv; TestEnv.activate()`.
- `test/long_tests.jl` (optional, `Pkg.test(test_args=["long"])` or `julia --project test/long_tests.jl`): every comparison case at `tol=1e-5` over more steps; velocity within max(1e-4, 4× a 1e-6-perturbed WaterLily run). Run it after solver changes.
- `test/waterlily_suite.jl`: WaterLily's simulation-level tests (analytic checks) on `TurboLily.Simulation`.
- `test/mutation/`: mutation testing (`run_mutants.jl` applies each bug in `mutants.toml` to a scratch worktree and runs the suite; `report.jl` summarizes). Never point it at a checkout with work in progress. See `TESTING.md`.
- `scripts/`: public benchmark, validation, and analysis scripts (`scripts/common.jl` for provenance and timing; `scripts/benchmarks/` for end-to-end suite and V-cycle scaling; `scripts/validation/` for single-run validation, multi-seed ensembles, and symmetric TGV; `scripts/speedup-attribution/` for phase attribution and Roofline capture; `scripts/analysis/` for CPU-only plotting).
- `data/`: generated CSV/text summaries, `metadata.toml`, `Manifest.toml`, and reference curves (`data/benchmarks/`, `data/validation/`, `data/speedup-attribution/`); raw `.jld2`/`.nsys-rep`/`.ncu-rep` files are git-ignored.
- `plots/`: generated figures (`plots/figures/v1/` for v1 paper figures, `plots/validation/` for validation diagnostics; git-ignored).
- `papers/`: technical reports (`speedup-attribution.{typ,pdf}`, `validation.{typ,pdf}`; PDFs in Git LFS). `papers/` cites only `scripts/` and `data/`, never `_research/`.
- `TESTING.md`: what each test layer shows and cannot show, mutation and validation results, and the test-suite review record.
- `.github/workflows/CI.yml`: dependency resolution only; hosted runners have no GPU.
- `examples/`: usage examples.
- `RESULTS.md`: benchmark tables and their method.

## Kernel lessons

Before changing CUDA kernels, block shapes, or PTX hints, read `KERNEL_LESSONS.md`.

After every kernel change, run `test/runtests.jl` against the reference codes.

## Workflow and benchmarking

- Commit and push to `origin/main` after each meaningful piece of work (after tests pass for code changes); ask before adding or updating large/binary files (datasets, figures, PDFs, LFS objects).
- In `dev/` worktrees where the `fork` remote is HTTPS, push using the SSH URL (`git push git@github.com:KristianHolme/<repo>.git <branch>`).
- Never let two processes append to the same result file on the NFS home (lines get lost); write one file per GPU.
- Run final A/B timings back to back on the same GPU unit, using `>= 2 s` warm-up, checkpoint reset before every repeat, and `median` across repeats.
- For v1, `scripts/{benchmarks,speedup-attribution,validation}/Project.toml` pin `WaterLily` to `58ca859` (PR `#417` fixing the `v1.12.0` `project_source` regression) and `BiotSavartBCs` to `=1.2.0` via `[sources]`/`[compat]`. Future versions drop the `[sources]` override and use exact registered releases.
- Benchmarks and profilers call unmodified `TurboLily.sim_step!`; do not duplicate `src/` internals in benchmark or attribution scripts (only `WaterLily`/`BiotSavartBCs` uses a thin NVTX wrapper for phase disambiguation).
- Record benchmark and validation summaries in `data/<suite>/` alongside `metadata.toml` (exact commits, dirty flag, GPU, Julia/CUDA versions) and the full `Manifest.toml`; write generated figures under `plots/` (`plots/figures/v1/` for v1 paper figures).
- Naming: WaterLily and TurboLily are solvers; Free-slip and Biot-Savart (BSBC) are boundary conditions.
