# TurboLily

CUDA-only, Float32 rewrite of the WaterLily time step and the BiotSavartBCs projection, behind WaterLily's API (`TurboLily.Simulation`, `TurboLily.BiotSimulation`). See `README.md` for usage and speedups.

## Layout

- `src/`: `flow.jl` (momentum step), `poisson.jl` (multigrid), `biot.jl` (Biot-Savart FMM), `measure.jl`, `util.jl` (reductions, index helpers).
- `test/runtests.jl`: steps every case side by side with WaterLily / BiotSavartBCs on CPU and requires agreement to the solver tolerance, on both backends (`:generic` and `:tiled`, forced on any GPU; `TURBOLILY_TEST_BACKENDS=generic` limits it). Also checks that repeated runs give the same bits (Biot-Savart cases: to a tolerance, its boundary update uses float atomics). Needs a GPU. Helpers and case constructors are in `test/setup.jl`.
- `test/long_tests.jl` (optional, `Pkg.test(test_args=["long"])` or `julia --project test/long_tests.jl`): every comparison case at `tol=1e-5` over more steps; velocity within max(1e-4, 4× a 1e-6-perturbed WaterLily run). Run it after solver changes.
- `test/waterlily_suite.jl`: WaterLily's simulation-level tests (analytic checks) on `TurboLily.Simulation`.
- `test/mutation/`: mutation testing (`run_mutants.jl` applies each bug in `mutants.toml` to a scratch worktree and runs the suite; `report.jl` summarizes). Never point it at a checkout with work in progress. See `TESTING.md`.
- `validation/` (own environment): long runs (cylinder, spheres at Re 100/300/3700, TGV Re=1600) against WaterLily / BiotSavartBCs on the same GPU and published values, with Makie plots. See `validation/README.md`.
- `TESTING.md`: what each test layer shows and cannot show, mutation and validation results, and the test-suite review record.
- `.github/workflows/CI.yml`: dependency resolution only; hosted runners have no GPU.
- `examples/`: usage examples.
- `RESULTS.md`: benchmark tables and their method.

## Kernel lessons (CUDA.jl 6.4, Julia 1.13, RTX 2080 Ti and A10)

- A runtime `Bool` that gates a shared-memory block reduction made the kernel 30× slower. Pass such flags as `Val`.
- `sum` over an `NTuple{Int32}` widens to Int64, so index arithmetic silently becomes 64-bit. Write the linear-index sum out explicitly.
- `ntuple(Val(D)) do …` closures that capture structs, and closures that capture a reassigned (boxed) variable, give allocas, local memory or InvalidIR. Write the code out explicitly.
- Loops over `1:D` with tuple indexing need full unroll loopinfo (`Expr(:loopinfo, (Symbol("llvm.loop.unroll.full"), 1))`); otherwise the tuples go to local memory.
- Branchy general stencil code in a hot kernel raises register use and costs 2.5×. Use a branch-free interior fast path and the general path only at boundaries.
- One thread per cell beat both a z-marching shared-memory kernel and naive temporal blocking of red-black GS: L1 captures the reuse, and occupancy matters more.
- Capture CUDA graphs on a private non-blocking stream in `STREAM_CAPTURE_MODE_RELAXED`, with GC disabled and CUDA.jl's compile lock held (`graphed!` in `poisson.jl`). Then other tasks that use the GPU cannot touch or depend on the capturing stream, and no finalizer or module load is captured.
- GeForce cards have no P2P, so multi-GPU domain decomposition does not pay off.
- Loads that follow a branch on a loaded flag wait for that flag. Load the stencil values before branching on cell flags (`Pre` in `poisson.jl`): 6–13% on the multigrid kernels.
- Above 64 registers a 256-thread kernel drops from 4 to 3 blocks per SM. Runtime `Bool` tuples (periodic flags) inflate registers; as type parameters (`Per`) the code compiles away. A `maxregs` cap instead spills.
- FP64 runs at 1/32 rate on GeForce: a single block summing 73k partials in Float64 took 66 µs. Reduce many partials in two levels (`finish!`).
- `copyto!` from a `CuArray` to an `Array` waits cooperatively (a worker thread wakes the task): 50–200 µs of GPU idle per small read. On the critical path, block in the driver (`hostcopy!`).
- Strided writes to x faces (BC!) are DRAM-sector bound (partial sectors, scattered rows); more threads do not help. Do them in a kernel that already holds those lines.
- Latency-bound per-item work (BDIM shell faces): give each item a group of lanes running the same code with data-dependent offsets, and combine by shuffles in a fixed order, so the result stays bitwise equal. Not for code with local memory (a body's `measure`, ~400 B/thread): more threads in flight thrash the cache (4× slower).
- Multigrid levels of ≤ 2k cells run faster as one single-block kernel with barriers (`k_bottom!`); on 16³ levels one block is slower than separate launches.
- Two red-black half sweeps fused in a z wavefront: the second pair is 15–25% faster than two launches, the first (init) pair is not faster.
- The momentum core executes ~440 FP instructions per cell, 144 of them the `quick` limiter's min/max (RTX 2080 Ti); on an A10 the limiter does not set its time (see the block-shape lesson below). Integer address math runs alongside: Int64 indices (constant offsets folded into the loads) cut it from 140 to 29 instructions and registers from 61 to 45, with no speedup. Computing each face flux once, even only in x by shuffles, was no faster either.
- Block shape sets how often the stencil's halo planes come from L2. With 32×4×2 blocks a ±2-cell stencil reads each z plane three times, and on planes of 65k cells or more (`nx·ny`) the reloads fall out of the 6 MB L2 of an A10 or 2080 Ti: the momentum core takes 0.120 instead of 0.092 ns/cell. `k_momc!` uses 32×1×8 blocks (2.26 → 1.68 ms at 512×192×192 on an A10, bit-identical), the streaming multigrid and projection kernels 32×8×1, both only for boxes with `BIG_PLANE` cells per x-y plane (`kernel_threads`); smaller boxes keep 32×4×2, and so do the Jacobi kernels (`FusedR`). A GH200 (50 MB L2) shows no difference. Block order matters too: blockIdx.x runs fastest, so the slowest block dimension should carry the deep tile. On an A10, replacing `quick` by a 3-operation λ with the same loads left the core at 2.25 ms with the old shape, so there the halo traffic, not the limiter, set the time.
- A block shape has to fit every architecture. `k_bottom!` needs 196 registers per thread on sm_90, so 512 threads failed on a GH200. `launch` checks blocks above `SAFE_THREADS` (256 threads always fit) against `CUDA.maxthreads` and halves `shrinkable` kernels' shape until it fits, otherwise it raises an error; `k_bottom!` uses `fit_threads` the same way. Querying the limit on every launch costs 1–3 % of a small step, so keep it off the 256-thread path.
- Default arguments on a `@cuda` kernel compile via a wrapper stub that can inflate registers and spill to local memory (`k_curl_restrict!` jumped from 56 regs / 0 B local to 72 regs / 200 B local and ran 2.5× slower when called with its 6-arg default stub); pass optional arguments explicitly (e.g. `nothing`).
- Writing `xout` directly into `lv.r` in the fused projection+update kernel (`k_incr_proj*_1c!`) caused a 2.6× store-alias slowdown on Turing (`sm_75`) despite unchanged register count; write `xout` to an unaliased buffer (`lv.z` / `flow.σ`) and swap.
- In `k_momc!`, reducing `quick`'s 8 min/max ops to 3 (`quick_fast`, exact at `u == c` without `10c - 9u` Float32 cancellation) and specializing `Val(corr)` / `Val(same_u)` saves 10–14% in 3D when stores stay immediate (`<= 60` regs on Turing); deferring stores pushed Turing to 71–72 regs and lost occupancy. In 2D (`cylinder`), `k_momc!` is memory-bound so `WaterLily.quick` is slightly faster and avoids a `2e-4` 40-step periodic-y discrepancy.
- Split red/black Float16 level-1 buffers (`ϵb/ϵr`, `rb/rr`, `regb/regr`) make `k_vgs_sp!` coalesced and cut V-cycle bandwidth; shared-memory RBGS `k_bottom_vrb!` saved ~5 µs/V-cycle in microbenchmarks (<0.2% on full steps) and caused a shallow-box test to cross the `tol=2e-3` pressure threshold, so it was not kept.
- In Biot-Savart `k_interact!`, a non-unrolled loop over symmetry images keeps Turing at 80 regs (vs 96 when duplicating per component), `llvm.nvvm.rsqrt.approx.ftz.f` speeds up 3D sums on both A10 and 2080 Ti, and skipping level-2 cells whose 4×4×4 fine stencil is all `isreg` (`irreg2`) avoids recomputing `curl(Lreg∇p) ≡ 0` in `body_ω!`.
- On a GH200 (132 SMs, Nsight Compute, sphere 512×192×192) most kernels reach only 1–2 TB/s of the ~3 TB/s streaming bandwidth: long-scoreboard stalls, and `k_momc!` is issue-bound (73 % issue slots). `k_gs2!` on coarse levels had 1–7 blocks per SM and took 50–70 µs per launch; `usegs2` now requires `GS2_MIN_BLOCKS_PER_SM` (16) blocks per SM: the threshold alone is neutral on A10 and 2080 Ti. A full-grid launch of early-exit blocks costs ~45 µs on a GH200 (`k_fix_r!` now loops in z over ~8 blocks per SM). Both changes: 1.02–1.05× at 18.9M cells and 1.15× at 2.4M on a GH200; 1.00–1.02× and 1.03–1.06× on A10 and 2080 Ti, there from `k_fix_r!`.
- Tried on GH200 without gain: NZ = 2 or 4 cells per thread along z in `k_momc!` with the z-face flux carried in registers (no change on GH200, 35–60 % slower core on an A10, and not bit-identical: ptxas forms FMAs differently); `maxregs` 40 or 48 on `k_resid_src!`, `k_resid_biot!`, `k_incr_proj_cfl_1c!`, `k_incr_dz_sp2!` (within ±2 % noise). Patches in `_research/gh200-opt/`.
- Source-level ncu on a GH200 (`_research/ncu-gh200/REPORT_src.md`, `wavesum.py`) showed the streaming kernels waiting on memory 3–5 times per cell: loads after a test on a loaded flag (the `Pre` hoist did not survive in `k_resid_src!`; its x loads sat inside `if getiD(op, l) != 0`), and loads after stores, which the compiler cannot reorder without alias information. Issuing every independent load before the first flag test and the first store (`resid_val`, `IncrPre`, `UpPre`) made `k_resid_src!`, `k_resid_biot!`, `k_incr_dz_sp2!` and `k_proj_cfl!` 1.19–1.24× faster there (step 1.02–1.04×; 1.01–1.02× on a 2080 Ti). The same in `k_incr_proj*_1c!` raised registers from 64 to 96 and lost 11–22 %, and in `k_prol_dz_sp!` it lost 6 %; those were left as they were.

After every kernel change, run `test/runtests.jl` against the reference codes.

## Workflow and benchmarking

- In `dev/` worktrees where the `fork` remote is HTTPS, push using the SSH URL (`git push git@github.com:KristianHolme/<repo>.git <branch>`).
- Never let two processes append to the same result file on the NFS home (lines get lost); write one file per GPU.
- Run final A/B timings back to back without CPU-heavy reference tests running.
- `papers/speedup-attribution.typ` (git-ignored) compares TurboLily against the latest registered WaterLily and BiotSavartBCs releases (no KernelAbstractions-port work).
