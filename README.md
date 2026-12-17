# TurboLily

CUDA rewrite of the [WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl) time step and of the
[BiotSavartBCs.jl](https://github.com/WaterLily-jl/BiotSavartBCs.jl) pressure solver, behind
WaterLily's API. The constructors take the arguments of `WaterLily.Simulation` and
`BiotSavartBCs.BiotSimulation` and return a `WaterLily.Simulation`.

```julia
using WaterLily, TurboLily, StaticArrays

body = AutoBody((x,t)->√sum(abs2, x .- SA[64f0,64f0,64f0]) - 32f0)
sim  = TurboLily.Simulation((256,128,128), (1,0,0), 64; ν=64/3700, body)        # WaterLily
bsim = TurboLily.BiotSimulation((256,128,128), (1,0,0), 64; ν=64/3700, body)    # Biot-Savart BCs
sim_step!(bsim, 10; remeasure=false)
```

```julia
using Pkg; Pkg.add(url="https://github.com/KristianHolme/TurboLily.jl")
```

Requires WaterLily 1.12 and BiotSavartBCs 1.2. Tested with Julia 1.13, CUDA.jl 6.6 and
KernelAbstractions 0.10 on RTX 2080 Ti and A10. Benchmarked on GH200, A100 and A10 (RTX 3090 and P100 were only in earlier benchmarks).

## Limitations

- `T=Float32` and `mem=CuArray` only. One GPU per simulation.
- Grid size: kernels use 32-bit indices, so D·cells (with ghosts) ≤ 2³¹−1: about 715M cells in 3D.
  2048×576×576 (680M cells, 82 GiB) runs on a GH200.
- `flow.u`, `flow.u⁰`, `flow.f`, `flow.p`, `flow.σ` are swapped, not copied: read `sim.flow.u` and `sim.flow.p` afresh after a step.
- `BiotSimulation`: no `fmm=false`, no periodic directions, at least two Biot-Savart levels.
- No automatic differentiation (`ForwardDiff.Dual` element types are rejected).
- The pressure solver has its own layout: `pois.levels[1].r`, `.iD` and `residual!` do not exist.
- Tangential ghost values of `flow.u` can differ from WaterLily's (neither code reads them).

Other packages (bodies that hold arrays must be built with `mem=CuArray`):

| package | status |
|---|---|
| [ParametricBodies.jl](https://github.com/WaterLily-jl/ParametricBodies.jl) `ParametricBody`, `HashedBody` | agrees with WaterLily to rounding (2D, static and moving) |
| [WaterLilyMeshBodies.jl](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl) `MeshBody` | agrees with WaterLily on the GPU to rounding (3D) |
| [Pathlines.jl](https://github.com/WaterLily-jl/Pathlines.jl) | not tested |
| [WaterLilyNarrowBand.jl](https://github.com/WaterLily-jl/WaterLilyNarrowBand.jl) | not supported (`measure!` already updates only the cells near the body) |
| [InterfaceAdvection.jl](https://github.com/WaterLily-jl/InterfaceAdvection.jl), [LilyPad.jl](https://github.com/WaterLily-jl/LilyPad.jl) | not applicable: own flow or simulation type |

`symmetry=(-2,-3)` works as in BiotSavartBCs: the Biot-Savart sum includes the images across every
subset of the planes. Two planes cost 28 % more FMM time, 3 % of a step.

## Speed

GPU cases of [WaterLily-Benchmarks](https://github.com/WaterLily-jl/WaterLily-Benchmarks), ms per
step. All sizes and the method: [`RESULTS.md`](RESULTS.md).

Current (`a6895d2`), largest standard size per case on GH200 96 GB and A100 80 GB SXM4. Reference: WaterLily `main` (`58ca859`) and BiotSavartBCs `1.2.0` (`TURBOLILY_BACKEND=auto`, Float32, Julia 1.13.4, CUDA.jl 6.6.0; TurboLily measured 2026-12-07, the reference 2026-12-05 — pairing and dates in [`RESULTS.md`](RESULTS.md)):

| case | grid | cells | GH200 ref | GH200 TurboLily | GH200 speedup | A100 SXM4 ref | A100 SXM4 TurboLily | A100 speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| tgv | 256³ | 16.8M | 18.4 | 2.8 | 6.5× | 28.3 | 5.2 | 5.5× |
| tgv-periodic | 128³ | 2.1M | 4.5 | 0.6 | 7.3× | 6.6 | 1.1 | 6.0× |
| sphere | 512×192×192 | 18.9M | 20.3 | 3.0 | 6.7× | 31.5 | 5.4 | 5.9× |
| sphere-biotsavart | 256×96×96 | 2.4M | 6.0 | 1.1 | 5.4× | 8.7 | 2.0 | 4.5× |
| cylinder (moving) | 288×192×64 | 3.5M | 7.1 | 1.5 | 4.6× | 10.1 | 2.4 | 4.2× |
| donut | 128×64×64 | 524k | 2.1 | 0.4 | 5.3× | 3.2 | 0.7 | 4.5× |
| jelly-biotsavart (moving) | 128×128×512 | 8.4M | 18.6 | 4.6 | 4.1× | 29.0 | 7.5 | 3.9× |

Over all 17 standard case sizes and refined larger grids (`a6895d2`, against WaterLily `main` `58ca859` / BiotSavartBCs `1.2.0`):

| GPU | backend (`:auto`) | 17-case speedup | geometric mean | refined grids | refined geometric mean |
|---|---|---:|---:|---:|---:|
| GH200 96 GB | `:tiled` | 3.24–9.33× | 5.35× | 13 (4.2M–509.6M) | 6.29× |
| A100 80 GB PCIe | `:tiled` | 3.21–10.00× | 5.06× | 11 (4.2M–151.0M) | 5.49× |
| A100 80 GB SXM4 | `:tiled` | 3.04–8.08× | 4.53× | 11 (4.2M–151.0M) | 5.54× |
| A10 (23 GB) | `:generic` | 3.23–7.34× | 4.81× | 7 (4.2M–67.1M) | 4.84× |

`:auto` selects the tiled backend (2.6) on `sm_80` and `sm_90+` (6-case `tiled` / `generic` geometric mean 1.32× on GH200, 1.28× on A100 PCIe, 1.28× on A100 SXM4; full 17-standard / refined ratios in [`RESULTS.md`](RESULTS.md)) and keeps `sm_86` on `:generic` (0.99× on 6 cases, 1.01× across all 17 standard cases).

Sphere at Re=3700 on a GH200 (`a6895d2`, developed-flow checkpoints scaled 1×–4×; memory is the Biot-Savart run):

| grid | cells | WaterLily [ms] | TurboLily [ms] | speedup | BiotSavartBCs [ms] | TurboLily [ms] | speedup | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512×192×192 | 18.9M | 20.3 | 3.0 | 6.7× | 24.4 | 3.7 | 6.5× | 2.4 |
| 768×288×288 | 63.7M | 62.5 | 9.5 | 6.6× | 73.1 | 11.0 | 6.6× | 7.9 |
| 1024×384×384 | 151.0M | 147.1 | 21.9 | 6.7× | 162.7 | 25.0 | 6.5× | 18.6 |
| 1536×576×576 | 509.6M | 495.2 | 73.7 | 6.7× | — | — | — | 61.5 |

## Validation

`test/runtests.jl` steps each configuration beside WaterLily or BiotSavartBCs (on the CPU) and
requires agreement to the solver tolerance (2e-3–5e-3 in velocity at the default `tol=2e-3`;
max(1e-4, 4× perturbed) at `tol=1e-5` in the tight-tolerance tests and optional long tests, with a
3e-4 floor on `"2D periodic y"`, see Tests): 2D and 3D, `exitBC`, periodic
directions, `uBC(i,x,t)`, `g`, `λ=cds`, moving and deforming bodies, `udf`, thin grids,
`setproperties`, `nonbiotfaces`, `symmetry`. `test/waterlily_suite.jl` runs WaterLily's own test
files on `TurboLily.Simulation`.

- Velocity is compared on the interior and the boundary-normal faces; pressure on cells with no
  closed face (cells cut by the body are ill-conditioned, and two reference runs differ there too).
- Runs are 3–10 steps (6–40 steps in the long tests): no check of grid or time-step convergence.
- A separate test recomputes the final Poisson residual `z − Ax` with WaterLily.

Sphere at Re=3700 (48 cells per diameter), 192×96×96, t = 0…100, statistics for t>20. In this legacy
RTX 2080 Ti run, `"+1e-6"` adds an unseeded Gaussian `1e-6 * CUDA.randn` perturbation over all cells
(including ghosts) and `C_d` is pressure-only (WaterLily 1.11.1, BiotSavartBCs 1.1.0):

| | wall time | steps | mean C_d | std C_d |
|---|---:|---:|---:|---:|
| WaterLily | 153 s | 11857 | 0.6304 | 0.0038 |
| WaterLily + 1e-6 | 156 s | 11760 | 0.6296 | 0.0037 |
| TurboLily.Simulation | 53 s | 11816 | 0.6301 | 0.0041 |
| TurboLily.Simulation + 1e-6 | 44 s | 11882 | 0.6309 | 0.0043 |
| BiotSavartBCs | 180 s | 9347 | 0.3567 | 0.0072 |
| BiotSavartBCs + 1e-6 | 172 s | 9490 | 0.3575 | 0.0052 |
| TurboLily.BiotSimulation | 53 s | 9507 | 0.3577 | 0.0044 |
| TurboLily.BiotSimulation + 1e-6 | 60 s | 9452 | 0.3591 | 0.0053 |
| TurboLily.Simulation (`9490874`) | 34 s | 11748 | 0.6293 | 0.0032 |
| TurboLily.BiotSimulation (`9490874`) | 37 s | 9607 | 0.3600 | 0.0075 |

## What changed relative to the reference

The discretisation, stopping criteria and FMℓM sum are unchanged: QUICK/CDS, BDIM,
predictor-corrector, and adaptive ω. The multigrid smoother (`vrb_iter!`) uses a split-precision
cycle: a black-only RBGS half-sweep pre-smoother initialized from `r·iD`, 2.5 post-smoothing sweeps
(5 half-sweeps) at level 1 on `TPoisson`, 2 post-smoothing sweeps (4 half-sweeps) on `TBiotPoisson`
and intermediate coarse levels, and WaterLily's Jacobi+RBGS inside `k_bottom!` (≤ 2048 cells; see
2.3, 3.3). With Biot-Savart BCs, both TurboLily and
BiotSavartBCs 1.1+ keep pressure cumulative, recompute vorticity of `u − μ₀∇p` lazily only in
the body box, and re-sum the FMM only for targets that see that box. Changes relative to the
reference are grouped as:

1. algorithmic: work that cannot change the result is skipped;
2. computational: the same arithmetic, faster;
3. places where results are not identical.

"WL" is WaterLily 1.12.0, "BSBC" BiotSavartBCs 1.2.0, N the number of cells, a "pass" one sweep
over a full-grid array. Measurements: sphere at Re=3700 on one A10 (`a6895d2`, CUDA.jl 6.6.0), per step
at 4.2M cells (33.6M cells in parentheses).

Share of the time saved:

| | from 4.2M cells up | at 66k cells |
|---|---|---|
| kernel efficiency (group 2) | 79–93 % | 31 % (WaterLily BCs), 65 % (Biot-Savart BCs) |
| algorithmic changes (group 1) | 6–7 % (WaterLily BCs), 7–10 % (Biot-Savart BCs), 13–16 % (moving body) | 3 % (WaterLily BCs), 4–18 % (Biot-Savart BCs) |
| host gaps (launches, syncs, CUDA graphs) | 0.6–5 % | 67 % (WaterLily BCs), 32 % (Biot-Savart BCs) |

Largest single changes (each measured where it applies, so not additive):

| change | section | saved | applies to simulations with |
|---|---|---|---|
| fused momentum step | 2.1 | 7.8 ms (59 ms) per step | any BCs |
| FMM kernel | 2.4 | 4.7 ms (15 ms) per step | Biot-Savart BCs |
| multigrid kernels (`mg_cycle` fusion) | 2.3 | 2.1 ms (20 ms) per step (§2.2 adds 2.2 ms / 21 ms) | any BCs |
| residual source kernel | 2.3 | 1.5–1.9 ms (12–17 ms) per step | any BCs |
| `measure!` only in the body band | 1.5 | 1.8–2.2 ms per step | a moving body (any BCs) |
| level-1 vorticity only where the FMM reads it | 1.1 | 0.69 ms (4.6 ms) per step | Biot-Savart BCs |
| residual fusion and early-exit mean correction | 1.4, 2.3 | 0.65 ms (5.0 ms) per step | any BCs |
| boundary-only norms and flux fix | 1.2 | 0.37 ms (2.0 ms) per step | Biot-Savart BCs |
| pressure solved in physical units | 1.3 | 0.33 ms (2.6 ms) per step | any BCs |

### 1. Algorithmic changes

Each relies on a property of the discrete operators, listed so that a change to them shows what
it breaks.

**1.1 Vorticity skipped where unused or zero (Biot-Savart BCs).**
- BSBC: `fill_ω!` zeroes and writes the curl in every cell, then restricts it level by level.
- TurboLily: `fill_ω!` launches `k_curl_slabs!` over the boundary slabs and `body_ω!` uses
  `k_curl_layer!` over the clipped body box, writing the level-1 curl only within 6 (3D) or
  10 (2D) cells of a domain face, while `k_curl_restrict!` sums level 2 directly from the curl
  of `u`. In `body_ω!`, level-2 cells whose 4×4×4 fine stencil is all regular (`irreg2`) are
  skipped.
- Relies on: level-1 targets read sources at most 3 (3D) or 7 (2D) cells from the face (if `close`
  or the level-1 source range changes, `layer_width` must follow), and `curl(L_reg ∇p) ≡ 0`.
- Saves: 0.69 ms (4.6 ms).

**1.2 Residual norms and flux fix from the boundary cells (Biot-Savart BCs).**
- BSBC: after each Biot update, `sum(r)`, L₁ and L∞ over the whole grid (3 reductions, 2 syncs).
- TurboLily: a Biot update changes r only in the cells B next to the boundary, so
  Σ|r| = Σ|r|(multigrid) − Σ_B|r_old| + Σ_B|r_new| and max|r| = max(non-B, B). Σr is the net
  change of the boundary flux, summed by the boundary kernel.
- Relies on: Σ(Aϵ) = 0, which needs L = 0 on non-periodic domain faces.
- Saves: 0.37 ms (2.0 ms).

**1.3 Pressure in physical units (any BCs).**
- WL: `b.x .*= Δt`, solve, `b.x ./= Δt` (2 passes).
- TurboLily: solves `A p = z/Δt` with tolerances divided by Δt.
- Saves: 0.33 ms (2.6 ms).

**1.4 Early-exit residual mean shift and cached solved-row count (any BCs).**
- WL: computes `sum(r)`, unconditionally subtracts the mean `r −= mean`, then computes L₁ and L∞
  over the grid; the solved-row count is computed each solve.
- TurboLily: keeps the solved-row count `nsd` on the device across solves (updated only on
  `update!`), and `k_fix_r!` skips the grid sweep and norm recomputation when `|mean| ≤ 2eps/Δt`
  since `k_resid_src!` already populated `SLOT_R0` (see 2.3 for the fused residual and norms).
- Saves (together with residual fusion): 0.65 ms (5.0 ms).

**1.5 `measure!` rewrites only the body band and dirty boxes (any BCs).**
- WL: resets V, μ₀, μ₁ everywhere, evaluates the sdf everywhere (falling back to `measure` with
  ForwardDiff for `SetBody`, which has no `sdf` method), measures the band, and zeroes all
  boundary faces; `update!` recomputes the multigrid coefficients with several kernels per level.
- TurboLily: `k_measure!` evaluates a pure SDF (`fast_sdf`, recursing through `SetBody` with
  inlined `sdf`/`map` so no ForwardDiff or local memory enters the full-grid pass) and lists near
  cells for `k_measure_near!` (which refines `SetBody` distances on the near list to match WL). A
  byte per cell records whether the cell was in the band and on which side of the body, and only
  cells that left the band or changed side are reset. The same pass builds the BDIM face lists
  (1.6, 2.1) and tracks changed-cell and transition bounding boxes (`DirtyBox`), so `vecBC0!` only
  touches boundary slices intersecting the dirty box, and `update!(::TPoisson)` and
  `body_box!(::TBiotPoisson)` skip untouched regions and redundant host syncs.
- Saves: 1.8 ms (WaterLily BCs) / 2.2 ms (Biot-Savart BCs) per step at 4.2M cells for a body
  remeasured every step.

**1.6 Face-list BDIM (any BCs).**
- WL: applies `BDIM!` across all cells.
- TurboLily: runs BDIM only on two face lists built by `measure!` (μ₀ ≠ 1 with μ₁ = 0, and
  μ₁ ≠ 0); elsewhere BDIM is the identity and is skipped.

**1.7 Dead-cell skips in RBGS pre-smoothing and restriction (any BCs).**
- In `vrb_iter!` (see 3.3), `k_pre_rb16_sp!` and `k_pre_rb32!` evaluate only black cells from
  implicit `ϵ = r·iD` because red cells are never read before restriction or post-smoothing, and
  `k_restrict_rb_sp!` / `k_restrict_rb_sp_tiled!` (level 1) and `k_restrict_rb!` /
  `k_restrict_rb_coarse_tiled!` (coarse levels) skip black cells where the post-sweep residual
  `r₁ ≡ 0`.

### 2. Computational changes

**2.1 Momentum step.** 8.7 → 0.95 ms (67 → 7.8 ms), 41–50 % of the time saved.
- WL: 21 launches in 3D, fluxes stored to `σ` and read back, separate passes for `u⁰ .= u`,
  `fill!`, `accelerate!` and two for `BDIM!`.
- One kernel per phase: each thread computes the fluxes through its 2·D faces for all components,
  the acceleration and `u⁰ + Δt·r`. A face flux is computed by both neighbours, not stored.
- In 3D with `quick`, `quick_fast` uses 3 min/max operations via `@fastmath` instead of 8 (while
  `Val(corr)`/`Val(same_u)` specialization drove the original speedup; isolated ablations of
  `quick_fast` alone measure `-0.1%` to `+0.6%` on `sim_step!` across GPUs). The upwind stencil is
  selected before `λ`, with both far values loaded before the selection.
- The core kernel covers the full x range with a branch-free boundary flux; periodic flags and
  strides are type parameters (64 registers). The y and z boundary layers are one thin kernel.
- The BDIM face lists (1.6) run in dedicated kernels (`k_band!` and `k_shell!`, using 8 lanes per
  face combined by warp shuffles for `μ₁ ≠ 0`).
- `u⁰ ← u` and the corrector output are pointer swaps.
- On an A10, the time is set by the traffic of the ±2-cell stencil rather than the QUICK limiter:
  at 512×192×192 the kernel moves its nine passes at 84 % of copy bandwidth (1.68 ms).

**2.2 Compressed Poisson stencil.** Saves 2.2 ms (21 ms).
- WL reads L (D values), D and iD in every cell of every operator.
- A byte per cell flags cells where L equals the level's fluid value on all faces; there nothing
  is loaded (6–7 → 2–3 values per cell). A second bit flags cells whose neighbours are flagged
  too. Stencil values are loaded before branching on the flag.

**2.3 Multigrid kernels.** One V-cycle body (`vrb_body!` only, with outer increment/norms folded into
`correct` via `spec1c`) took 2.67 → 0.64 ms (22.3 → 4.1 ms), while incremental multi-cycle
`vrb_iter!` takes 0.86 ms (5.63 ms) with the split-precision cycle (see 3.3 for numerical
differences):
- Level-1 split red/black Float16 buffers (`ϵb/ϵr`, `rb/rr`) alias `levels[1].ϵ` (zero extra
  GPU memory) for coalesced unit-stride sweeps paired along x, with split regular flags
  (`regb/regr`) in a 1 B/cell `UInt8` buffer (`reg_rb`).
- `k_resid_src!` and `k_resid_biot!` evaluate `div(u)` directly (never storing `z`) and reduce the
  residual sum and norms in the same pass, feeding `k_fix_r!` (1.4).
- In 3D after three consecutive 1-cycle solves, a speculative pass fuses the outer update,
  residual norms, and velocity projection (`k_incr_proj_1c!` / `k_incr_proj_cfl_1c!` on `:generic`,
  `k_incr_proj_tiled!` with a separate `cfl_tiled!` on `:tiled`).
- Coarse levels of ≤ 2048 cells run in one single-block kernel (`k_bottom!`); `ω` and the Float16
  scale are updated on the device; the full V-cycle is captured in a cached CUDA graph (26–28 % of
  the step at 66k cells).

**2.4 Biot-Savart kernels.** The FMM kernel saves 4.7 ms (15 ms). Per update at 4.2M (33.6M) cells,
vorticity takes 0.06 ms (0.24 ms) vs 0.08 ms (0.40 ms) in BSBC, and a later FMM update takes
0.07 ms (0.22 ms) vs 0.69 ms (1.27 ms) in BSBC:
- Each source x-line is split around the near-field hole (no exclusion test, same summation
  order), the target component is a compile-time constant in 2D (`boxsum`), and 3D `:generic`
  uses `rsqrt_approx` for 1/r³ (2D uses `inv(r²)`, 3D `:tiled` uses precomputed `Wa`/`Wb`
  tables).
- On coarse levels up to 16 threads share one target.
- The boundary kernel (`k_biotbc2!`) also updates the adjacent residual and sums the flux change,
  from precomputed adjacent-cell indices.
- `k_resid_biot!` fuses residual evaluation and norms, `k_proj_cfl!` fuses the CFL reduction into
  the corrector projection, and 3D curl restriction shares face differences (`dsum2`).

**2.5 General.**
- Reductions: per-block partial sums, reduced in Float64 in two levels (Float64 runs at 1/32
  rate on GeForce). One host copy per reduction, after a sync that blocks in the driver
  (CUDA.jl's default wait idles the GPU 50–200 µs).
- The corrector projection also computes the CFL; on `TPoisson`, residual and projection kernels
  write the x faces of the domain BCs. `TFlow` caches static-size `sgrid` and boundary slabs to
  avoid per-step dispatch.
- Block shapes: with 32×4×2 blocks a ±2-cell stencil reads each z plane three times, and planes of
  65k cells or more fall out of a 6 MB L2. From 40,000 cells per x-y plane the momentum core uses
  32×1×8 and the streaming multigrid and projection kernels 32×8×1 (512×192×192: 21.1 → 20.0 ms
  on an A10, same results). A GH200 (50 MB L2) shows no difference.
- Blocks above 256 threads are checked against the kernel's register limit (`fit_threads`) and
  halved to fit.
- Index arithmetic is Int32 (`sum` over Int32 widens). KernelAbstractions' Int64 index divisions
  cost WaterLily's streaming kernels a third of the bandwidth at 18.9M cells.
- Loops over dimensions are fully unrolled; face kernels run threads in the plane; the BDIM lists
  are built with warp-aggregated atomics.

**2.6 Tiled backend (`sm_80`, `sm_90+`).** Selected automatically by `TURBOLILY_BACKEND=auto` on `sm_80` and `sm_90+` (overrideable with `tiled` or `generic`), while `sm_86` and older GPUs keep `:generic`:
- Momentum (`src/tiled/mom_tiled.jl`): `(32, 8)` z-marching shared-memory tile (`k_momc_tiled!`) keeps a 3-plane velocity ring in registers, shifts x-fluxes via warp shuffle, and handles x-boundary fluxes in-core without separate x-slab launches.
- Multigrid & projection (`src/tiled/poisson_tiled.jl`): vectorized `Float16x2` (`k_prol_dz_sp2x_tiled!`, `k_vgs_sp2x_tiled!`) and `Float16x4` (`k_vgs_sp4x_tiled!` on `nx_half >= 128` for `sm_90+`) level-1 sweeps, x-paired coarse Float32 kernels (`k_restrict_rb_coarse_tiled!`, `k_vgs_s_tiled!`, `k_vprol_red_tiled!`, `k_vblk_coarse_tiled!`), non-deforming z-ring `k_resid_biot_zring_tiled!`, and `k_proj_cfl_tiled!` on `sm_90+`.
- Biot-Savart & CUDA graphs (`src/tiled/biot_tiled.jl`): precomputed translation-invariant FMM weight tables (`Wa`/`Wb`) and unified SMEM target-quad FMM (`k_interact_all_faces!` plus `k_interact_images!` for symmetry planes), 1-z-plane curl restriction (`k_curl_restrict_u_tiled!`, `k_curl_restrict_uc_tiled!`), speculative 1-cycle Biot-Savart update+projection (`biot_1c_spec!`), and unified half-step CUDA graphs capturing momentum, projection, and multigrid from a device scalar parameter buffer.
- Memory hints & PDL (`src/tiled/ptx.jl`): `sm_80+` PTX cache-policy loads/stores (`gload`/`gstore!`) and `sm_90+` programmatic dependent launch (`pdl_wait`/`pdl_launch_dependents`).

### 3. Where results differ from the reference

**3.1 Rounding.** Block-wise reductions, `rsqrt_approx`, 3D `quick_fast` (`@fastmath`), the FMM
summation order, and physical-unit scaling (1.3) change the order of operations. 3D flows amplify
this as they amplify a 1e-6 perturbation of the reference (see Validation).
- Pressure in cells cut by the body can differ by up to 0.1, as between two reference runs;
  cells with all faces open agree to 1e-5.
- With Biot-Savart BCs the pressure can differ by a uniform constant of about 1e-3.
- Σr drifts in Float32 (1.2 assumes it stays zero): about 1e-9 in the flux fix.

**3.2 Periodic smoother.** WL fills the periodic ghosts once per `GaussSeidelRB!`, so sweeps 2–4
read stale values. TurboLily wraps the neighbour index in every half sweep, except on levels with
an odd periodic length (the two cells across the wrap have the same colour), which use WL's
method. Results then agree to the solver tolerance (against WaterLily 1.10):

| case | steps | max \|Δu\|, default tol | max \|Δu\|, tol=1e-6 | V-cycles per solve at tol=1e-6, WL / TurboLily |
|---|---|---|---|---|
| Taylor-Green vortex 32³, fully periodic | 10 | 1.9e-3 | 1.5e-5 | 5.3 / 4.3 |
| sphere 64×32×32, periodic in z, `exitBC` | 5 | 2.3e-4 | 3.8e-5 | 5.2 / 4.7 |

**3.3 Split-precision RBGS multigrid (`vrb_iter!`).** On levels above `k_bottom!` (levels ≤ 2048
cells keep WaterLily's Jacobi+RBGS), `vrb_iter!` replaces WaterLily's Jacobi pre-smoother with 1
black-only RBGS half-sweep initialized from `r·iD`, uses 5 post half-sweeps (2.5 sweeps) at level 1
on `TPoisson` (so cut-cell geometries stay single-cycle at default tolerance) and 4 half-sweeps (2
sweeps) on `TBiotPoisson` (`exclb=true`) and intermediate coarse levels, and stores the level-1
correction `δz` in scaled Float16 alongside exact Float32 `prol(cx)` and Float32 coarse levels.
Because the smoother and level-1 precision differ, intermediate multigrid iterates differ from
WaterLily's Jacobi+RBGS cycle. The discrete Poisson operator and stopping criteria are unchanged,
so results agree to O(tol) at the default `tol=2e-3` and converge to WaterLily at tight tolerance
(`tol=1e-5`, verified in `test/long_tests.jl`).

**3.4 Symmetry-image targets in Biot-Savart updates.** `k_near!` also re-sums a target when one
of its symmetry images sees the body box (BiotSavartBCs 1.2 checks only the unreflected target).

## Tests

The tests need a CUDA GPU; CI only checks that the dependencies resolve.

```sh
julia --project -e 'using Pkg; Pkg.test()'
```

Each comparison runs on both backends (`:generic` and `:tiled`, forced on any GPU);
`TURBOLILY_TEST_BACKENDS=generic` limits it. `TESTING.md` describes every test layer, the
mutation testing (`test/mutation/`) that measures which bugs the suite catches, and the long
physical validation runs (`scripts/validation/`) with their results.

At the default solver tolerance (`tol=2e-3`) TurboLily's multigrid and WaterLily's stop at
different iterates, so the default comparisons only require agreement to O(tol). The optional
long tests (`test/long_tests.jl`) run 21 comparison cases (14 WaterLily, 7 BiotSavartBCs) for 6–40
steps (`sim_step!` calls) at `tol=1e-5, itmx=64`. Each case also steps a second reference run whose
interior initial velocity (`flow.u`) has a deterministic sinusoidal perturbation `1e-6 * sin(k)`
at linear index `k`, measuring how strongly the case amplifies small differences; TurboLily must
stay within `max(1e-4, 4×)` of that perturbed run in velocity (`3e-4` floor on `"2D periodic y"`),
within `max(5e-3, 4×)` in mean-centered open-cell pressure, and within `2*n_ref + 1` V-cycles per
solve. They are off by default and take about 5 minutes per backend (RTX 2080 Ti, 16 CPU threads).
To run them:

```sh
# with the rest of the suite
julia --project -e 'using Pkg; Pkg.test(test_args=["long"])'
TURBOLILY_LONG_TESTS=1 julia --project -e 'using Pkg; Pkg.test()'
# alone
julia --project test/long_tests.jl
```

In the vendored WaterLily suite (`test/waterlily/`, changes commented in place), Float64 tests run
in Float32, `mem=Array` references are WaterLily itself, `test_alloc.jl` is skipped (SIMD backend),
and the 3 ForwardDiff tests on `CuArray` are marked broken (TurboLily is Float32 only). The deforming-body residual check on `pois.levels[1]` becomes a check of the solved-row count and `iD` mask that TurboLily's residual correction uses.

## License

MIT, see [`LICENSE`](LICENSE). Parts of TurboLily are derived from WaterLily.jl and
BiotSavartBCs.jl by Gabriel Weymouth, both MIT-licensed. TurboLily was written with
LLM-based agentic coding tools, including [Claude Code](https://claude.com/claude-code) and
Antigravity (Claude Opus 5.5 and Gemini 4 Neon).
