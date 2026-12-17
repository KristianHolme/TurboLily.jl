# Testing and validation

How TurboLily is checked, what each layer shows and what it cannot show, and the record of the
test-suite review of 2026-12-07 that added the mutation testing and the physical validation.

## The layers

| layer | where | runs | shows | cannot show |
|---|---|---|---|---|
| differential tests | `test/runtests.jl` | every change (~12 min on an A10) | 3–10 steps of TurboLily do what 3–10 steps of WaterLily / BiotSavartBCs do, to the solver tolerance, on both backends | errors below 3e-3 in velocity at the default tolerance; behaviour on large grids and over long runs |
| kernel unit tests | `test/runtests.jl` (red-black coverage, odd periodic smoother, Biot body box, block shapes) | with the above | each kernel's invariant, independently of the reference | — |
| repeatability | `test/runtests.jl`, "Repeated runs agree" | with the above | two runs give the same bits (Biot-Savart: to 3e-4, its boundary update uses float atomics) | races that a fixed launch layout hides |
| long tests | `test/long_tests.jl` | after solver changes (~5 min on a 2080 Ti per backend) | agreement within `max(1e-4, 4×)` in velocity (`3e-4` floor on `2D periodic y`) and `max(5e-3, 4×)` in open-cell pressure at `tol=1e-5` over 6–40 steps against a `1e-6·sin(k)`-perturbed reference | long-time statistics |
| WaterLily suite | `test/waterlily_suite.jl`, `test/waterlily/` | with `runtests.jl` | WaterLily's own analytic checks pass on `TurboLily.Simulation` | — |
| mutation testing | `test/mutation/` | after larger test or kernel changes (hours) | which plausible bugs the suite above catches, and where it is blind | bugs unlike the mutants |
| physical validation | `scripts/validation/` | before releases and after numerical changes (hours) | drag, lift, shedding frequency and TGV energy decay over long runs at realistic grids, against WaterLily / BiotSavartBCs on the same GPU and against published values | correctness of configurations it does not run |

Run commands are in `README.md` (Tests), `scripts/validation/README.md`, and below.

## Mutation testing

`test/mutation/run_mutants.jl` puts one deliberate bug at a time into a scratch checkout, runs
`Pkg.test()` there with `JULIA_TEST_FAILFAST=true`, and records whether a test fails. The bugs
are in `test/mutation/mutants.toml`: each is an exact text replacement (`old` occurs once in
`file`) plus the backend that executes the code, so the run tests only the backends that can
reach it. They imitate what kernel optimization tends to break: a dropped or wrong-signed term,
an off-by-one at a boundary face or tile halo, a wrong red-black parity or periodic wrap, a
missing `sync_threads()`, a stale flag after body motion, a wrong restriction weight, a residual
correction on the wrong rows, a wrong convergence test.

```sh
git worktree add --detach _research/mutation/wt1 HEAD   # never mutate a checkout with work in progress
cp Manifest.toml _research/mutation/wt1/
# all mutants, one GPU; ids select a subset; --long adds test/long_tests.jl (use it for survivors)
CUDA_VISIBLE_DEVICES=3 julia test/mutation/run_mutants.jl _research/mutation/wt1 _research/mutation/out [ids...] [--long]
julia test/mutation/report.jl _research/mutation/out > _research/mutation/out/REPORT.md
```

To use several GPUs, give each its own worktree and a disjoint id list (each run writes
`results_<host>_<gpu>.tsv`). A caught mutant usually stops within a few minutes; a survivor
runs the whole suite. Statuses: `caught`, `survived`, `timeout`, `invalid` (the package did not
load: the mutant is broken, not caught).

What to do with a survivor: decide whether it is equivalent (the change cannot alter results,
e.g. a code path no test configuration reaches by design), and if not, add the smallest test that
catches it and rerun that mutant. When the source changes, mutants whose `old` text no longer
matches show up as `invalid`; update or drop them.

Results: see "Mutation results" below.

## Physical validation

`scripts/validation/` runs long simulations and compares statistics, see `scripts/validation/README.md`: a 2D
cylinder at Re=100, a sphere at Re=100, 300 and 3700 (plain domain and tight Biot-Savart domain),
and the Taylor-Green vortex at Re=1600. Every case runs on TurboLily (both backends) and on the
reference code on the same GPU; `scripts/validation/analyze.jl` writes `summary.md` with pass/fail
checks of TurboLily against the reference and the published values, and Makie plots for visual
inspection.

## Review of 2026-12-07

The question was whether the suite is enough to trust TurboLily at least as much as WaterLily.
The answer at the start was no. This records what was found, what changed, and what is open.

### Gaps found

1. Every comparison ran only on the backend `:auto` picks, so on the development GPUs (sm_75,
   sm_86) the tiled backend, which A100 and GH200 runs use, was untested.
2. *(Later removed in cleanup)* The fused Gauss-Seidel pair (`usegs2`) needed more cells and blocks per SM than any test grid had, so the V-cycle never used it end to end.
3. A solver that converges badly could still meet the velocity tolerance: V-cycle counts were not
   checked.
4. Nothing checked that a run is repeatable (races in a red-black sweep, uninitialized memory).
5. WaterLily's "deforming body dilatation" residual check was marked broken on TurboLily.
6. Tolerances are loose (O(tol) = 3e-3), runs are short (3–10 steps) and grids small (≤ 1M
   cells), forces were never compared, there are no snapshot tests, and no GPU CI.

### Changes (commits 764a81e, 43c7e4f and the one adding this file)

- `compare` steps one reference and one TurboLily run per backend (`test/setup.jl`:
  `BACKENDS`, `with_backend`, `for_backends`, `check`); `TURBOLILY_TEST_BACKENDS=generic`
  limits it. `:tiled` runs on any GPU, so a 2080 Ti tests the tiled code too (except the
  `is_sm90()` branches). The long tests loop over backends as well.
- *(Later removed in cleanup)* "fused Gauss-Seidel pair in the V-cycle": two cases with `GS2_MIN_BLOCKS_PER_SM` set to 0
  (`with_gs2`), asserting that `usegs2` was on.
- `check` requires TurboLily's mean V-cycles per solve ≤ `ITER_RATIO`·reference + 1
  (`ITER_RATIO = 2`, not tuned).
- "Repeated runs agree": bit-identical `u` and `p` over two runs for 2D, odd periodic, exitBC,
  64³ sphere, and TGV cases. Biot-Savart cases differ between runs by about 1e-6 after one step
  (float atomics in the boundary update, `biot.jl` and `tiled/biot_tiled.jl`), so they are
  checked to 3e-4 after 5 steps.
- The deforming-body check: upstream calls `residual!` on `pois.levels[1]` and checks the
  residual on rows with `iD == 0` and its sum. That only tests `residual!`'s own masking. In
  TurboLily `ml.levels[1]` keeps its original buffers while the solver swaps `x` and `z`, so the
  check would read stale data. The adaptation (`test/waterlily/test_flow.jl`) checks what the
  residual correction `k_fix_r!` depends on, over 32 steps of the pulsing body on a wall: the rows
  TurboLily solves (`iD ≠ 0` or regular) equal WaterLily's `iD ≠ 0` rows, and `nsd` equals
  their count. The divergence check is unchanged.

Added after the first mutation round, for the survivors that were real gaps:

- "Pressure operator after body motion equals a fresh measure": after each step of a moving or
  deforming body (2D oscillating, 2D deforming body on a wall, 3D moving sphere), the
  incrementally updated operator (the `DirtyBox` path of `measure!`) equals the one a fresh
  simulation builds at the same time: μ₀, `nsd`, and on every level L, D, `reg` and which rows
  are solved. L is compared on the faces the solver reads (`udiff`): a fresh build also restricts
  L into the tangential ghost faces of the coarse levels, the incremental update does not, and
  no kernel reads them.
- "Reductions agree with a CPU sum for every partial count": `finish!`, `finish2!` and
  `finish_sm2!` for 1, 777, 16384, 16385 and 70001 partials, so both the one-block and the
  two-level paths run (no test grid is large enough for the two-level path).
- "3D moving plate, two symmetry planes (tol=1e-5)": the outer Biot-Savart update's image
  targets with a moving body. At the default `tol=1e-4` the pressures of the two codes differ
  by up to 6e-2 on this thin plate (a static plate gives the same after one step: the solvers stop
  at different points), at `tol=1e-5` by 5e-5, so it runs there with bounds 1e-4 (u) and 1e-3 (p).
- "Repeated runs agree": a 256×192×16 sphere, whose x-y planes take the `BIG_PLANE` block shapes.

V-cycle counts were probed for the smoother and restriction survivors
(`_research/mutation/iters_probe.jl`). On clean code TurboLily's mean V-cycles per solve are
0.77–1.05× the reference's, depending on the case; the mutants raise their own count by at most
1.2× (`tpois-restrict-xface`, 3D 64³ tiled: 1.67 → 2.00) and `pois-fixr-all-rows` not at all.
No ratio bound separates them; exact counts per GPU would, but break on every solver change. The
check stays at `ITER_RATIO = 2`, as a guard against a solver that stops converging.

### Verdict after the changes

On the tested configurations, one TurboLily step does what one WaterLily step does, to the
solver tolerance, on both backends. That does not yet support "as correct as WaterLily":

- size- and run-length-dependent paths are thin in the tests (the `BIG_PLANE` block shapes in two
  cases, the two-level reductions only in a unit test, the one-cycle "speculative" solves after a
  streak of fast solves maybe never);
- the `is_sm90()` branches run only on a GH200;
- a slow drift or a small missing term passes 10 steps at 3e-3;
- WaterLily's credibility rests on validation against physics as well as on tests.

The mutation testing measures the first and third points; the physical validation addresses
the fourth (done on a GH200, so the validation also ran the `is_sm90()` branches). The second
is mostly closed: a full tiled-backend run of the suite on a GH200 exists
(`_research/hopper-ptx/pkg_test_ptx_olivia_NVIDIA_GH200_120GB_3285731.log`, 2026-12-07, all
green), but it ran on the PTX worktree about 3 h before the `a6895d2` commit, not at exact
HEAD; a run at HEAD remains open.

### Mutation results

49 mutants (26 in the generic code, 23 in the tiled and Biot-Savart code), run on 4 GPUs
(2 RTX 2080 Ti, 2 A10) from scratch worktrees at 43c7e4f, with the test files of each round
copied in. Reports: `_research/mutation/out/REPORT.md` (round 1),
`_research/mutation/out2/REPORT.md` (round 2) and `_research/mutation/combined/REPORT.md`
(both; `report.jl` keeps the last line per mutant in file-name order, so the round-1 files are
copied in as `results_a_*`, round 2 as `results_b_*`).

| round | suite | caught |
|---|---|---|
| 1 | default suite at 43c7e4f | 36 of 49 (73 %) |
| 2 | with the tests added after round 1 (above) | 38 of 49 (78 %): `util-finish2-drop-last` (reductions test), `tmom-sync-race` (256×192×16 repeat case) |
| 2 | with `--long` on the 9 survivors that run here | no more |

The 11 survivors, by kind:

| kind | mutants | why |
|---|---|---|
| no effect | `meas-diag-pad` | the dirty box spans the whole near band (2+ϵ cells), wider than the region where μ₀, and so L, can change plus the one-cell pad; the operator test sees no difference |
| no effect | `pois-fixr-all-rows` | rows with iD = 0 multiply their residual by 0 in every smoother; V-cycle counts equal clean code's |
| no effect for constant boundary values | `pois-projcfl-lower-face` | boundary faces have L = 0, so the projected value is the value BC! wrote; differs only when `uBC` depends on t, and then only in Δt |
| almost no effect | `biot-near-images` | the image of a target on a symmetry plane lies a few cells from the target, so their source regions almost coincide; a body box edge would have to fall in that sliver |
| V-cycles only | `tpois-sp2x-perwrap`, `tpois-restrict-xface`, `tpois-resid-biot-edge` | a wrong smoother or restriction stencil, or a stricter stopping norm: multigrid corrects itself and the result stays within the tolerance; counts rise by at most 1.2× (see above) |
| coverage gap | `biot-restrict-edge` | drops fine cells at n-2 near the upper faces from the level-2 curl restriction; the test runs are too short for vorticity to reach the upper faces. The long Biot-Savart sphere validation (wake through the outlet of the tight domain) should show it |
| race | `tbiot-sync-race` | a missing barrier in the unified face FMM that the launch layout on these GPUs does not expose. Races need `compute-sanitizer --tool racecheck` (one run of the Biot cases), not more test cases |
| not run | `sm90-vgs4x-xm2`, `sm90-projcfl-L` | `is_sm90()` code; needs the suite on a GH200 |

Of the mutants that can change a result on these GPUs (49 less the 4 without effect, the 3
V-cycle-only ones and the 2 sm90 ones: 40), the suite catches 38. The two it misses are a race
and a boundary path that needs a long run. Next: a racecheck run of the tiled kernels and the suite
on a GH200. Whether a long Biot-Savart run catches `biot-restrict-edge` is untested: the
validation ran on unmutated code.

Lessons for running it: survivors take the whole suite (~13 min on these GPUs), caught mutants
1.5–8 min, so 49 mutants on 4 GPUs take about 2.5 h. `JULIA_TEST_FAILFAST` stops at the
first failure. An `ssh` launch on nam-shub-01 returns only when the job exits; run it as a
background command and check `pgrep` instead of waiting on it.

### Validation results

The full runs were done on a GH200 at `a6895d2` (TurboLily on both backends, WaterLily 1.12.0,
BiotSavartBCs 1.2.0), with the cases of `scripts/validation/cases.jl`, plus seed ensembles (±1e-6
initial perturbations), a 2× cylinder grid and a symmetric 1/8 TGV subdomain at 64³–256³. The
report is `papers/validation.pdf` (source `papers/validation.typ`; run and analysis scripts in
`scripts/validation/`).

- Cylinder Re=100, sphere Re=100 and Re=300: TurboLily equals the reference code to 4 digits
  in C_d and St on both backends, for every seed.
- TGV Re=1600: equal to WaterLily within 0.013 % in resolved enstrophy dissipation (0.008 % in
  peak total dissipation) at 256³ (symmetric subdomain) and within 0.032 % (128³) / 0.0074 %
  (256³) in energy (full periodic box); the peak converges toward the DNS value (0.0115 at 256³
  against 0.01286) as the grid is refined.
- Sphere Re=3700, 5-seed ensembles over t = 50–150: C_d 0.4098 ± 0.0017 against WaterLily's
  0.4085 ± 0.0014 (plain box), 0.3729 ± 0.0017 against BiotSavartBCs' 0.3735 ± 0.0010
  (Biot-Savart domain): within the spread of the chaotic ensembles.
- Against published values the differences are those of the grid, in both codes alike: the
  sphere at Re=100 gives C_d 0.92 (plain box) and 0.89 (Biot-Savart) against about 1.09 at
  D=32, and the cylinder St 0.181 at D=48 (0.177 at D=96) against 0.165.

Before that, smoke runs of `scripts/validation/run_all.sh` on an A10 (`_research/validation/smoke/`,
short end times) checked that the `scripts/validation/` pipeline runs end to end; all its checks passed.
`scripts/validation/analyze.jl` stays the quick check for one GPU; the report's analysis
(`analyze_val.jl`) adds the ensembles and the literature data.
