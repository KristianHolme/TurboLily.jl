# Physical validation

Long runs at realistic grids. Each case runs on TurboLily and on the reference code (WaterLily or
BiotSavartBCs) on the same GPU in Float32. The analysis compares statistics in a time window
with each other (pass/fail) and with published values (a sanity band: coarse implicit-LES grids
do not reach DNS values). `test/runtests.jl` shows that single steps agree; this shows that
the agreement holds over thousands of steps, on grids large enough to take the size-dependent code
paths, for the quantities a user measures.

## Cases

| case | setup (scale 1) | codes | window | statistics | published |
|---|---|---|---|---|---|
| `cylinder100` | 2D, D = 48, 16D × 8D, centre 1 cell off the axis | tl, wl | t U/D ∈ [150, 250] | mean C_d, C_l amplitude, St | C_d ≈ 1.33, C_l amp ≈ 0.33, St ≈ 0.165 |
| `sphere100` | D = 32; free-slip 8D × 4D × 4D, Biot 4D × 2D × 2D | tl, wl, tlbiot, bsbc | [60, 80] | mean C_d (steady) | C_d ≈ 1.09 |
| `sphere300` | D = 32, domains as above | all four | [150, 250] | mean C_d, St | C_d ≈ 0.656, St ≈ 0.137 |
| `sphere3700` | D = 48, domains as above | all four | [50, 150] | mean C_d, St | C_d ≈ 0.394, St ≈ 0.215 |
| `tgv1600` | 128³ periodic, L = N/2π | tl, wl | t U/L ∈ [0, 20] | E(t), ε = -dE/dt, peak ε and its time | peak ε ≈ 0.0127 at t ≈ 9 |

Sources are in `PUBLISHED` in `cases.jl`. `SCALE` multiplies the resolution (D, or N for the
TGV): scale 2 has 8× the cells in 3D and takes about 16× as long. The free-slip sphere has a
blockage of about 5 %, which raises its C_d above the unbounded value; the Biot-Savart domain has
none. C_d and C_l include pressure and viscous forces (`WaterLily.total_force`).

## Running single-seed checks

GPU host, repository root. Instantiate once on a GPU host (CUDA must not be precompiled
on a machine without an NVIDIA driver):

```sh
julia --project=scripts/validation -e 'using Pkg; Pkg.instantiate()'
scripts/validation/run_all.sh 3                 # every case and code on GPU 3, then the analysis
scripts/validation/run_all.sh 3 1 sphere300     # one case
CUDA_VISIBLE_DEVICES=3 TURBOLILY_BACKEND=tiled julia --project=scripts/validation scripts/validation/run.jl sphere3700 tlbiot
julia --project=scripts/validation scripts/validation/analyze.jl
```

`run_all.sh` runs TurboLily once per backend (`generic`, `tiled`). Each run writes
`CASE_CODE[_BACKEND]_sSCALE.jld2` into `$TURBOLILY_VALIDATION_DIR` (default
`scripts/validation/runs`), with the time series, step count, wall time, GPU, commit
(`-dirty` if `src/` had uncommitted changes) and package versions. `analyze.jl` reads every
file there and writes `summary.md` and `plots/CASE_sSCALE.png`.

Run times at scale 1 on an A10, approximately: cylinder 2–5 min per code, TGV 1–5 min,
sphere100 5–15 min, sphere300 10–40 min, sphere3700 30–120 min; WaterLily and BiotSavartBCs
take about 3× TurboLily. The whole set takes several hours on one GPU.

## Running multi-seed ensembles and symmetric TGV

Extended ensemble runs (`run_ens.jl`), the symmetric 1/8-subdomain TGV Re = 1600 benchmark
(`run_tgv_sym.jl`), and summary/figure generation (`analyze_val.jl`, reading `data/validation/TGV_Re1600.dat`
and writing CSV tables under `data/validation/`):

```sh
bash scripts/validation/run_ensembles.sh 0
julia --project=scripts/analysis -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts/analysis scripts/validation/analyze_val.jl [RUNDIR] [FIGDIR] [TABDIR]
```

## Checks

TurboLily against the reference code on the same grid (`checks` in `analyze.jl`):

| case | check | bound |
|---|---|---|
| cylinder100, sphere300 | mean C_d, St, C_l amplitude | 1 %, 2 %, 5 % relative |
| sphere100 | mean C_d | 1 % |
| sphere3700 | mean C_d, St | 3 %, 10 % (turbulent wake: the window mean has sampling noise) |
| tgv1600 | max \|ΔE\|/E₀, peak ε, time of peak ε | 1 %, 2 %, 0.3 |

These bounds are chosen, not derived: two runs of the same code with a 1e-6 perturbed start
differ by about 1 % in mean C_d at Re=3700 over 80 time units (README, Validation). A failing
check means: look at the plots, then rerun the reference with a perturbed start to see the
noise level before suspecting TurboLily.

## Plots

One figure per case (`analyze.jl`). Force cases: drag and lift over the whole run, drag in the
statistics window, and the lift spectrum in the window, with the published C_d and St dotted.
TGV: E/E₀, ε(t) with the published peak, and the energy difference to WaterLily. Colours mark
the code, a dashed line the tiled backend.
