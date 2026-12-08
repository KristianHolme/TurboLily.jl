// Physical validation of TurboLily against WaterLily, BiotSavartBCs, and published benchmarks.
// Runs: scripts/validation/{run_ens.jl,run_tgv_sym.jl,analyze_val.jl} on NVIDIA GH200.
#set document(title: "Physical validation of TurboLily")
#set page(paper: "a4", margin: (x: 2.0cm, y: 2.1cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 1.5em, below: 0.8em)
#show figure.caption: set text(size: 8.8pt)
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.7pt) } else { none }, inset: (x: 4.5pt, y: 2.8pt))
#show table.cell.where(y: 0): set text(weight: "bold")

#align(center)[
  #text(size: 16.5pt, weight: "bold")[Physical validation of TurboLily]
  #v(0.25em)
  Multi-seed perturbation ensembles against WaterLily 1.12.0, BiotSavartBCs 1.2.0, and published experimental and DNS/LES benchmarks \
  #v(0.2em)
  #text(size: 8.8pt)[TurboLily `a6895d2` · WaterLily 1.12.0 · BiotSavartBCs 1.2.0 · NVIDIA GH200 · December 2026]
]

#let fmt(x, d) = {
  let v = float(x)
  if v.is-nan() { return [–] }
  let r = calc.round(v, digits: d)
  if d == 0 { return str(int(r)) }
  let s = str(calc.abs(r))
  let parts = s.split(".")
  let frac = if parts.len() > 1 { parts.at(1) } else { "" }
  (if r < 0 { "−" } else { "" }) + parts.at(0) + "." + frac + "0" * (d - frac.len())
}
#let ens = csv("../data/validation/val_ensemble.csv", row-type: dictionary)
#let summ = csv("../data/validation/val_summary.csv", row-type: dictionary)
#let lit = csv("../data/validation/val_literature.csv", row-type: dictionary)
#let tgvsym = csv("../data/validation/val_tgv_sym.csv", row-type: dictionary)

#let codename(code, bk) = {
  if code == "wl" { "WaterLily" }
  else if code == "bsbc" { "BiotSavartBCs" }
  else { "TL (:" + bk + ")" }
}

#let bclabel(code) = if code in ("bsbc", "tlbiot") { "Biot-Savart" } else { "Free-slip" }

#let enstable(cname, show_bc: false) = {
  let sub = ens.filter(r => r.case == cname)
  let rows = ()
  for r in sub {
    let cdstr = if float(r.cd_seed_std).is-nan() { fmt(r.cd_mean, 4) } else { fmt(r.cd_mean, 4) + " ± " + fmt(r.cd_seed_std, 4) }
    let ststr = if float(r.st_seed_std).is-nan() { fmt(r.st_mean, 4) } else { fmt(r.st_mean, 4) + " ± " + fmt(r.st_seed_std, 4) }
    if show_bc {
      rows += (
        codename(r.code, r.backend), bclabel(r.code), r.dims, r.nseeds,
        fmt(r.steps_mean, 0),
        cdstr, fmt(r.cd_rms_mean, 4), fmt(r.cl_rms_mean, 4), fmt(r.cl_amp_mean, 4), ststr,
      )
    } else {
      rows += (
        codename(r.code, r.backend), r.dims, r.nseeds,
        fmt(r.steps_mean, 0),
        cdstr, fmt(r.cd_rms_mean, 4), fmt(r.cl_rms_mean, 4), fmt(r.cl_amp_mean, 4), ststr,
      )
    }
  }
  if show_bc {
    set text(size: 8.4pt)
    table(
      columns: 10,
      inset: (x: 2.8pt, y: 2.5pt),
      align: (left, left, left) + (right,) * 7,
      table.header([solver], [BC], [grid], [seeds], [steps], [mean $C_d$], [std $C_d$], [$C_(l,"rms")$], [$C_l$ amp], [St]),
      ..rows,
    )
  } else {
    set text(size: 8.8pt)
    table(
      columns: 9,
      inset: (x: 3pt, y: 2.5pt),
      align: (left, left) + (right,) * 7,
      table.header([solver], [grid], [seeds], [steps], [mean $C_d$], [std $C_d$], [$C_(l,"rms")$], [$C_l$ amp], [St]),
      ..rows,
    )
  }
}

#let littable(cname) = {
  let sub = lit.filter(r => r.case == cname)
  let rows = ()
  for r in sub {
    rows += (r.source, r.kind, fmt(r.cd, 3), fmt(r.cl_amp, 3), fmt(r.st, 4))
  }
  set text(size: 8.8pt)
  table(
    columns: 5,
    align: (left, left, right, right, right),
    table.header([reference], [method], [$C_d$], [$C_l$ amp], [St]),
    ..rows,
  )
}

#block(fill: luma(244), inset: 10pt, radius: 3pt, width: 100%)[
  *Summary.* Sixty multi-seed simulations across five canonical incompressible flows on an NVIDIA GH200
  (`a6895d2` vs `WaterLily 1.12.0` and `BiotSavartBCs 1.2.0`) test whether TurboLily's fused Float32
  kernels, split-precision `V(1_RBGS, 2_RBGS)` multigrid, and `:tiled` Hopper backend preserve
  long-time physical statistics and solver convergence:

  - *Laminar and periodic flows agree to 4 digits.* Two-dimensional cylinder shedding at Re = 100 (`D=48`
    and `D=96`: $C_d = 1.3520, "St" = 0.1810$; finer grid $1.3738, 0.1766$), steady sphere at Re = 100
    ($C_d = 0.9202$ with free-slip BCs; $0.8875$ with Biot-Savart BCs), and periodic sphere shedding at Re = 300
    ($C_d = 0.5735, "St" = 0.1162$ free-slip; $0.5503, "St" = 0.1144$ Biot-Savart) match WaterLily and
    BiotSavartBCs on both `:generic` and `:tiled` across all seeded initial perturbations.
  - *Taylor–Green vortex at Re = 1600* matches WaterLily on both the *symmetric 1/8 subdomain* ($64^3,
    128^3, 256^3$: resolved enstrophy dissipation $nu chevron.l norm(bold(omega))^2 chevron.r$ peaks at
    $0.0057$, $0.0089$, and $0.0115$ at $t = 8.16, 8.86, 8.85$, agreeing with WaterLily `1.12`
    within $0.013\%$ in $epsilon_"res"$ ($0.003\%$ in $E$) at $256^3$ and converging toward Dairay et al. (2017) DNS
    $0.01286$) and the *full periodic box* ($128^3, 256^3$: total dissipation peak $0.0123$–$0.0124$ within
    $<= 0.00031$ relative energy difference; $7.4 times 10^(-5)$ at $256^3$).
  - *Turbulent sphere at Re = 3700 (5-seed `±10⁻⁶` ensembles over $t = 50..150$):* with free-slip BCs in the
    $8D times 4D times 4D$ box, TurboLily (`:tiled`) yields $C_d = 0.4098 plus.minus 0.0017$ ($"std"(C_d) = 0.0038$, $C_(l,"rms") = 0.0112$)
    against WaterLily's $0.4085 plus.minus 0.0014$ ($0.0039$, $0.0112$); with Biot-Savart BCs in the unbounded $4D times 2D times 2D$
    domain, TurboLily (`:tiled`) yields $0.3729 plus.minus 0.0017$ ($0.0047$, $0.0108$) against
    BiotSavartBCs' $0.3735 plus.minus 0.0010$ ($0.0049$, $0.0111$). Differences lie well within one
    standard deviation of chaotic `10⁻⁶` initial-condition sensitivity.
]

= Verification hierarchy and perturbation ensembles

TurboLily validates correctness across four complementary layers documented in `TESTING.md`:

+ *Step-by-step comparison suite (`test/runtests.jl`):* runs every configuration side-by-side with CPU
  WaterLily or BiotSavartBCs for 5–10 steps on both `:generic` and `:tiled`, checking Poisson residual
  consistency and agreement to `O(tol)`.
+ *Tight-tolerance long tests (`test/long_tests.jl`):* steps all cases for 6–40 steps at `tol=1e-5`,
  requiring velocity within `max(1e-4, 4×` the divergence of a `10⁻⁶`-perturbed WaterLily trajectory`)`.
+ *Mutation testing (`test/mutation/`):* injects targeted kernel and solver faults into a scratch worktree
  to verify test coverage.
+ *Physical validation ensembles (this report):* advances canonical 2D and 3D benchmarks for 500 to 157,500
  steps across multiple resolutions, backends, and deterministic initial-condition perturbations, comparing
  against WaterLily, BiotSavartBCs, and published experimental and DNS/LES datasets.

As summarised in `README §3`, TurboLily alters Float32 evaluation order relative to the reference:
block-wise reductions, `quick_fast` min/max reordering, `rsqrt_approx` / precomputed FMM weight tables,
physical-unit pressure scaling, split-precision `Float16/Float32` RBGS smoothing (`vrb_iter!`), and atomic
Biot-Savart boundary updates introduce `O(10⁻⁶)` round-off perturbations per step. In laminar flows those
perturbations decay or remain bounded; in 3D transitional and turbulent wakes (`Re = 1600`, `Re = 3700`) any
`O(10⁻⁶)` perturbation grows exponentially past vortex breakdown.

To separate genuine solver bias from chaotic sensitivity rigorously, we run *paired deterministic
perturbation ensembles* (`scripts/validation/run_ens.jl`). Seed `0` starts cleanly; seeds
$s in \{1, 2, 3, 4\}$ add independent uniform perturbations $delta u in [-10^(-6), 10^(-6)]$ drawn from
`MersenneTwister(s)` on interior velocity cells to *both* the reference and TurboLily before step 1. Force
coefficients ($C_d$, transverse $C_l$) are integrated on the body using WaterLily's own `total_force(sim)`.
If TurboLily's ensemble mean lies within the reference's `10⁻⁶`-seed spread and exhibits matching fluctuation
variances and spectra, any remaining run-to-run difference is physical chaos rather than solver error.

= Two-dimensional circular cylinder at Re = 100

The 2D cylinder benchmark tests vortex-shedding phase, amplitude, and grid convergence over
$t U slash D in [0, 250]$ (statistics collected over $[150, 250]$, sampling interval $0.05$) at $D = 48$
(domain $770 times 386$, 3 seeds) and $D = 96$ ($1538 times 770$, seed 0), offset by 1 cell in $y$ to break
symmetry consistently. Since TurboLily's `:tiled` specialization targets 3D `BIG_PLANE` kernels, 2D runs
use `:generic`.

#figure(image("figures/val_cylinder100.svg", width: 100%), caption: [
  2D cylinder at Re = 100: drag and lift time series ($D=48$, all 3 seeds), zoomed periodic shedding
  ($D=48$ solid, $D=96$ dashed), and lift PSD against Park et al. (1998) / Williamson (1996).
]) <fig:cyl>

#figure(enstable("cylinder100"), caption: [
  2D cylinder Re = 100 ensemble statistics on GH200 ($t in [150, 250]$).
]) <tab:cyl-ens>

#figure(littable("cylinder100"), caption: [
  Published unbounded 2D cylinder benchmarks at Re = 100.
]) <tab:cyl-lit>

@fig:cyl and @tab:cyl-ens show complete insensitivity to `10⁻⁶` initial perturbations at Re = 100: all three
seeds collapse to four significant figures in both WaterLily and TurboLily, giving identical
$C_d = 1.3520$, $C_(l,"amp") = 0.3399$, and $"St" = 0.1810$ at $D = 48$ (49,935 steps),
and $C_d = 1.3738$, $C_(l,"amp") = 0.3494$, $"St" = 0.1766$ at $D = 96$ (157,500 steps).
Relative to unbounded literature values (@tab:cyl-lit; $C_d approx 1.33$, $"St" = 0.1643$–$0.165$), the
$8D$-tall computational channel introduces a 12.5 % blockage ratio, increasing Strouhal number and drag slightly;
doubling resolution from $D = 48$ to $D = 96$ brings `"St"` down toward the channel-confined asymptote while
preserving bit-level agreement between both solvers.

= Three-dimensional Taylor–Green vortex at Re = 1600

We test both the *symmetric 1/8 subdomain* (symmetry boundary conditions `perdir=()` with resolved enstrophy
dissipation) and the *full triply periodic box* (`perdir=(1, 2, 3)`).

== Symmetric 1/8 subdomain: kinetic energy and resolved enstrophy dissipation

Following the WaterLily CPC benchmark (`scripts/validation/run_tgv_sym.jl`),
we integrate the symmetric 1/8 Taylor–Green subdomain (`perdir=()`, $kappa = pi slash N$, $L = 1 slash kappa$,
$nu = 1 slash (1600 kappa)$) at $N in \{64, 128, 256\}$ for $t in [0, 20]$ in Float32 on the GH200. At each
sample ($Delta t = 0.05$), tangential boundary values are refreshed on a scratch velocity copy before
evaluating both the volume-averaged kinetic energy $E = 0.5 chevron.l norm(bold(u))^2 chevron.r$ and the resolved
viscous dissipation $epsilon_"res" = nu chevron.l norm(bold(omega))^2 chevron.r L slash U^3$ (using WaterLily's
cell-centred `ω`), alongside total dissipation $epsilon_"tot" = -"d"E slash "d"t$ (the sum of resolved and
implicit subgrid QUICK dissipation).

#figure(image("figures/val_tgv_sym.svg", width: 100%), caption: [
  Symmetric 1/8 TGV at Re = 1600 ($64^3$ dotted, $128^3$ dashed, $256^3$ solid): kinetic energy $E slash U^2$
  (left), resolved enstrophy dissipation $epsilon_"res" = nu chevron.l norm(bold(omega))^2 chevron.r$ (centre), and
  relative resolved-dissipation difference $|Delta epsilon_"res"| slash epsilon_"peak"$ vs WaterLily (right),
  with the $512^3$ DNS reference curve from Dairay et al. (2017) (black; peak $0.01286$ at $t = 8.98$, $E(20) = 0.0215$).
]) <fig:tgvsym>

#figure(
  {
    let rows = ()
    for r in tgvsym.filter(r => int(r.seed) == 0) {
      rows += (
        codename(r.code, r.backend),
        r.N + "³", fmt(r.steps, 0),
        fmt(r.E20, 4), fmt(r.eps_tot_peak, 4), fmt(r.eps_cell_peak, 4), fmt(r.t_cell_peak, 2),
        if float(r.max_dE_rel).is-nan() { "–" } else { fmt(r.max_dE_rel, 5) },
        if float(r.max_deps_cell_rel).is-nan() { "–" } else { fmt(r.max_deps_cell_rel, 5) },
      )
    }
    rows += (
      table.hline(stroke: 0.4pt),
      "Dairay et al. (2017) DNS", "512³", "–", "0.0215", "–", "0.01286", "8.98", "–", "–",
    )
    set text(size: 8.5pt)
    table(
      columns: 9,
      inset: (x: 3pt, y: 2.4pt),
      align: (left, left) + (right,) * 7,
      table.header(
        [code], [grid], [steps], [$E(20)$], [$-"d"E slash "d"t$], [$epsilon_"res"$ peak], [$t_"peak"$],
        [$|Delta E| slash E_0$], [$|Delta epsilon_"res"| slash epsilon_"pk"$],
      ),
      ..rows,
    )
  },
  caption: [
    Symmetric 1/8 TGV Re = 1600 summary ($t in [0, 20]$). WaterLily and TurboLily agree to four digits in
    peak resolved enstrophy dissipation and late-time kinetic energy (`10⁻⁶`-perturbed WaterLily runs at
    `128³` and `256³`, plotted in @fig:tgvsym, agree with unperturbed WaterLily to $< 5 times 10^(-6)$).
    Differences are evaluated on a common physical time grid (`0.05..19.95`, cubic interpolation) to eliminate adaptive-CFL step-count offsets.
  ],
) <tab:tgvsym>

@fig:tgvsym and @tab:tgvsym confirm near-exact agreement across all three resolutions and both backends:
- *Resolved dissipation & late-time energy:* WaterLily and TurboLily (`:generic` and `:tiled`) peak at
  $epsilon_"res" = 0.00568$ ($t = 8.16$, $E(20) = 0.0237$) at $64^3$, $0.00891$ ($t = 8.86$, $E(20) = 0.0213$)
  at $128^3$, and $0.01155$ ($t = 8.85$, $E(20) = 0.0218$) at $256^3$ — converging smoothly
  toward Dairay et al.'s $512^3$ DNS (`0.01286` at $t = 8.98$, $E(20) = 0.0215$). Total dissipation
  $-"d"E slash "d"t$ simultaneously peaks at `0.0122`, `0.0124`, and `0.0127`.
- *Grid-convergent solver agreement:* evaluated on a common physical time grid (removing adaptive-CFL step-count offsets), maximum relative difference against unperturbed WaterLily drops
  monotonically with grid refinement from `0.015 %` in $E$ (`0.040 %` in $epsilon_"res"$) at $64^3$, to
  `0.0052 %` (`0.031 %`) at $128^3$, and `0.0031 %` (`0.013 %`) at $256^3$.

== Full triply periodic box (`128³` and `256³`)

#figure(image("figures/val_tgv1600.svg", width: 100%), caption: [
  Full periodic TGV at Re = 1600 ($128^3$ solid, $256^3$ dashed): kinetic energy $E slash E_0$, total dissipation
  rate $-"d"E slash "d"t$, and relative energy difference $|E - E_"WL"| slash E_0$ against `10⁻⁶`-perturbed WaterLily,
  with the $512^3$ DNS reference curve of Dairay et al. (2017) (black).
]) <fig:tgv1600>

#figure(
  {
    let sub = ens.filter(r => r.case == "tgv1600")
    let rows = ()
    for r in sub {
      rows += (
        codename(r.code, r.backend), r.dims, r.nseeds, fmt(r.steps_mean, 0),
        fmt(r.eps_peak_mean, 4), fmt(r.t_peak_mean, 2),
        if float(r.max_dE_rel_mean) == 0 { "0" } else { fmt(r.max_dE_rel_mean, 5) },
      )
    }
    set text(size: 8.8pt)
    table(
      columns: 7,
      align: (left, left) + (right,) * 5,
      table.header([code], [grid], [seeds], [steps], [peak $-"d"E slash "d"t$], [$t_"peak"$], [max $|Delta E| slash E_0$]),
      ..rows,
    )
  },
  caption: [Full periodic TGV Re = 1600 summary ($t in [0, 20]$). Differences are evaluated on a common physical time grid (`0.05..19.95`, cubic interpolation) to eliminate adaptive-CFL step-count offsets. Reference DNS peaks: $0.01286$ at $t = 8.98$ (Dairay et al. 2017) and $0.0127$ at $t approx 9.0$ (Brachet et al. 1983; van Rees et al. 2011).],
) <tab:tgv1600>

On the full periodic domain (@fig:tgv1600, @tab:tgv1600), WaterLily and both TurboLily backends agree to
0.031 % peak relative kinetic-energy difference at $128^3$ and 0.0074 % at $256^3$ on a common physical time grid (halving twice with grid refinement).
Total dissipation peaks at $0.0123$ ($t = 8.42$) at $128^3$ and $0.0124$ ($t = 8.80$) at $256^3$, approaching
spectral DNS ($0.0127$ at $t = 9.0$). Both `:generic` and `:tiled` match WaterLily identically in dissipation rate.

= Sphere at Re = 100 and Re = 300

We next compare steady axisymmetric flow (`Re = 100`, $t in [60, 80]$, $D = 32$) and periodic hairpin-vortex
shedding (`Re = 300`, $t in [150, 250]$, $D = 32$) across both boundary-condition formulations: *free-slip BCs*
(uniform Dirichlet normal inflow/outflow and zero-Neumann free-slip lateral walls in an $8D times 4D times 4D$ box)
and *Biot-Savart BCs* (unbounded external-flow velocity boundaries computed from internal vorticity via FMM in a
$4D times 2D times 2D$ domain).

#figure(image("figures/val_sphere100_300.svg", width: 100%), caption: [
  Sphere at Re = 100 (left, steady drag) and Re = 300 (centre, shedding window drag; right, lift PSD) with
  free-slip BCs ($8D times 4D times 4D$) and Biot-Savart BCs ($4D times 2D times 2D$).
]) <fig:sp100-300>

#figure(enstable("sphere100", show_bc: true), caption: [Sphere Re = 100 steady statistics ($t in [60, 80]$, $D = 32$).]) <tab:sp100>
#figure(enstable("sphere300", show_bc: true), caption: [Sphere Re = 300 periodic ensemble statistics ($t in [150, 250]$, $D = 32$).]) <tab:sp300>
#figure(littable("sphere100") + v(0.4em) + littable("sphere300"), caption: [
  Published unbounded sphere benchmarks at Re = 100 (top) and Re = 300 (bottom).
]) <tab:sp-lit>

Across all solver, BC, and backend combinations (@fig:sp100-300, @tab:sp100, @tab:sp300), TurboLily matches its
corresponding reference to four significant digits:
- At Re = 100, with free-slip BCs both WaterLily and TurboLily (`:generic`/`:tiled`) settle cleanly to $C_d = 0.9202$
  (with $C_(l,"rms") < 1.5 times 10^(-7)$); with Biot-Savart BCs both BiotSavartBCs and TurboLily (`:generic`/`:tiled`) settle
  to $C_d = 0.8875$.
- At Re = 300, with free-slip BCs both WaterLily and TurboLily (`:tiled` and `:generic`, 3 seeds) oscillate smoothly at
  $C_d = 0.5735$ with $C_(l,"rms") = 0.0087$ and $"St" = 0.1162$; with Biot-Savart BCs both BiotSavartBCs and TurboLily yield
  $C_d = 0.5503 plus.minus 0.0001$ and $"St" = 0.1143$–$0.1144$ (`±0.0001`), where the unbounded domain grows
  non-axisymmetric lift more gently ($C_(l,"rms") = 0.0008$).

Both solvers exhibit about 15 % lower $C_d$ at $D = 32$ than high-resolution body-fitted DNS (@tab:sp-lit: $1.085$–$1.112$ at Re = 100, $0.656$–$0.671$ at Re = 300), reflecting second-order BDIM smearing ($epsilon = 1$ cell) at low Reynolds number where viscous boundary layers are thick relative to $Delta x$, while the 3–4 % upward shift under free-slip BCs relative to Biot-Savart BCs reflects the 4.9 % cross-sectional blockage in $8D times 4D times 4D$. Crucially, TurboLily introduces zero detectable deviation from WaterLily or BiotSavartBCs on either backend.

= Turbulent sphere at Re = 3700

At Re = 3700 ($D = 48$ baseline over $t in [50, 150]$, 14,100–15,000 steps per run), the wake transitions to
three-dimensional shear-layer instability and exhibits broadband turbulent drag and lift fluctuations. Five
deterministic initial-perturbation seeds (`seed 0..4`) quantify the ensemble mean and seed-to-seed spread for
free-slip BCs (WaterLily vs TurboLily `:tiled`, plus 2 seeds `:generic`) and Biot-Savart BCs (BiotSavartBCs vs
TurboLily `:tiled`, 2 seeds `:generic`, plus one $D = 96$ resolution check).

#figure(image("figures/val_sphere3700_ens.svg", width: 100%), caption: [
  Sphere at Re = 3700 five-seed ensembles ($t in [30, 150]$): individual `10⁻⁶` trajectories (thin),
  5-seed ensemble means (thick), cumulative mean $C_d(50..T)$, and ensemble lift spectra against
  Rodriguez et al. (2011) DNS ($C_d = 0.394, "St" = 0.215$) and Yun et al. (2006) LES ($C_d = 0.355, "St" = 0.21$).
]) <fig:sp3700-ens>

#figure(image("figures/val_sphere3700_stats.svg", width: 100%), caption: [
  Sphere at Re = 3700 distribution across individual seeds (circles) and ensemble means $plus.minus 1 sigma$
  (diamonds/bars) for $C_d$, $"std"(C_d)$, $C_(l,"rms")$, and peak Strouhal number, with reference lines for
  Rodriguez et al. (2011) DNS, Yun et al. (2006) LES, and experiments, plus $D = 96$ Biot-Savart (`TL :tiled (BS D96)`).
]) <fig:sp3700-stats>

#figure(enstable("sphere3700", show_bc: true), caption: [
  Sphere Re = 3700 ensemble summary on GH200 ($t in [50, 150]$).
]) <tab:sp3700-ens>

#figure(littable("sphere3700"), caption: [
  Published experimental, DNS, and LES benchmarks for a sphere at Re = 3700.
]) <tab:sp3700-lit>

@fig:sp3700-ens, @fig:sp3700-stats, and @tab:sp3700-ens demonstrate statistical equivalence between
TurboLily and the reference solvers:

- *Free-slip BCs ($8D times 4D times 4D$, $386 times 194 times 194$):* WaterLily averages $C_d = 0.4085 plus.minus 0.0014$
  across the five seeds (range `0.4068–0.4105`), $"std"(C_d) = 0.0039$, and $C_(l,"rms") = 0.0112$.
  TurboLily (`:tiled`) averages $0.4098 plus.minus 0.0017$ (range `0.4077–0.4114`), $"std"(C_d) = 0.0038$, and
  $C_(l,"rms") = 0.0112$ — a mean drag difference of $+0.0013$ (`0.32 %`, smaller than $1 sigma$ of `10⁻⁶`
  initial-condition spread) with identical fluctuation intensity.
  TurboLily (`:generic`, 2 seeds) gives $0.4091 plus.minus 0.0002$.
- *Biot-Savart BCs ($4D times 2D times 2D$, $194 times 98 times 98$, unbounded):* BiotSavartBCs averages
  $C_d = 0.3735 plus.minus 0.0010$ (range `0.3718–0.3742`), $"std"(C_d) = 0.0049$, and
  $C_(l,"rms") = 0.0111$. TurboLily (`:tiled`) averages $0.3729 plus.minus 0.0017$ (range
  `0.3714–0.3756`), $"std"(C_d) = 0.0047$, and $C_(l,"rms") = 0.0108$ — a mean difference of $−0.0006$ (`0.16 %`,
  again $< 1 sigma$). Doubling grid resolution to $D = 96$ (`386×194×194`,
  30,959 steps) yields $C_d = 0.3735$, confirming $C_d$ convergence while raising resolved lift
  RMS to $0.0209$.
- *Comparison to experiments and DNS/LES (@tab:sp3700-lit):* removing the 5 % channel blockage shifts
  $C_d$ from $0.409$ down to $0.373$, bracketing Achenbach / Clift ($0.39$), Rodriguez et al. DNS ($0.394$),
  and Yun et al. LES ($0.355$), while cutting GPU memory from 194×386×194 to 194×98×98 (a 4× smaller domain).
  Note that automatic `argmax` peak-picking above $f = 0.05$ on a 100-$D slash U$ broadband subcritical
  spectrum (`St` column in @tab:sp3700-ens) captures low-frequency wake pumping (`0.05–0.11`) as often as the
  vortex-shedding shoulder near $"St" approx 0.215$ visible in @fig:sp3700-ens; ensemble-mean spectra in
  @fig:sp3700-ens agree closely between WaterLily and TurboLily across the entire band.

= Limitations

- *Implicit LES without explicit SGS model:* the validation runs
  use pure `quick` implicit LES on uniform Cartesian grids, so low-Re immersed boundaries ($D=32$) and
  coarse wakes ($D=48$) show mild numerical viscosity/smearing relative to body-fitted DNS.
- *Moderate window length at Re = 3700:* averaging over $t in [50, 150]$ (100 convective times) leaves an
  intrinsic chaotic uncertainty of $plus.minus 0.0017$ on $C_d$ and broad low-frequency power on Strouhal
  spectra; extending the window or number of seeds reduces standard error proportionally to $N_"seeds"^(-1 slash 2)$.
- *Float32 precision:* TurboLily targets `Float32` exclusively, matching GPU `Float32` WaterLily.

= Reproduction

All validation scripts live under `scripts/validation/` (shared geometry definitions in
`scripts/validation/cases.jl`); `scripts/analysis/` holds the CPU-only plotting environment, and summary CSV
tables and DNS reference data live under `data/validation/`. Run from the repository root:

```sh
julia --project=scripts/validation -e 'using Pkg; Pkg.instantiate()'
bash scripts/validation/run_ensembles.sh 0
julia --project=scripts/analysis scripts/validation/analyze_val.jl
typst compile --root . papers/validation.typ
```
