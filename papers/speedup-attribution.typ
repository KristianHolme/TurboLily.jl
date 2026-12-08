// Where the TurboLily speedup comes from.
// Figures and numbers: scripts/speedup-attribution/{analysis.jl,roofline_analysis.jl}.
// Runs: TurboLily a6895d2 vs WaterLily 1.12.0 & BiotSavartBCs 1.2.0 (December 2026).
#set document(title: "Where the TurboLily speedup comes from")
#set page(paper: "a4", margin: (x: 2.0cm, y: 2.1cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set block(above: 1.5em, below: 0.8em)
#show figure.caption: set text(size: 8.8pt)
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.7pt) } else { none }, inset: (x: 4.5pt, y: 2.8pt))
#show table.cell.where(y: 0): set text(weight: "bold")

#align(center)[
  #text(size: 16.5pt, weight: "bold")[Where the TurboLily speedup comes from]
  #v(0.25em)
  Attribution of the time saved per step to algorithmic changes, kernel efficiency, host overhead, and hardware Roofline utilisation \
  #v(0.2em)
  #text(size: 8.8pt)[TurboLily `a6895d2` · WaterLily 1.12.0 · BiotSavartBCs 1.2.0 · NVIDIA A10 & GH200 · December 2026]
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
#let summ = csv("../data/speedup-attribution/summary.csv", row-type: dictionary)
#let attr = csv("../data/speedup-attribution/attribution.csv", row-type: dictionary)
#let abl = csv("../data/speedup-attribution/ablations.csv", row-type: dictionary)
#let led = csv("../data/speedup-attribution/ledger.csv", row-type: dictionary)

#let gh_summ = csv("../data/speedup-attribution/gh200_summary.csv", row-type: dictionary)
#let gh_attr = csv("../data/speedup-attribution/gh200_attribution.csv", row-type: dictionary)
#let gh_abl = csv("../data/speedup-attribution/gh200_ablations.csv", row-type: dictionary)
#let gh_led = csv("../data/speedup-attribution/gh200_ledger.csv", row-type: dictionary)

#let rf_sum = csv("../data/speedup-attribution/gh200_roofline_summary.csv", row-type: dictionary)
#let rf_kern = csv("../data/speedup-attribution/gh200_roofline_kernels.csv", row-type: dictionary)

#let cells(n) = {
  let c = int(n) * calc.pow(int(n) / 2, 2)
  if c >= 1e6 { fmt(c / 1e6, 1) + "M" } else { str(int(calc.round(c / 1e3))) + "k" }
}
#let grid(n) = str(n) + "×" + str(int(int(n) / 2)) + "×" + str(int(int(n) / 2))
#let casename = (
  "sphere": "Free-slip", "biot": "Biot-Savart",
  "sphere-moving": "Free-slip, moving", "biot-moving": "Biot-Savart, moving",
)

#block(fill: luma(244), inset: 10pt, radius: 3pt, width: 100%)[
  *Summary.* TurboLily (`a6895d2`) runs 4.1–5.5× faster per step than WaterLily 1.12.0 and
  BiotSavartBCs 1.2.0 on one NVIDIA A10 (`:generic` backend), and 4.5–6.3× faster on an NVIDIA GH200
  (`:tiled` backend with PTX cache policies and Hopper Programmatic Dependent Launch) across grids of
  66k to 33.6M cells. Instrumenting every phase of both codes and toggling single optimizations in
  ablation runs splits the saved time into three categories:

  - *Kernel efficiency* — performing the same arithmetic in fewer, fused kernels that move fewer bytes —
    accounts for 79–93 % of the time saved on the A10 and 82–92 % on the GH200 from 4.2M cells up. The
    fused momentum step saves 7.8 of 15.7 ms at 4.2M cells and 59 of 121 ms at 33.6M cells on the A10;
    compressed regular-cell stencils save another 2.2 and 21 ms, split-precision V-cycle fusion
    2.1 and 20 ms, and the Biot-Savart FMM kernel 4.7 and 15 ms.
  - *Algorithmic changes* — skipping work that cannot change the discrete solution — account for
    6–7 % of the time saved with free-slip or Biot-Savart BCs on static grids and 13–19 % with a
    moving body on the A10 (6–7 % static, 8–13 % moving on GH200).
  - *Host gaps* — launch latency and host synchronisation, removed by CUDA graphs, fused norms, and
    device-side scalar updates — account for 1–5 % from 4.2M cells up on the A10 (2–13 % on GH200), but
    32–67 % at 66k cells (38–70 % on GH200).

  Hardware counters (`ncu`) on the GH200 at 33.6M cells explain the physical mechanism: TurboLily cuts
  step-level DRAM traffic by *5.53×* (1744 → 315 B/cell, free-slip BCs) and *5.31×* (1897 → 357 B/cell,
  Biot-Savart BCs), while the `:tiled` backend lifts achieved DRAM bandwidth from 1.38 / 1.32 TB/s
  (`:generic`) to *1.96 / 1.83 TB/s* (65.2 % and 60.6 % of the empirical 3.014 TB/s STREAM triad ceiling).
]

= Question and approach

TurboLily rewrites the WaterLily time step and the BiotSavartBCs pressure projection in hand-written
CUDA kernels while preserving the discretisation, solver tolerances, and adaptive time-step logic. The
README groups changes relative to the reference into algorithmic changes (§1.1–1.5), which skip work that
cannot alter the result, and computational changes (§2.1–2.6), which execute the same arithmetic faster.
An optimization rewrite can achieve its speedup through three mechanisms with distinct engineering
implications:

+ doing *less work* (algorithmic changes that could in principle be ported to the reference);
+ doing the *same work with fewer bytes and fewer kernels* (fusion, compressed stencils, shared-memory
  tiling);
+ *wasting less time on the host* (launch latency, host synchronisation, CUDA graphs).

This report quantifies that split on both the default `:generic` backend (NVIDIA A10) and the
architecture-specialised `:tiled` backend (NVIDIA GH200), and pairs phase attribution with hardware
performance counters (`ncu`) on the GH200 to ground memory traffic, arithmetic intensity, and Roofline
bandwidth utilisation.

= Setup

== Cases, software, and hardware

All attribution runs use the Re = 3700 sphere benchmark: a domain of $n times n/2 times n/2$ cells with
a sphere of diameter $L = n slash 4$ centred at $(n/4, n/4, n/4)$, uniform inflow $U = 1$,
$nu = L slash 3700$, `Float32`, and the QUICK convection scheme, at $n in \{64, 128, 256, 512\}$
(65.5k, 524k, 4.19M, and 33.55M cells). Four configurations are compared:

- *Free-slip BCs*: `WaterLily.Simulation` vs `TurboLily.Simulation` (uniform Dirichlet normal inflow/outflow and zero-Neumann free-slip lateral walls), static body (`remeasure=false`);
- *Biot-Savart BCs*: `BiotSavartBCs.BiotSimulation` vs `TurboLily.BiotSimulation` (unbounded far-field FMM velocity boundaries), static body;
- *moving*: both configurations with the sphere oscillating in $y$ (amplitude $L slash 4$, period 8
  convective times) and `remeasure=true`, at $n = 128$ and $256$.

Every case and grid size starts from a shared developed-flow checkpoint at $t = 3$ convective times.
Across all 12 static and moving cases, both the reference and TurboLily require one V-cycle per
projection and one Biot-Savart update after the first evaluation per projection. Section 7 models how the
speedup changes with more V-cycles per projection.

Two platforms are measured with identical instrumentation (`TurboLily a6895d2`, `WaterLily 1.12.0`,
`BiotSavartBCs 1.2.0`, Julia 1.13.4, `CUDA.jl 6.6.0`, `KernelAbstractions 0.10.9`):

- *NVIDIA A10* (23 GB GDDR6, 600 GB/s peak, `sm_86`, Xeon Gold 6226R host): TurboLily runs on the
  `:generic` backend, matching `TURBOLILY_BACKEND=auto`.
- *NVIDIA GH200* (120 GB HBM3, 4.0 TB/s peak, `sm_90`, Grace CPU): TurboLily runs on `:tiled`, which
  uses `sm_90` PTX cache-policy hints (`gload`/`gstore!`) and Programmatic Dependent Launch (`PDL`).

== Measurements and ledger definition

Each run executes in its own Julia process:

+ *Wall time.* After 20 warm-up steps (JIT compilation and CUDA graph capture), 3 repeats of 30 steps (15
  at $n = 512$) reset to the checkpoint. Wall time per step is the minimum over repeats of the mean step.
+ *Device time per phase.* Under `CUDA.@profile`, each solver phase is bracketed by an NVTX range, and
  every kernel, copy, or memset is assigned to the innermost active range. Profiling added $< 0.6 \%$ to
  TurboLily's `sphere` 512 device sum on the A10, which is scaled proportionally to wall time so host gaps
  are non-negative.
+ *Host gaps* equal wall time minus total device time (GPU idle time caused by launches and host waits).

On the A10, instrumented wall times (`ph`) agree within 1.5 % of unmodified `sim_step!` (`native`). On the
GH200, `TurboLily (:tiled)` captures the entire half-step (`b.step_graphs`) and single-cycle Biot
projection (`b.spec_graphs`) in single outer CUDA graphs (`native`); because a multi-phase CUDA graph
cannot hold inner NVTX boundaries cleanly, `ph` retains single-phase graphs (V-cycles, FMM, `pflow`)
and splits the outer phases. Both `ph` and uninstrumented `native` wall times are reported.

As a traffic proxy on each GPU, figures express device time in *passes*: one full-grid device copy of a
Float32 scalar field (4 B read + 4 B written per cell). One pass measures *0.585 ms* at 33.6M cells on the
A10 (459 GB/s) and *0.086 ms* on the GH200 (3.12 TB/s).

Where multiple optimizations inhabit one phase, ablation runs switch off one optimization at a time while
leaving the rest active (@tab:ablations-def). Every ledger entry is a measured difference in phase device
time, and all items sum identically to $T_"ref" - T_"Turbo"$. Against BiotSavartBCs 1.2 — which already
keeps pressure cumulative, updates vorticity only in the body's bounding box, and re-sums only targets
seeing that box — Biot update differences are priced using the ratio $k$ of a full evaluation in both
codes (@tab:attr reports both orderings).

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    [variant], [TurboLily with ...], [isolates],
    [`nographs`], [V-cycles launched kernel by kernel instead of a CUDA graph], [CUDA graphs (2.3) from other host savings],
    [`noreg`], [regular-cell flags cleared, forcing full $L, D, D^(-1)$ loads everywhere], [compressed stencil (2.2)],
    [`fullfmm`], [full FMM evaluation on every Biot-Savart update], [incremental FMM (within TurboLily)],
    [`fullvort`], [full vorticity on all levels and full FMM on every update], [cost of full vorticity evaluation (prices 1.1)],
    [`notiled`], [`TURBOLILY_BACKEND=generic` on GH200], [net gain of `:tiled`, PTX hints, and PDL (2.6)],
  ),
  caption: [TurboLily ablations switching off a single optimization.],
) <tab:ablations-def>

= Where the time goes (A10, `:generic`)

@fig:breakdown shows the A10 time per step at 4.2M and 33.6M cells. In WaterLily 1.12.0, the momentum step
takes 8.7 of 19.3 ms at 4.2M cells and 66.7 of 148.3 ms at 33.6M cells, followed by the V-cycles (5.15 and
43.4 ms) and `project_source` (`src`: 2.26 and 19.4 ms; in 1.12.0 `project_source` accounts for 13 % of the
step at 33.6M cells). With BiotSavartBCs 1.2.0, `fmm` adds 2.84 ms (10.0 ms) and `vort` adds 0.66 ms
(5.5 ms). TurboLily compresses momentum to 0.95 ms (7.8 ms), V-cycles to 1.28 ms (8.3 ms), and `src` to
0.50 ms (3.5 ms), reducing total step time to 3.64 ms (27.5 ms) for free-slip BCs and 5.74 ms (37.4 ms)
for Biot-Savart BCs.

#figure(image("figures/breakdown.svg", width: 100%), caption: [
  A10 time per step by phase, reference (upper bar) and TurboLily (`:generic`), at 4.2M and 33.6M cells.
]) <fig:breakdown>

#figure(image("figures/shares.svg", width: 100%), caption: [
  A10 phase shares against grid size: top free-slip BCs, bottom Biot-Savart BCs; left reference, right TurboLily.
]) <fig:shares>

@fig:shares shows the same decomposition as fractions of wall time across all sizes. At 66k cells, host
gaps consume 58 % of the free-slip reference (1.02 of 1.77 ms) and 31 % of the Biot-Savart reference
(1.08 of 3.51 ms), versus 17 % (0.05 of 0.32 ms) and 27 % (0.22 of 0.83 ms) for TurboLily. From 4.2M cells
upward, host gaps fall below 4 % in both codes and kernel work sets the step time. In scalar-copy passes
(@fig:passes) at 33.6M cells, a free-slip step drops from 252 to 47 passes (momentum 114 → 13, V-cycles
74 → 14), and a Biot-Savart step drops from 309 to 64 passes (FMM 34 → 8).

#figure(image("figures/passes.svg", width: 100%), caption: [
  A10 device time per phase at 33.6M cells in units of one scalar-copy pass (0.585 ms).
]) <fig:passes>

= Attribution of the time saved (A10, `:generic`)

#figure(image("figures/attribution.svg", width: 100%), caption: [
  Share of A10 time saved per step by category against grid size, with speedups printed above each bar.
]) <fig:attribution>

@fig:attribution and @tab:attr show that kernel efficiency drives 89–93 % of the time saved from 4.2M cells
upward. Separating the `project_source` kernel cost (`src`) from the residual-fusion bookkeeping (`1.4`,
`mg_resid` + `mg_resid_fix`) keeps algorithmic savings cleanly isolated at 6–7 % on static grids and
13–16 % when `measure!` runs every step on a moving body. At 66k cells, reduced host gaps deliver 67 %
of free-slip savings and 32 % of Biot-Savart savings.

#let attrtable(data) = {
  let rows = ()
  for r in data {
    rows += (
      casename.at(r.case), cells(r.n), fmt(r.ref_ms, 2), fmt(r.turbo_ms, 2),
      fmt(float(r.ref_ms) / float(r.turbo_ms), 1) + "×",
      fmt(r.alg, 2), {
        let lo = calc.min(float(r.alg_pct), float(r.alg_refunits_pct))
        let hi = calc.max(float(r.alg_pct), float(r.alg_refunits_pct))
        if fmt(lo, 0) == fmt(hi, 0) { fmt(lo, 0) } else { fmt(lo, 0) + "–" + fmt(hi, 0) }
      },
      fmt(r.kern, 2), fmt(r.kern_pct, 0), fmt(r.host, 2), fmt(r.host_pct, 0),
    )
  }
  table(
    columns: 11,
    align: (left, right, right, right, right, right, right, right, right, right, right),
    table.header(
      [BC], [cells], [ref], [Turbo], [speedup],
      table.cell(colspan: 2)[algorithmic], table.cell(colspan: 2)[kernel eff.], table.cell(colspan: 2)[host],
    ),
    [], [], [ms], [ms], [], [ms], [%], [ms], [%], [ms], [%],
    ..rows,
  )
}
#figure(attrtable(attr), caption: [
  A10 (`:generic`) step time and savings split per category in ms and % of $T_"ref" - T_"Turbo"$. Ranges under
  Biot-Savart algorithmic % span TurboLily- vs reference-kernel pricing.
]) <tab:attr>

What-if isolation (@fig:whatif) confirms that algorithmic savings alone would yield only 1.06–1.08× on
static spheres (1.11–1.25× with moving bodies), whereas kernel and host efficiency alone achieve 4.0–5.0×.
@tab:ledger and @fig:ledger list every individual contribution at 4.2M and 33.6M cells.

#figure(image("figures/whatif.svg", width: 100%), caption: [
  A10 speedup if only algorithmic savings or only kernel and host savings were applied to the reference.
]) <fig:whatif>

#let ledtable(data_led, data_attr) = {
  let order = ("alg", "kern", "host")
  let label = ("alg": "Algorithmic", "kern": "Kernel efficiency", "host": "Host")
  let rows = ()
  for c in order {
    rows.push(table.cell(colspan: 5, text(weight: "bold", label.at(c))))
    for r in data_led.filter(r => r.category == c and r.item != "Other") {
      if r.item == "Measure: band-only rewrite (1.5)" { continue }
      rows += (r.item, fmt(r.sphere_256, 2), fmt(r.sphere_512, 1), fmt(r.biot_256, 2), fmt(r.biot_512, 1))
    }
  }
  let tot(case, n) = {
    let a = data_attr.find(r => r.case == case and r.n == str(n))
    fmt(a.saved, if n == 256 { 2 } else { 1 })
  }
  rows += (table.hline(stroke: 0.5pt), [*Total = $T_"ref" - T_"Turbo"$*], tot("sphere", 256), tot("sphere", 512), tot("biot", 256), tot("biot", 512))
  table(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    table.header([item (README §)], [Slip 4.2M], [Slip 33.6M], [BS 4.2M], [BS 33.6M]),
    ..rows,
  )
}
#figure(ledtable(led, attr), caption: [
  A10 (`:generic`) ledger of time saved per step [ms]. Negative entries occur where the `noreg` pricing
  credits regular-stencil savings in `k_incr_proj*` (+2.0 ms at 33.6M) directly to item 2.2, or where a
  combined Biot update kernel does slightly more work than a boxed reference update.
]) <tab:ledger>

#figure(image("figures/ledger.svg", width: 100%), caption: [
  A10 ledger at 4.2M cells sorted by magnitude. Green: algorithmic; blue: kernel efficiency; orange: host.
]) <fig:ledger>

= Individual changes on A10 (`:generic`)

Times below are per step on the A10 at 4.2M cells (256×128×128), with 33.6M cells (512×256×256) in
parentheses.

== Momentum: one fused kernel per phase (2.1)

The fused momentum step reduces device time from 8.7 to 0.95 ms (66.7 to 7.75 ms), saving 7.76 ms (58.9 ms)
— nearly half of all time saved across both BCs (@fig:momentum). In WaterLily, the interior flux passes of
`conv_diff!` consume 65.5 passes (69.6 at 33.6M) and `BDIM!` consumes 30.5 (34.3) passes because fluxes `Φ`
and intermediate updates traverse DRAM repeatedly. TurboLily evaluates face fluxes from registers, handles
$x$ boundary fluxes in-core, and confines $mu_0, mu_1, V$ reads to narrow band lists (`k_band!` and
`k_shell!`), taking 9.4 (10.1) passes in the core, 0.8 (0.3) in boundary slabs, and 2.7 (1.9) in BDIM
lists. With `BIG_PLANE` block tiling (`32×1×8`), the core retains its ±2-cell halo planes in the A10's 6 MB
L2 cache.

#figure(image("figures/momentum.svg", width: 100%), caption: [
  A10 momentum device time (predictor + corrector) split by kernel group in scalar-copy passes.
]) <fig:momentum>

== Multigrid and compressed stencil (2.2, 2.3)

TurboLily's split-precision `V(1_RBGS, 2_RBGS)` cycle (Float16 level-1 red/black `ϵb/ϵr`, `rb/rr`
coalesced sweeps, Float32 coarse levels, fused prolongation+increment, single-block bottom solver `≤ 2048`
cells, and folded convergence norms) lowers per-V-cycle cost including norms from 2.67 to 0.64 ms (22.3 to
4.13 ms) for free-slip BCs. Disabling regular-cell flags (`noreg`) slows `sphere` by 59.7 % (+2.17 ms) at
4.2M and 72.5 % (+19.9 ms) at 33.6M, saving 2.16 ms (20.6 ms) across V-cycles, source, and velocity
correction. Speculative 1-cycle projection (`k_incr_proj_1c!` / `k_incr_proj_cfl_1c!`) folds the final
V-cycle increment and residual norms directly into velocity correction and CFL. Notice that in @tab:ledger,
the `−1.79 ms` entry in `Velocity correction kernel + CFL` at 33.6M arises solely from accounting: `noreg`
is priced against `correct`, crediting `+1.99 ms` of stencil compression savings in `k_incr_proj*` to
line 2.2 (the actual `correct+cfl` phase speeds up from 8.03 to 7.79 ms). Launching V-cycles kernel by
kernel (`nographs`) adds 0.06–0.23 ms/step, which equals 26–28 % of the step at 66k cells and under 3 % from
4.2M cells up.

== Projection bookkeeping (1.3, 1.4, 1.6, 2.3)

Solving for physical pressure instead of multiplying/dividing by $Delta t$ saves 0.33 ms (2.64 ms). Computing
$"div" u - L nabla p$ directly in `k_resid_src!` without materialising `z` saves 1.53 ms (12.3 ms) against
WaterLily 1.12's `project_source` kernel, and folding residual evaluation and early-exit mean correction
(`k_fix_r!`) removes `mg_resid` + `mg_resid_fix`, saving another 0.65 ms (4.96 ms).

== Biot-Savart updates (1.1, 1.2, 2.4)

#figure(image("figures/biot_calls.svg", width: 100%), caption: [
  A10 device time per call of vorticity and FMM evaluations (first evaluation, later update, and `fullvort`
  ablation).
]) <fig:biotcalls>

@fig:biotcalls compares per-call vorticity and FMM cost against BiotSavartBCs 1.2:

- *FMM kernel (2.4).* Splitting source $x$-lines around the near-field hole, using `rsqrt_approx`, and
  assigning multiple lanes per coarse target cuts a full FMM call from 2.15 to 0.37 ms (8.74 to 2.16 ms),
  saving 4.72 ms (15.1 ms) per step.
- *Layer-only level-1 vorticity (1.1).* Computing curl only in the boundary layer on level 1 and fusing
  level-2 curl restriction (`k_curl_restrict!`) cuts the first vorticity call from 0.65 ms (`fullvort` in
  TurboLily kernels) to 0.33 ms (from 4.5 to 2.3 ms), saving 0.69 ms (4.56 ms).
- *Incremental updates vs BiotSavartBCs 1.2.* Since BiotSavartBCs 1.2 already uses cumulative pressure,
  body-box vorticity refreshes, and visible-target updates, the algorithmic incremental items (`Δω` and
  affected-cell lists) are within 0.08–0.24 ms of zero. Turning them off inside TurboLily (`fullfmm`,
  `fullvort`), however, slows `biot` by 9.2 % and 33.1 % at 33.6M cells (@tab:abl).
- *Boundary-only norms and flux fix (1.2).* Updating $L_1, L_infinity$ and net flux exclusively from
  boundary-adjacent cells saves 0.37 ms (2.05 ms) and eliminates global reductions after each FMM update.

== Moving body: band-only `measure!` (1.5)

For an oscillating sphere at 4.2M cells, `measure! + update!` takes 2.35 ms (free-slip BCs) and 2.76 ms
(Biot-Savart BCs) in the reference versus 0.57 ms and 0.56 ms in TurboLily — saving 1.78 ms (`4.1×`) and
2.20 ms (`4.9×`) by evaluating pure SDFs (`fast_sdf`), updating only changed-band cells, and tracking
`DirtyBox` dirty slices across `update!(::TPoisson)`.

== Host launches, synchronisation, and CUDA graphs

On the A10, WaterLily issues 286–352 kernels and 9 `dtoh` copies per step with free-slip BCs (BiotSavartBCs
308–428 kernels, 13 `dtoh`); TurboLily reduces host launches to 28–32 (62–100 kernels via V-cycle CUDA graphs)
and 2 `dtoh` driver-blocked waits (`67–82` launches and `7` `dtoh` with Biot-Savart BCs), cutting host idle time
at 66k cells from 1.02–1.08 ms to 0.05–0.22 ms.

#let launchtable(data) = {
  let rows = ()
  for r in data.filter(r => r.case == "sphere" or r.case == "biot") {
    rows += (
      casename.at(r.case), cells(r.n), fmt(r.ref_launch, 0), fmt(r.turbo_launch, 0), fmt(r.turbo_kern, 0),
      fmt(r.ref_sync, 0), fmt(r.turbo_sync, 0), fmt(r.ref_idle, 2), fmt(r.turbo_idle, 2),
    )
  }
  table(
    columns: 9,
    align: (left,) + (right,) * 8,
    table.header(
      [BC], [cells], table.cell(colspan: 3)[host launches], table.cell(colspan: 2)[host waits],
      table.cell(colspan: 2)[host gaps [ms]],
    ),
    [], [], [ref], [Turbo], [(kernels)], [ref], [Turbo], [ref], [Turbo],
    ..rows,
  )
}
#figure(launchtable(summ), caption: [
  A10 per-step host launches (a CUDA graph counts once; "kernels" includes replayed graph kernels), host
  waits (`dtoh`), and host gaps (wall − device time).
]) <tab:launch>

= GH200 (`:tiled`, PTX cache policies, and `sm_90` PDL) attribution

On NVIDIA Grace Hopper (`sm_90`, 4.0 TB/s HBM3, 50 MB L2), host launch overhead scales much higher relative
to kernel duration than on the A10 (one copy pass at 33.6M cells is just 0.086 ms vs 0.585 ms), and
default `:generic` kernels leave substantial HBM3 bandwidth untapped. TurboLily's `:tiled` backend (2.6)
closes that gap:

- *Vectorised & z-marching kernels:* `k_momc_tiled!` marches `(32, 8)` tiles in $z$ while holding a 3-plane
  velocity ring in registers and shifting $x$-fluxes via warp shuffles; `k_vgs_sp4x_tiled!` packs 4-wide
  `Float16` loads/stores on level 1 (`k_vgs_sp2x_tiled!` on small `nx_half`); `k_resid_biot_zring_tiled!`
  keeps a z-ring; `k_interact_all_faces!` holds target quads in shared memory using precomputed FMM weight
  tables `Wa`/`Wb`; and `k_curl_restrict_u_tiled!` processes vorticity in a single $z$-plane sweep.
- *PTX cache policies & PDL (`src/tiled/ptx.jl`):* on `sm_80+`/`sm_90+`, streaming loads/stores emit PTX
  non-allocating / evict-first cache hints (`gload`/`gstore!`), and on `sm_90+` `launch_pdl` issues
  `griddepcontrol.wait` / `.launch_dependents` so back-to-back kernels overlap grid tail and head scheduling.
- *Whole-halfstep CUDA graphs (`native`):* on `:tiled`, `b.step_graphs` (`mom_halfstep_spec!`) and
  `b.spec_graphs` (`biot_1c_spec!`) capture momentum, boundary conditions, residual source, V-cycle, and
  projection together from a scalar parameter buffer (`k_set_flow_params!`), saving an extra 0.03–0.19 ms
  on uninstrumented `native` runs compared to `ph` (35.74 → 5.55 ms on `sphere` 512, 6.44×; 42.18 → 6.78 ms
  on `biot` 512, 6.22×).

#figure(image("figures/gh200_breakdown.svg", width: 100%), caption: [
  GH200 time per step by phase (`:tiled` vs reference) at 4.2M and 33.6M cells.
]) <fig:ghbreakdown>

#figure(image("figures/gh200_tiled_ablation.svg", width: 100%), caption: [
  Speedup of `:tiled` (`ph` and uninstrumented `native` with whole-halfstep graphs) over `:generic`
  (`notiled`) on the GH200 across grid sizes.
]) <fig:ghtiled>

@fig:ghbreakdown, @fig:ghtiled, @fig:ghattr, and @tab:ghattr summarise the GH200 attribution. Switching
from `:generic` (`notiled`) to `:tiled` cuts step time by +30.1 % on `sphere` 512 (7.47 → 5.74 ms `ph`,
5.55 ms `native`), +38.4 % on `biot` 512 (9.64 → 6.96 ms `ph`, 6.78 ms `native`), +34.4 % on `biot` 256
(2.22 → 1.65 ms), and +32.6 % on `biot-moving` 256 (2.68 → 2.02 ms). Across 33.6M cells, kernel efficiency
still dominates at 91.0–92.4 % of the 30.2–36.1 ms saved per step, with algorithmic savings at 5.7–7.0 %
and host gaps at 1.9–2.0 % (rising to 38–70 % at 66k cells).

#figure(image("figures/gh200_attribution.svg", width: 100%), caption: [
  Share of GH200 time saved per step by category against grid size (`:tiled` `ph`).
]) <fig:ghattr>

#figure(attrtable(gh_attr), caption: [
  GH200 (`:tiled` `ph`) step time and attribution split across all 12 cases. On uninstrumented `native`
  runs with outer half-step graphs, `sphere` 512 is 5.55 ms (6.44×) and `biot` 512 is 6.78 ms (6.22×).
]) <tab:ghattr>

= Roofline, memory bandwidth utilisation, and arithmetic intensity (GH200)

To separate data-movement reductions from hardware bandwidth saturation directly, all kernels of one full
step were profiled with Nsight Compute (`ncu`) on the GH200 at $512 times 256 times 256$ (33.55M cells) for
both `sphere` and `biot` across `WaterLily 1.12`/`BiotSavartBCs 1.2`, `TurboLily (:generic)`, and
`TurboLily (:tiled)`. Because NCU serialises launches and injects counter replay overhead, hardware device
speedups are evaluated strictly from `ncu` kernel durations while unprofiled step times (`unprof_ms`) are
reported alongside for reference. Empirical memory ceilings measured on the same GH200 (`scripts/speedup-attribution/stream_bw.jl`,
268M Float32 elements) give *3.014 TB/s* for STREAM triad (`12 B/elem`), *2.379 TB/s* for a scalar kernel
copy, and *3.266 TB/s* for `CUDA.copyto!`, compared to the hardware HBM3 limit of *3.963–4.03 TB/s*
reported by NCU (`~66.9 TFLOP/s` FP32 peak, yielding an empirical STREAM ridge point at *22.2 FLOP/B*).

For any simulation step, total device speedup factors exactly into traffic reduction times achieved
bandwidth ratio:
$ frac(t_"dev, ref", t_"dev, TL") = frac("Bytes"_"DRAM, ref", "Bytes"_"DRAM, TL") times frac("BW"_"DRAM, TL", "BW"_"DRAM, ref") . $

#let rftable = {
  let rfcase = ("sphere": "Slip", "biot": "BS")
  let rflabel = (
    "WaterLily 1.12": "Ref (WL 1.12)", "BiotSavartBCs 1.2": "Ref (BSBC 1.2)",
    "TurboLily (:generic)": "TL :generic", "TurboLily (:tiled)": "TL :tiled",
  )
  let rows = ()
  for r in rf_sum {
    rows += (
      rfcase.at(r.case), rflabel.at(r.label),
      fmt(r.unprof_ms, 2), fmt(r.ncu_ms, 2),
      fmt(r.dram_GB, 2), fmt(r.bytes_per_cell, 1),
      fmt(r.ai_dram, 2), fmt(r.dram_TBps, 3),
      fmt(r.pct_stream, 1) + "%", fmt(r.l2_hit_pct, 1) + "%",
      fmt(r.traffic_vs_ref, 2) + "×", fmt(r.bw_vs_ref, 2) + "×",
      fmt(r.ncu_speedup, 2) + "×",
    )
  }
  set text(size: 8.6pt)
  table(
    columns: 13,
    inset: (x: 3pt, y: 2.5pt),
    align: (left, left) + (right,) * 11,
    table.header(
      [BC], [code], [wall], [ncu], [DRAM], [B/cell], [AI], [BW], [STREAM], [L2 hit],
      [traffic], [BW], [ncu],
    ),
    [], [], [ms], [ms], [GB], [], [FLOP/B], [TB/s], [%], [%], [cut], [ratio], [speedup],
    ..rows,
  )
}
#figure(rftable, caption: [
  GH200 hardware-counter step totals at 512×256×256 (33.55M cells, Nsight Compute). Every row satisfies
  `ncu_speedup = traffic_cut × bw_ratio` identically. Unprofiled (`wall`) includes host/graph effects.
]) <tab:roofsum>

#figure(image("figures/gh200_roofline.svg", width: 100%), caption: [
  GH200 empirical Roofline (top-level steps as large markers, dominant kernels as small points, trajectory
  arrows from Reference → `:generic` → `:tiled` for `momc`, `vgs`, and `fmm`). Empirical STREAM triad =
  3.014 TB/s, HW HBM3 peak = 3.963 TB/s, FP32 peak = 66.9 TFLOP/s.
]) <fig:roofline>

#figure(image("figures/gh200_bw_traffic.svg", width: 100%), caption: [
  Step-level DRAM & L2 traffic per cell (left) and achieved DRAM bandwidth as % of STREAM triad (right) on
  GH200 at 33.55M cells.
]) <fig:bwtraffic>

@tab:roofsum, @fig:roofline, and @fig:bwtraffic reveal two distinct mechanisms behind TurboLily's GH200
gain:

+ *Massive traffic collapse (5.15–5.74× fewer DRAM bytes/cell).* WaterLily moves *1744 B/cell* (58.5 GB)
  per step on `sphere` and BiotSavartBCs moves *1897 B/cell* (63.7 GB) on `biot`. TurboLily `:generic`
  already slashes DRAM traffic to *303.9 B/cell* (`5.74×` less) and *368.5 B/cell* (`5.15×` less), while
  L2 traffic drops 4.1× (`2197 → 538 B/cell`) and L1 traffic drops 2.1×. That raises DRAM arithmetic
  intensity from `0.43 → 2.98 FLOP/B` (`sphere`) and `0.79 → 2.90 FLOP/B` (`biot`). Notice `:generic` runs
  at slightly lower aggregate DRAM bandwidth than the reference (`1.38 vs 1.70 TB/s`), because evaluating
  un-stored fluxes twice (`904 FLOP/cell` vs `749`) makes `k_momc` issue-bound and stalls un-vectorized
  FP16/stencil kernels on memory scoreboards.
+ *Bandwidth & L2 recovery via `:tiled` (+38–43 % higher achieved DRAM BW).* With essentially the same DRAM
  bytes (`315 B/cell` on `sphere`, `357 B/cell` on `biot`), `:tiled` eliminates redundant FP32 work in
  momentum via warp-shuffles and FMM weight tables (`904 → 609 FLOP/cell` on `sphere`, `1070 → 717` on
  `biot`), cuts L2 traffic a further 21–22 % (`538 → 425 B/cell`), and lifts aggregate DRAM bandwidth from
  45.7 % to *65.2 % of STREAM* on `sphere` (`1.964 TB/s`, *1.425×* over `:generic`) and from 43.9 % to
  *60.6 % of STREAM* on `biot` (`1.826 TB/s`, *1.381×* over `:generic`).

#let rfkerntable = {
  let rfcase = ("sphere": "Slip", "biot": "BS")
  let pick = (
    ("sphere", "ref", "WL scalar L1 op"),
    ("sphere", "ref", "WL conv_diff! (flux)"),
    ("sphere", "ref", "WL conv_diff! (accum)"),
    ("sphere", "generic", "k_momc"),
    ("sphere", "generic", "k_resid_src"),
    ("sphere", "generic", "k_vgs_sp"),
    ("sphere", "tiled", "k_momc_tiled"),
    ("sphere", "tiled", "k_incr_proj_tiled"),
    ("sphere", "tiled", "k_vgs_sp4x_tiled"),
    ("sphere", "tiled", "k_resid_src_tiled"),
    ("sphere", "tiled", "k_cfl_tiled"),
    ("biot", "ref", "BSBC fmmBC! (FMM)"),
    ("biot", "generic", "k_interact"),
    ("biot", "tiled", "k_interact_all_faces"),
    ("biot", "tiled", "k_resid_biot_zring_tiled"),
  )
  let rows = ()
  for (cs, im, kn) in pick {
    let r = rf_kern.find(x => x.case == cs and x.impl == im and x.kernel == kn)
    if r == none { continue }
    rows += (
      rfcase.at(cs), if im == "ref" { "ref" } else { ":" + im }, raw(kn), fmt(r.calls, 0),
      fmt(r.ms, 3), fmt(r.dram_GB, 2), fmt(r.ai_dram, 2),
      fmt(r.dram_TBps, 3), fmt(r.pct_stream, 1) + "%", fmt(r.l2_hit_pct, 1) + "%", fmt(r.regs, 0),
    )
  }
  set text(size: 8.2pt)
  table(
    columns: (auto, auto, 1fr, auto, auto, auto, auto, auto, auto, auto, auto),
    inset: (x: 3pt, y: 2.3pt),
    align: (left, left, left) + (right,) * 8,
    table.header([BC], [bk], [kernel], [calls], [time [ms]], [DRAM [GB]], [AI], [BW [TB/s]], [STREAM], [L2 hit], [regs]),
    ..rows,
  )
}
#figure(rfkerntable, caption: [
  Selected GH200 kernel counters at 512×256×256 (`data/speedup-attribution/gh200_roofline_kernels.csv`).
]) <tab:roofkern>

@tab:roofkern illustrates these gains kernel by kernel:
- *Bandwidth saturation in streaming Poisson kernels:* `k_resid_src_tiled` reaches *2.710 TB/s (89.9 % STREAM)*,
  `k_resid_biot_zring_tiled` reaches *2.600 TB/s (86.3 %)*, `k_incr_proj_tiled` hits *2.484 TB/s (82.4 %)*,
  `k_cfl_tiled` hits *3.228 TB/s (107.1 % STREAM)*, and `Float16x4`-vectorized `k_vgs_sp4x_tiled` climbs from
  `52.3 %` (`k_vgs_sp`) to *71.6 % STREAM* (`0.806 → 0.587 ms` over 8 sweeps).
- *Momentum core transformation (`conv_diff!` → `k_momc` → `k_momc_tiled`):* WaterLily splits interior
  convection-diffusion across 42 `conv_diff!` launches taking 15.16 ms (`18.2 GB` DRAM traffic). `:generic`
  `k_momc` drops traffic 8.4× (`2.17 GB`) and cuts time to 1.98 ms, while `:tiled` `k_momc_tiled` halves L2
  traffic (`5.68 → 2.85 GB`) via warp-shuffled $x$-fluxes and reaches 1.29 ms (`1.60 TB/s`, 40 regs).
- *Compute-bound FMM (`fmmBC!` → `k_interact` → `k_interact_all_faces`):* the BiotSavartBCs FMM sum (`3.67 ms`,
  `0.34 TB/s`) is compute-bound inside `1/r³` loops (`17.3 FLOP/B`); TurboLily's `:generic` `k_interact` (`64.0 FLOP/B`,
  24 calls) cuts it to `1.089 ms`, and `:tiled` `k_interact_all_faces` merges faces with precomputed `Wa`/`Wb`
  tables (`25.9 FLOP/B`, `8.98 TFLOP/s`) to finish the step's far-field FMM in *0.255 ms* (plus `0.055 ms` in
  `k_interact` on coarse levels) — a *11.8×* kernel speedup.

= Sensitivity to the number of iterations

All cases above needed one V-cycle per projection. Because a V-cycle speeds up by 5.2–5.4× on the A10
(4.7–5.2× on GH200) while momentum speeds up by 8.6–12.9×, flows needing more V-cycles per projection see a
moderately lower speedup. Adding measured per-V-cycle device costs linearly yields @tab:sens: even at 8
V-cycles per projection, TurboLily retains *3.9–5.4×* on the A10 and *3.7–5.6×* on the GH200.

#figure(
  table(
    columns: 8,
    align: (left, left, right, right, right, right, right, right),
    table.header([GPU], [BC], [cells], [per V-cycle ref / Turbo [ms]], [1], [2], [4], [8]),
    [A10], [Free-slip], [4.2M], [2.67 / 0.64], [5.30×], [5.00×], [4.71×], [4.48×],
    [A10], [Free-slip], [33.6M], [22.28 / 4.13], [5.40×], [5.40×], [5.40×], [5.40×],
    [A10], [Biot-Savart], [4.2M], [2.65 / 0.77], [4.69×], [4.43×], [4.14×], [3.88×],
    [A10], [Biot-Savart], [33.6M], [22.27 / 5.13], [4.85×], [4.74×], [4.62×], [4.51×],
    [GH200], [Free-slip], [4.2M], [0.63 / 0.19], [4.74×], [4.38×], [4.01×], [3.70×],
    [GH200], [Free-slip], [33.6M], [4.09 / 0.88], [6.27×], [5.89×], [5.50×], [5.18×],
    [GH200], [Biot-Savart], [4.2M], [0.63 / 0.18], [5.30×], [5.00×], [4.63×], [4.27×],
    [GH200], [Biot-Savart], [33.6M], [4.09 / 0.79], [6.18×], [6.00×], [5.79×], [5.59×],
  ),
  caption: [Estimated speedup at 1, 2, 4, and 8 V-cycles per projection (measured at 1 V-cycle).],
) <tab:sens>

= Ablations

@tab:abl lists every A10 ablation run (`data/speedup-attribution/gh200_ablations.csv` holds the full 36-run GH200 set). Graphs
govern small grids (66k), compressed stencils govern large grids (4.2M–33.6M), and incremental vorticity
governs medium and large Biot-Savart grids.

#let abltable = {
  let rows = ()
  for r in abl {
    let sg = if float(r.dwall) >= 0 { "+" } else { "" }
    rows += (casename.at(r.case), cells(r.n), raw(r.variant), fmt(r.wall, 2), sg + fmt(r.dwall, 2), sg + fmt(r.dwall_pct, 1) + " %")
  }
  table(
    columns: 6,
    align: (left, right, left, right, right, right),
    table.header([BC], [cells], [variant], [step [ms]], [Δ [ms]], [Δ]),
    ..rows,
  )
}
#figure(abltable, caption: [
  A10 (`:generic`) ablations switching off a single optimization against full TurboLily.
]) <tab:abl>

= Limitations

- *One benchmark geometry.* All attribution and Roofline runs use a sphere ($L = n slash 4$); body-band
  fractions and boundary-to-volume ratios differ on thinner obstacles or elongated domains.
- *Single-V-cycle flows.* Multi-cycle flows shift weight from momentum toward the V-cycles (@tab:sens).
- *Accounting classification.* Following the README, face-list BDIM (1.6) and compressed stencils (2.2) sit
  under kernel efficiency rather than algorithmic, though both avoid touching interior identity cells.
- *NCU serialisation.* Hardware counter collection disables concurrent graph overlap across phases and adds
  per-launch replay latency (`ncu_ms < unprof_ms`); Roofline ratios therefore compare strictly on `ncu_ms`.

= Reproduction

Attribution and Roofline scripts live under `scripts/speedup-attribution/`: its `Project.toml` pins
`WaterLily 1.12.0` (`58ca859`), `BiotSavartBCs 1.2.0`, `CUDA.jl 6.6.0`, and `KernelAbstractions 0.10.9`
with local `TurboLily` (`a6895d2`); `scripts/analysis/` holds the CPU-only plotting environment
(`CairoMakie`, `DataFrames`, and `JLD2`). Tables and summary text are written to
`data/speedup-attribution/`. Run from the repository root:

```sh
julia --project=scripts/speedup-attribution -e 'using Pkg; Pkg.instantiate()'
bash scripts/speedup-attribution/run_all.sh 0 1
bash scripts/speedup-attribution/run_roofline.sh 0
julia --project=scripts/analysis scripts/speedup-attribution/analysis.jl a10 > data/speedup-attribution/numbers_a10.txt
julia --project=scripts/analysis scripts/speedup-attribution/analysis.jl gh200 > data/speedup-attribution/numbers_gh200.txt
julia --project=scripts/analysis scripts/speedup-attribution/roofline_analysis.jl
typst compile --root . papers/speedup-attribution.typ
```
