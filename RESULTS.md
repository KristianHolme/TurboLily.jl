# Benchmarks

> The benchmark results reported in the manuscript were produced at tag `paper-results-a6895d2` (`git checkout paper-results-a6895d2`).

## Paper benchmarks (`a6895d2`)

GPU cases of [WaterLily-Benchmarks](https://github.com/WaterLily-jl/WaterLily-Benchmarks)
(`src/cases.jl` at f6034df) in 3D, each case in its own process from a developed-flow checkpoint,
a warm-up of at least 50 steps and 2 s, then 5 runs of 25 steps each reset to the checkpoint for
standard cases (5 consecutive 20-step runs without intermediate checkpoint reset for refined grids).
The time is the minimum over the runs of the mean step; refined cases scale checkpoints
(`scale = 2`–`4`) to test grids up to 509.6M cells. Reference: `WaterLily` `main` (`58ca859`) and
`BiotSavartBCs` `1.2.0` (`TURBOLILY_BACKEND=auto`); Float32, Julia 1.13.4, CUDA.jl 6.6.0,
KernelAbstractions 0.10.9. The reference times are the 2026-12-05 runs (Olivia reference jobs
started 2026-12-06 CET / 2026-12-05 UTC), in which reference and TurboLily ran back to back in the
same job; TurboLily was re-measured on 2026-12-07 for `a6895d2`, on the same GPU model but not
the same unit (standard: GH200 `gpu-1-19` → `gpu-1-90`, A100 SXM4 `gpu-12-2` → `gpu-12-8`;
refined grids: GH200 `gpu-1-52` → `gpu-1-31`, A100 SXM4 `gpu-12-3` → `gpu-12-2`). The reference code did not change between the dates, so its
times are reused; repeated reference jobs on the same GPU model agree within about 1% on grids
of 2M cells and up, and within 2–7% on the smallest grids. `TurboLily.BiotSimulation` does
not support periodic directions, so `cylinder-biotsavart` has reference times only.

Over all 17 standard case sizes, refined larger grids, 6-case `tiled` / `generic` backend A/B (5 standard cases plus 1 refined case, `sphere-biotsavart:5`), and full-suite `tiled` / `generic` comparisons (see sections below):

| GPU | backend (`:auto`) | 17-case speedup range | 17-case geometric mean | refined grids | refined speedup range | refined geometric mean | `tiled` / `generic` (6 cases) | full `tiled` / `generic` (17 std / refined) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GH200 96 GB | `:tiled` | 3.24–9.33× | 5.35× | 13 (4.2M–509.6M) | 5.13–7.03× | 6.29× | 1.323× | 1.173× / 1.357× |
| A100 80 GB PCIe | `:tiled` | 3.21–10.00× | 5.06× | 11 (4.2M–151.0M) | 4.50–6.20× | 5.49× | 1.278× | — (queued) |
| A100 80 GB SXM4 | `:tiled` | 3.04–8.08× | 4.53× | 11 (4.2M–151.0M) | 4.50–6.36× | 5.54× | 1.279× | 1.158× / 1.322× |
| A10 23 GB | `:generic` | 3.23–7.34× | 4.81× | 7 (4.2M–67.1M) | 4.40–5.33× | 4.84× | 0.990× | 1.008× / — |

### GH200 96 GB (`a6895d2`, standard)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 1.51 | 0.26 | 5.8× | 5.7 | 1.0 |
| tgv | 7 | 2.1M | 3.49 | 0.63 | 5.5× | 1.7 | 0.3 |
| tgv | 8 | 16.8M | 18.43 | 2.84 | 6.5× | 1.1 | 0.2 |
| tgv-periodic | 6 | 262k | 2.38 | 0.26 | 9.3× | 9.1 | 1.0 |
| tgv-periodic | 7 | 2.1M | 4.50 | 0.62 | 7.3× | 2.1 | 0.3 |
| sphere | 3 | 295k | 1.71 | 0.31 | 5.5× | 5.8 | 1.0 |
| sphere | 4 | 2.4M | 3.77 | 0.71 | 5.3× | 1.6 | 0.3 |
| sphere | 5 | 18.9M | 20.27 | 3.01 | 6.7× | 1.1 | 0.2 |
| sphere-biotsavart | 3 | 295k | 3.04 | 0.59 | 5.1× | 10.3 | 2.0 |
| sphere-biotsavart | 4 | 2.4M | 5.95 | 1.11 | 5.4× | 2.5 | 0.5 |
| cylinder | 4 | 442k | 3.54 | 0.66 | 5.3× | 8.0 | 1.5 |
| cylinder | 5 | 3.5M | 7.08 | 1.52 | 4.6× | 2.0 | 0.4 |
| cylinder-biotsavart | 4 | 442k | 8.37 | — | — | 18.9 | — |
| cylinder-biotsavart | 5 | 3.5M | 10.46 | — | — | 3.0 | — |
| donut | 5 | 66k | 1.88 | 0.34 | 5.5× | 28.7 | 5.2 |
| donut | 6 | 524k | 2.12 | 0.40 | 5.3× | 4.0 | 0.8 |
| jelly-biotsavart | 5 | 131k | 4.55 | 1.39 | 3.3× | 34.7 | 10.6 |
| jelly-biotsavart | 6 | 1.0M | 6.57 | 2.03 | 3.2× | 6.3 | 1.9 |
| jelly-biotsavart | 7 | 8.4M | 18.55 | 4.57 | 4.1× | 2.2 | 0.5 |

### A100 80 GB PCIe (`a6895d2`, standard)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.11 | 0.38 | 5.5× | 8.0 | 1.5 |
| tgv | 7 | 2.1M | 5.17 | 1.06 | 4.9× | 2.5 | 0.5 |
| tgv | 8 | 16.8M | 29.05 | 5.29 | 5.5× | 1.7 | 0.3 |
| tgv-periodic | 6 | 262k | 3.53 | 0.35 | 10.0× | 13.5 | 1.3 |
| tgv-periodic | 7 | 2.1M | 6.77 | 0.96 | 7.0× | 3.2 | 0.5 |
| sphere | 3 | 295k | 2.28 | 0.45 | 5.1× | 7.7 | 1.5 |
| sphere | 4 | 2.4M | 5.56 | 1.19 | 4.7× | 2.4 | 0.5 |
| sphere | 5 | 18.9M | 32.40 | 5.54 | 5.8× | 1.7 | 0.3 |
| sphere-biotsavart | 3 | 295k | 4.20 | 0.84 | 5.0× | 14.2 | 2.9 |
| sphere-biotsavart | 4 | 2.4M | 8.80 | 1.82 | 4.8× | 3.7 | 0.8 |
| cylinder | 4 | 442k | 4.75 | 0.95 | 5.0× | 10.7 | 2.1 |
| cylinder | 5 | 3.5M | 10.32 | 2.43 | 4.2× | 2.9 | 0.7 |
| cylinder-biotsavart | 4 | 442k | 11.43 | — | — | 25.8 | — |
| cylinder-biotsavart | 5 | 3.5M | 15.24 | — | — | 4.3 | — |
| donut | 5 | 66k | 2.40 | 0.43 | 5.6× | 36.7 | 6.5 |
| donut | 6 | 524k | 3.00 | 0.60 | 5.0× | 5.7 | 1.1 |
| jelly-biotsavart | 5 | 131k | 6.37 | 1.79 | 3.6× | 48.6 | 13.7 |
| jelly-biotsavart | 6 | 1.0M | 9.47 | 2.95 | 3.2× | 9.0 | 2.8 |
| jelly-biotsavart | 7 | 8.4M | 29.34 | 7.58 | 3.9× | 3.5 | 0.9 |

### A100 80 GB SXM4 (`a6895d2`, standard)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.27 | 0.46 | 5.0× | 8.7 | 1.7 |
| tgv | 7 | 2.1M | 5.12 | 1.21 | 4.2× | 2.4 | 0.6 |
| tgv | 8 | 16.8M | 28.30 | 5.16 | 5.5× | 1.7 | 0.3 |
| tgv-periodic | 6 | 262k | 3.45 | 0.43 | 8.1× | 13.2 | 1.6 |
| tgv-periodic | 7 | 2.1M | 6.62 | 1.11 | 6.0× | 3.2 | 0.5 |
| sphere | 3 | 295k | 2.23 | 0.54 | 4.1× | 7.6 | 1.8 |
| sphere | 4 | 2.4M | 5.46 | 1.36 | 4.0× | 2.3 | 0.6 |
| sphere | 5 | 18.9M | 31.47 | 5.37 | 5.9× | 1.7 | 0.3 |
| sphere-biotsavart | 3 | 295k | 4.13 | 1.00 | 4.1× | 14.0 | 3.4 |
| sphere-biotsavart | 4 | 2.4M | 8.70 | 1.95 | 4.5× | 3.7 | 0.8 |
| cylinder | 4 | 442k | 4.63 | 1.06 | 4.4× | 10.5 | 2.4 |
| cylinder | 5 | 3.5M | 10.14 | 2.40 | 4.2× | 2.9 | 0.7 |
| cylinder-biotsavart | 4 | 442k | 11.33 | — | — | 25.6 | — |
| cylinder-biotsavart | 5 | 3.5M | 15.23 | — | — | 4.3 | — |
| donut | 5 | 66k | 2.37 | 0.51 | 4.6× | 36.1 | 7.8 |
| donut | 6 | 524k | 3.19 | 0.70 | 4.5× | 6.1 | 1.3 |
| jelly-biotsavart | 5 | 131k | 6.31 | 2.08 | 3.0× | 48.2 | 15.8 |
| jelly-biotsavart | 6 | 1.0M | 9.36 | 2.95 | 3.2× | 8.9 | 2.8 |
| jelly-biotsavart | 7 | 8.4M | 29.04 | 7.53 | 3.9× | 3.5 | 0.9 |

### A10 (`a6895d2`, standard)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.21 | 0.47 | 4.7× | 8.4 | 1.8 |
| tgv | 7 | 2.1M | 9.72 | 1.84 | 5.3× | 4.6 | 0.9 |
| tgv | 8 | 16.8M | 66.85 | 12.60 | 5.3× | 4.0 | 0.8 |
| tgv-periodic | 6 | 262k | 3.29 | 0.45 | 7.3× | 12.6 | 1.7 |
| tgv-periodic | 7 | 2.1M | 10.88 | 1.70 | 6.4× | 5.2 | 0.8 |
| sphere | 3 | 295k | 2.49 | 0.56 | 4.4× | 8.4 | 1.9 |
| sphere | 4 | 2.4M | 10.62 | 2.04 | 5.2× | 4.5 | 0.9 |
| sphere | 5 | 18.9M | 76.88 | 14.40 | 5.3× | 4.1 | 0.8 |
| sphere-biotsavart | 3 | 295k | 4.44 | 1.16 | 3.8× | 15.1 | 3.9 |
| sphere-biotsavart | 4 | 2.4M | 15.42 | 3.39 | 4.6× | 6.5 | 1.4 |
| cylinder | 4 | 442k | 5.32 | 1.06 | 5.0× | 12.0 | 2.4 |
| cylinder | 5 | 3.5M | 20.27 | 4.21 | 4.8× | 5.7 | 1.2 |
| cylinder-biotsavart | 4 | 442k | 11.44 | — | — | 25.9 | — |
| cylinder-biotsavart | 5 | 3.5M | 25.54 | — | — | 7.2 | — |
| donut | 5 | 66k | 2.19 | 0.41 | 5.4× | 33.5 | 6.2 |
| donut | 6 | 524k | 3.89 | 0.77 | 5.0× | 7.4 | 1.5 |
| jelly-biotsavart | 5 | 131k | 5.89 | 1.82 | 3.2× | 45.0 | 13.9 |
| jelly-biotsavart | 6 | 1.0M | 13.60 | 3.91 | 3.5× | 13.0 | 3.7 |
| jelly-biotsavart | 7 | 8.4M | 63.47 | 16.13 | 3.9× | 7.6 | 1.9 |

### GH200 96 GB (`a6895d2`, 13 refined grids)

| case | scale | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| donut:7 | 2 | 4.2M | 5.55 | 1.04 | 5.3× | 1.32 | 0.25 | 0.5 |
| tgv-periodic:8 | 2 | 16.8M | 19.39 | 2.76 | 7.0× | 1.16 | 0.17 | 2.1 |
| sphere-biotsavart:5 | 2 | 18.9M | 24.43 | 3.74 | 6.5× | 1.29 | 0.20 | 2.4 |
| cylinder:6 | 2 | 28.3M | 32.47 | 5.82 | 5.6× | 1.15 | 0.20 | 3.5 |
| donut:8 | 4 | 33.6M | 33.94 | 5.38 | 6.3× | 1.01 | 0.16 | 4.1 |
| sphere-2p5:4 | 2.5 | 36.9M | 36.82 | 5.62 | 6.5× | 1.00 | 0.15 | 4.5 |
| sphere-3:4 | 3 | 63.7M | 62.50 | 9.54 | 6.6× | 0.98 | 0.15 | 7.8 |
| sphere-biotsavart-3:4 | 3 | 63.7M | 73.14 | 11.03 | 6.6× | 1.15 | 0.17 | 7.9 |
| jelly-biotsavart:8 | 2 | 67.1M | 99.41 | 19.38 | 5.1× | 1.48 | 0.29 | 8.3 |
| tgv:9 | 2 | 134.2M | 132.14 | 20.26 | 6.5× | 0.98 | 0.15 | 16.2 |
| sphere:6 | 2 | 151.0M | 147.15 | 21.89 | 6.7× | 0.97 | 0.14 | 18.3 |
| sphere-biotsavart:6 | 4 | 151.0M | 162.66 | 25.01 | 6.5× | 1.08 | 0.17 | 18.6 |
| sphere-3:5 | 3 | 509.6M | 495.18 | 73.74 | 6.7× | 0.97 | 0.14 | 61.5 |

### A100 80 GB PCIe (`a6895d2`, 11 refined grids)

| case | scale | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| donut:7 | 2 | 4.2M | 8.37 | 1.86 | 4.5× | 2.00 | 0.44 | 0.5 |
| tgv-periodic:8 | 2 | 16.8M | 30.32 | 4.89 | 6.2× | 1.81 | 0.29 | 2.1 |
| sphere-biotsavart:5 | 2 | 18.9M | 39.18 | 6.85 | 5.7× | 2.08 | 0.36 | 2.4 |
| cylinder:6 | 2 | 28.3M | 52.11 | 10.11 | 5.2× | 1.84 | 0.36 | 3.5 |
| donut:8 | 4 | 33.6M | 55.23 | 10.04 | 5.5× | 1.65 | 0.30 | 4.1 |
| sphere-2p5:4 | 2.5 | 36.9M | 60.11 | 10.58 | 5.7× | 1.63 | 0.29 | 4.5 |
| sphere-3:4 | 3 | 63.7M | 103.45 | 17.82 | 5.8× | 1.62 | 0.28 | 7.8 |
| sphere-biotsavart-3:4 | 3 | 63.7M | 120.69 | 20.64 | 5.8× | 1.90 | 0.32 | 7.9 |
| jelly-biotsavart:8 | 2 | 67.1M | 168.20 | 36.33 | 4.6× | 2.51 | 0.54 | 8.3 |
| tgv:9 | 2 | 134.2M | 219.07 | 38.22 | 5.7× | 1.63 | 0.28 | 16.2 |
| sphere:6 | 2 | 151.0M | 245.03 | 41.38 | 5.9× | 1.62 | 0.27 | 18.3 |

### A100 80 GB SXM4 (`a6895d2`, 11 refined grids)

| case | scale | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| donut:7 | 2 | 4.2M | 8.29 | 1.84 | 4.5× | 1.98 | 0.44 | 0.5 |
| tgv-periodic:8 | 2 | 16.8M | 29.68 | 4.67 | 6.4× | 1.77 | 0.28 | 2.1 |
| sphere-biotsavart:5 | 2 | 18.9M | 38.44 | 6.67 | 5.8× | 2.04 | 0.35 | 2.4 |
| cylinder:6 | 2 | 28.3M | 50.59 | 9.76 | 5.2× | 1.79 | 0.34 | 3.5 |
| donut:8 | 4 | 33.6M | 53.09 | 9.56 | 5.6× | 1.58 | 0.28 | 4.1 |
| sphere-2p5:4 | 2.5 | 36.9M | 57.66 | 10.06 | 5.7× | 1.56 | 0.27 | 4.5 |
| sphere-3:4 | 3 | 63.7M | 98.36 | 16.79 | 5.9× | 1.54 | 0.26 | 7.8 |
| sphere-biotsavart-3:4 | 3 | 63.7M | 116.15 | 19.58 | 5.9× | 1.82 | 0.31 | 7.9 |
| jelly-biotsavart:8 | 2 | 67.1M | 162.42 | 35.59 | 4.6× | 2.42 | 0.53 | 8.3 |
| tgv:9 | 2 | 134.2M | 207.92 | 35.84 | 5.8× | 1.55 | 0.27 | 16.2 |
| sphere:6 | 2 | 151.0M | 232.88 | 38.72 | 6.0× | 1.54 | 0.26 | 18.3 |

### A10 (`a6895d2`, 7 refined grids)

| case | scale | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| donut:7 | 2 | 4.2M | 17.85 | 3.64 | 4.9× | 4.26 | 0.87 | 0.5 |
| tgv-periodic:8 | 2 | 16.8M | 69.23 | 12.98 | 5.3× | 4.13 | 0.77 | 2.1 |
| sphere-biotsavart:5 | 2 | 18.9M | 92.50 | 19.51 | 4.7× | 4.90 | 1.03 | 2.4 |
| cylinder:6 | 2 | 28.3M | 136.31 | 27.35 | 5.0× | 4.82 | 0.97 | 3.5 |
| donut:8 | 4 | 33.6M | 135.54 | 27.17 | 5.0× | 4.04 | 0.81 | 4.1 |
| sphere-biotsavart-3:4 | 3 | 63.7M | 321.05 | 70.19 | 4.6× | 5.04 | 1.10 | 7.9 |
| jelly-biotsavart:8 | 2 | 67.1M | 404.36 | 91.94 | 4.4× | 6.03 | 1.37 | 8.3 |

### Backend A/B (`tiled` vs `generic`, ms per step)

| case | cells | GH200 gen | GH200 tiled | GH200 ratio | A100 PCIe gen | A100 PCIe tiled | PCIe ratio | A100 SXM4 gen | A100 SXM4 tiled | SXM4 ratio | A10 gen | A10 tiled | A10 ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sphere:4 | 2.4M | 0.85 | 0.71 | 1.19× | 1.38 | 1.19 | 1.16× | 1.60 | 1.36 | 1.17× | 2.03 | 2.08 | 0.98× |
| sphere:5 | 18.9M | 4.19 | 3.01 | 1.39× | 7.40 | 5.55 | 1.33× | 7.27 | 5.37 | 1.35× | 14.33 | 15.19 | 0.94× |
| sphere-biotsavart:4 | 2.4M | 1.63 | 1.12 | 1.45× | 2.50 | 1.82 | 1.37× | 2.60 | 1.98 | 1.31× | 3.37 | 2.88 | 1.17× |
| sphere-biotsavart:5 | 18.9M | 5.55 | 3.81 | 1.46× | 9.62 | 6.86 | 1.40× | 9.49 | 6.67 | 1.42× | 19.53 | 19.81 | 0.99× |
| tgv:8 | 16.8M | 3.76 | 2.85 | 1.32× | 6.75 | 5.30 | 1.27× | 6.61 | 5.16 | 1.28× | 12.50 | 13.86 | 0.90× |
| jelly-biotsavart:7 | 8.4M | 5.32 | 4.58 | 1.16× | 8.70 | 7.57 | 1.15× | 8.67 | 7.53 | 1.15× | 16.10 | 16.31 | 0.99× |
| **geometric mean** | — | — | — | **1.323×** | — | — | **1.278×** | — | — | **1.279×** | — | — | **0.990×** |

### Full `:generic` vs `:tiled` (`a6895d2`, all 17 standard and refined grids)

Measured at `a6895d2` (Julia 1.13.4, CUDA.jl 6.6.0, raw 3-decimal logs; `:generic` share of log-speedup is $\log(\text{speedup}_{\text{generic}}) / \log(\text{speedup}_{\text{tiled}})$). On A100 PCIe (`fox`), the 17-case (`4624922`) and 11-refined (`4624923`) `:generic` jobs remain queued `(Priority)` for `2026-12-20`, so only the 6-case A/B (`1.278×`) is available there.

| GPU (run) | suite | `:generic` geomean (range) | `:tiled` geomean (range) | `:tiled` / `:generic` geomean (range) | `:generic` log-speedup share |
|---|---|---:|---:|---:|---:|
| GH200 96 GB (`olivia` `gpu-1-110`, `3388567`) | 17 standard | 4.56× (2.93–8.20×) | 5.35× (3.24–9.33×) | 1.173× (0.993–1.474×) | 90.5% |
| GH200 96 GB (`olivia` `gpu-1-49`, `3388568`) | 13 refined (4.2M–509.6M) | 4.63× (4.17–5.27×) | 6.29× (5.13–7.03×) | 1.357× (1.201–1.472×) | 83.4% |
| A100 SXM4 80 GB (`saga` `gpu-12-6`, `22354906`) | 17 standard | 3.91× (2.71–7.07×) | 4.53× (3.04–8.08×) | 1.158× (0.974–1.397×) | 90.3% |
| A100 SXM4 80 GB (`saga` `gpu-12-8`, `22354907`) | 11 refined (4.2M–151.0M) | 4.19× (3.79–4.68×) | 5.54× (4.50–6.36×) | 1.322× (1.150–1.418×) | 83.7% |
| A10 23 GB (`nam-shub-02` GPU 2) | 17 standard | 4.81× (3.23–7.34×) | 4.84× (2.85–7.94×) | 1.008× (0.881–1.308×) | 99.5% |

- On GH200 and A100 SXM4 standard suites, only `jelly-biotsavart:5` is faster on `:generic` (`1.378` vs `1.388 ms`, `0.993×` on GH200; `2.022` vs `2.075 ms`, `0.974×` on A100 SXM4).
- On A10 standard, `:tiled` wins on 7 smaller/Biot cases (`tgv:6`, `tgv-periodic:6,7`, `sphere:3`, `sphere-biotsavart:3,4`, `jelly-biotsavart:6`), while `:generic` wins on all 10 remaining cases including every `≥ 2M`-cell free-slip grid and `jelly-biotsavart:7` (`0.908–0.987×` `:tiled` / `:generic`).

### CUDA graphs ON vs OFF (`a6895d2`, `sphere` and `sphere-biotsavart`)

Measured across `66k`, `524k`, `4.2M`, and `33.6M` cells (`5 × 25` checkpoint-reset steps at `66k–4.2M`, `5 × 20` consecutive steps at `33.6M`; Julia 1.13.4, CUDA.jl 6.6.0). Positive percentages report the median step-time penalty when graphs are disabled (`nographs` or `no_step_graphs` vs `graphs_on`). Fox A100 PCIe (`4624927`) is queued `(Priority)` for `2026-12-20`.

- **A10 (`nam-shub-02` GPU 3, `:generic`):** `graphs_on` wins on all 8 configurations, saving `+25–35%` at `66k` and narrowing to `+0.4–0.6%` at `33.6M`.
- **A100 SXM4 (`saga` `gpu-12-8`, `22354959`, `:tiled` and `:generic`):** `graphs_on` wins or ties on all 16 configurations (`+14–35%` penalty at `66k`, `+0.8–2.6%` at `33.6M`). On `:tiled`, disabling only `step_graphs`/`spec_graphs` (`no_step_graphs`) loses nearly the full `nographs` amount (`+29–35%` at `66k`, `+1.8–2.6%` at `33.6M`).
- **GH200 96 GB (`olivia` `gpu-1-12` `3388606`, `gpu-1-28` `3388668`, `:tiled` and `:generic`):** On native `a6895d2` `:tiled`, `graphs_on` saves `+32–39%` median at `66k` and `+0.2–4.2%` at `33.6M`, beating `nographs` on 8/8 cases on `gpu-1-12` and 7/8 by median (8/8 by mean) on `gpu-1-28` (`gpu-1-28` `sphere:256` median `-3.1%` due to bimodal `1.07–1.22 ms` host jitter; mean is still `+5.9%` faster with graphs). Disabling unified `step_graphs`/`spec_graphs` (`no_step_graphs`) removes the gain at `4.2M` (`gpu-1-12` `sphere:256` `1.282 ms` vs `nographs` `1.209 ms`), explaining why `gh200_ablations.csv` (measured via `phases.jl` without `step_graphs`) saw a `-6.3%` graph slowdown on `sphere:256`.
