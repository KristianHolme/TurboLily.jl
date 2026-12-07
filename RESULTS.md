# Benchmarks

## Current benchmarks (`6247e0a`)

Same method as the suites below: WaterLily-Benchmarks (`src/cases.jl` at f6034df) in 3D, each case in
its own process from a developed-flow checkpoint, reference and TurboLily (`TURBOLILY_BACKEND=auto`)
back to back on the same GPU; upsampled cases scale checkpoints (`scale = 2`–`4`) to test grids up to
509.6M cells. Reference: `WaterLily` `main` (`58ca859`) and `BiotSavartBCs` `1.2.0`. Float32, Julia
1.13.4, CUDA.jl 6.6.0, KernelAbstractions 0.10.9 (2026-12-06).
`TurboLily.BiotSimulation` does not support periodic directions, so `cylinder-biotsavart` has
reference times only.

Over all 17 standard case sizes, upsampled larger grids, and 6-case `tiled` / `default` backend A/B:

| GPU | backend (`:auto`) | 17-case speedup range | 17-case geometric mean | upsampled grids | upsampled speedup range | upsampled geometric mean | `tiled` / `default` (6 cases) |
|---|---|---:|---:|---:|---:|---:|---:|
| GH200 120 GB | `:tiled` | 3.1–9.1× | 5.22× | 13 (4.2M–509.6M) | 5.1–6.9× | 6.13× | 1.327× |
| A100 80 GB PCIe | `:tiled` | 3.2–10.0× | 5.06× | 11 (4.2M–151.0M) | 4.5–6.2× | 5.48× | 1.272× |
| A100 80 GB SXM4 | `:tiled` | 3.1–8.1× | 4.49× | 11 (4.2M–151.0M) | 4.5–6.3× | 5.51× | 1.252× |
| A10 23 GB | `:generic` | 3.2–7.4× | 4.82× | 7 (4.2M–67.1M) | 4.4–5.3× | 4.84× | 0.997× |

### GH200 120 GB (`6247e0a`, standard)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 1.51 | 0.27 | 5.5× | 5.7 | 1.0 |
| tgv | 7 | 2.1M | 3.49 | 0.64 | 5.4× | 1.7 | 0.3 |
| tgv | 8 | 16.8M | 18.43 | 2.85 | 6.5× | 1.1 | 0.2 |
| tgv-periodic | 6 | 262k | 2.38 | 0.26 | 9.1× | 9.1 | 1.0 |
| tgv-periodic | 7 | 2.1M | 4.50 | 0.62 | 7.3× | 2.1 | 0.3 |
| sphere | 3 | 295k | 1.71 | 0.32 | 5.4× | 5.8 | 1.1 |
| sphere | 4 | 2.4M | 3.77 | 0.72 | 5.2× | 1.6 | 0.3 |
| sphere | 5 | 18.9M | 20.27 | 3.01 | 6.7× | 1.1 | 0.2 |
| sphere-biotsavart | 3 | 295k | 3.04 | 0.61 | 5.0× | 10.3 | 2.1 |
| sphere-biotsavart | 4 | 2.4M | 5.95 | 1.15 | 5.2× | 2.5 | 0.5 |
| cylinder | 4 | 442k | 3.54 | 0.68 | 5.2× | 8.0 | 1.5 |
| cylinder | 5 | 3.5M | 7.08 | 1.60 | 4.4× | 2.0 | 0.5 |
| cylinder-biotsavart | 4 | 442k | 8.37 | — | — | 18.9 | — |
| cylinder-biotsavart | 5 | 3.5M | 10.46 | — | — | 3.0 | — |
| donut | 5 | 66k | 1.88 | 0.36 | 5.3× | 28.7 | 5.4 |
| donut | 6 | 524k | 2.12 | 0.41 | 5.2× | 4.0 | 0.8 |
| jelly-biotsavart | 5 | 131k | 4.55 | 1.42 | 3.2× | 34.7 | 10.8 |
| jelly-biotsavart | 6 | 1.0M | 6.57 | 2.10 | 3.1× | 6.3 | 2.0 |
| jelly-biotsavart | 7 | 8.4M | 18.55 | 4.63 | 4.0× | 2.2 | 0.6 |

### A100 80 GB PCIe (`6247e0a`, standard)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.11 | 0.38 | 5.5× | 8.0 | 1.5 |
| tgv | 7 | 2.1M | 5.17 | 1.06 | 4.9× | 2.5 | 0.5 |
| tgv | 8 | 16.8M | 29.05 | 5.32 | 5.5× | 1.7 | 0.3 |
| tgv-periodic | 6 | 262k | 3.53 | 0.35 | 10.0× | 13.5 | 1.3 |
| tgv-periodic | 7 | 2.1M | 6.77 | 0.96 | 7.0× | 3.2 | 0.5 |
| sphere | 3 | 295k | 2.28 | 0.44 | 5.1× | 7.7 | 1.5 |
| sphere | 4 | 2.4M | 5.56 | 1.18 | 4.7× | 2.4 | 0.5 |
| sphere | 5 | 18.9M | 32.40 | 5.58 | 5.8× | 1.7 | 0.3 |
| sphere-biotsavart | 3 | 295k | 4.20 | 0.83 | 5.0× | 14.2 | 2.8 |
| sphere-biotsavart | 4 | 2.4M | 8.80 | 1.83 | 4.8× | 3.7 | 0.8 |
| cylinder | 4 | 442k | 4.75 | 0.95 | 5.0× | 10.7 | 2.1 |
| cylinder | 5 | 3.5M | 10.32 | 2.44 | 4.2× | 2.9 | 0.7 |
| cylinder-biotsavart | 4 | 442k | 11.43 | — | — | 25.8 | — |
| cylinder-biotsavart | 5 | 3.5M | 15.24 | — | — | 4.3 | — |
| donut | 5 | 66k | 2.40 | 0.43 | 5.6× | 36.7 | 6.5 |
| donut | 6 | 524k | 3.00 | 0.60 | 5.0× | 5.7 | 1.1 |
| jelly-biotsavart | 5 | 131k | 6.37 | 1.79 | 3.6× | 48.6 | 13.6 |
| jelly-biotsavart | 6 | 1.0M | 9.47 | 2.95 | 3.2× | 9.0 | 2.8 |
| jelly-biotsavart | 7 | 8.4M | 29.34 | 7.59 | 3.9× | 3.5 | 0.9 |

### A100 80 GB SXM4 (`6247e0a`, standard)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.27 | 0.46 | 5.0× | 8.7 | 1.7 |
| tgv | 7 | 2.1M | 5.12 | 1.22 | 4.2× | 2.4 | 0.6 |
| tgv | 8 | 16.8M | 28.30 | 5.19 | 5.4× | 1.7 | 0.3 |
| tgv-periodic | 6 | 262k | 3.45 | 0.43 | 8.1× | 13.2 | 1.6 |
| tgv-periodic | 7 | 2.1M | 6.62 | 1.11 | 6.0× | 3.2 | 0.5 |
| sphere | 3 | 295k | 2.23 | 0.54 | 4.2× | 7.6 | 1.8 |
| sphere | 4 | 2.4M | 5.46 | 1.37 | 4.0× | 2.3 | 0.6 |
| sphere | 5 | 18.9M | 31.47 | 5.42 | 5.8× | 1.7 | 0.3 |
| sphere-biotsavart | 3 | 295k | 4.13 | 1.00 | 4.1× | 14.0 | 3.4 |
| sphere-biotsavart | 4 | 2.4M | 8.70 | 2.07 | 4.2× | 3.7 | 0.9 |
| cylinder | 4 | 442k | 4.63 | 1.07 | 4.3× | 10.5 | 2.4 |
| cylinder | 5 | 3.5M | 10.14 | 2.66 | 3.8× | 2.9 | 0.8 |
| cylinder-biotsavart | 4 | 442k | 11.33 | — | — | 25.6 | — |
| cylinder-biotsavart | 5 | 3.5M | 15.23 | — | — | 4.3 | — |
| donut | 5 | 66k | 2.37 | 0.52 | 4.6× | 36.1 | 7.9 |
| donut | 6 | 524k | 3.19 | 0.70 | 4.5× | 6.1 | 1.3 |
| jelly-biotsavart | 5 | 131k | 6.31 | 2.02 | 3.1× | 48.2 | 15.4 |
| jelly-biotsavart | 6 | 1.0M | 9.36 | 2.95 | 3.2× | 8.9 | 2.8 |
| jelly-biotsavart | 7 | 8.4M | 29.04 | 7.56 | 3.8× | 3.5 | 0.9 |

### A10 (`6247e0a`, standard)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.21 | 0.47 | 4.7× | 8.4 | 1.8 |
| tgv | 7 | 2.1M | 9.72 | 1.82 | 5.3× | 4.6 | 0.9 |
| tgv | 8 | 16.8M | 66.85 | 12.53 | 5.3× | 4.0 | 0.7 |
| tgv-periodic | 6 | 262k | 3.29 | 0.45 | 7.4× | 12.6 | 1.7 |
| tgv-periodic | 7 | 2.1M | 10.88 | 1.71 | 6.4× | 5.2 | 0.8 |
| sphere | 3 | 295k | 2.49 | 0.56 | 4.4× | 8.4 | 1.9 |
| sphere | 4 | 2.4M | 10.62 | 2.02 | 5.2× | 4.5 | 0.9 |
| sphere | 5 | 18.9M | 76.88 | 14.31 | 5.4× | 4.1 | 0.8 |
| sphere-biotsavart | 3 | 295k | 4.44 | 1.16 | 3.8× | 15.1 | 3.9 |
| sphere-biotsavart | 4 | 2.4M | 15.42 | 3.37 | 4.6× | 6.5 | 1.4 |
| cylinder | 4 | 442k | 5.32 | 1.04 | 5.1× | 12.0 | 2.4 |
| cylinder | 5 | 3.5M | 20.27 | 4.21 | 4.8× | 5.7 | 1.2 |
| cylinder-biotsavart | 4 | 442k | 11.44 | — | — | 25.9 | — |
| cylinder-biotsavart | 5 | 3.5M | 25.54 | — | — | 7.2 | — |
| donut | 5 | 66k | 2.19 | 0.41 | 5.4× | 33.4 | 6.2 |
| donut | 6 | 524k | 3.89 | 0.77 | 5.0× | 7.4 | 1.5 |
| jelly-biotsavart | 5 | 131k | 5.89 | 1.82 | 3.2× | 45.0 | 13.9 |
| jelly-biotsavart | 6 | 1.0M | 13.60 | 3.90 | 3.5× | 13.0 | 3.7 |
| jelly-biotsavart | 7 | 8.4M | 63.47 | 16.07 | 3.9× | 7.6 | 1.9 |

### GH200 120 GB (`6247e0a`, 13 upsampled grids)

| case | scale | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| donut:7 | 2 | 4.2M | 5.55 | 1.05 | 5.3× | 1.32 | 0.25 | 0.5 |
| tgv-periodic:8 | 2 | 16.8M | 19.39 | 2.80 | 6.9× | 1.16 | 0.17 | 2.1 |
| sphere-biotsavart:5 | 2 | 18.9M | 24.43 | 3.83 | 6.4× | 1.29 | 0.20 | 2.4 |
| cylinder:6 | 2 | 28.3M | 32.47 | 5.91 | 5.5× | 1.15 | 0.21 | 3.5 |
| donut:8 | 4 | 33.6M | 33.94 | 5.53 | 6.1× | 1.01 | 0.16 | 4.1 |
| sphere-2p5:4 | 2.5 | 36.9M | 36.82 | 5.77 | 6.4× | 1.00 | 0.16 | 4.5 |
| sphere-3:4 | 3 | 63.7M | 62.50 | 9.83 | 6.4× | 0.98 | 0.15 | 7.8 |
| sphere-biotsavart-3:4 | 3 | 63.7M | 73.14 | 11.32 | 6.5× | 1.15 | 0.18 | 7.9 |
| jelly-biotsavart:8 | 2 | 67.1M | 99.41 | 19.60 | 5.1× | 1.48 | 0.29 | 8.3 |
| tgv:9 | 2 | 134.2M | 132.14 | 20.93 | 6.3× | 0.98 | 0.16 | 16.2 |
| sphere:6 | 2 | 151.0M | 147.15 | 22.49 | 6.5× | 0.97 | 0.15 | 18.3 |
| sphere-biotsavart:6 | 4 | 151.0M | 162.66 | 26.46 | 6.1× | 1.08 | 0.18 | 18.6 |
| sphere-3:5 | 3 | 509.6M | 495.18 | 76.91 | 6.4× | 0.97 | 0.15 | 61.5 |

### A100 80 GB PCIe (`6247e0a`, 11 upsampled grids)

| case | scale | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| donut:7 | 2 | 4.2M | 8.37 | 1.85 | 4.5× | 2.00 | 0.44 | 0.5 |
| tgv-periodic:8 | 2 | 16.8M | 30.32 | 4.91 | 6.2× | 1.81 | 0.29 | 2.1 |
| sphere-biotsavart:5 | 2 | 18.9M | 39.18 | 6.90 | 5.7× | 2.08 | 0.37 | 2.4 |
| cylinder:6 | 2 | 28.3M | 52.11 | 10.12 | 5.1× | 1.84 | 0.36 | 3.5 |
| donut:8 | 4 | 33.6M | 55.23 | 10.15 | 5.4× | 1.65 | 0.30 | 4.1 |
| sphere-2p5:4 | 2.5 | 36.9M | 60.11 | 10.62 | 5.7× | 1.63 | 0.29 | 4.5 |
| sphere-3:4 | 3 | 63.7M | 103.45 | 17.84 | 5.8× | 1.62 | 0.28 | 7.8 |
| sphere-biotsavart-3:4 | 3 | 63.7M | 120.69 | 20.72 | 5.8× | 1.89 | 0.33 | 7.9 |
| jelly-biotsavart:8 | 2 | 67.1M | 168.20 | 36.42 | 4.6× | 2.51 | 0.54 | 8.3 |
| tgv:9 | 2 | 134.2M | 219.07 | 38.22 | 5.7× | 1.63 | 0.28 | 16.2 |
| sphere:6 | 2 | 151.0M | 245.03 | 41.39 | 5.9× | 1.62 | 0.27 | 18.3 |

### A100 80 GB SXM4 (`6247e0a`, 11 upsampled grids)

| case | scale | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| donut:7 | 2 | 4.2M | 8.29 | 1.84 | 4.5× | 1.98 | 0.44 | 0.5 |
| tgv-periodic:8 | 2 | 16.8M | 29.68 | 4.72 | 6.3× | 1.77 | 0.28 | 2.1 |
| sphere-biotsavart:5 | 2 | 18.9M | 38.44 | 6.72 | 5.7× | 2.04 | 0.36 | 2.4 |
| cylinder:6 | 2 | 28.3M | 50.59 | 9.80 | 5.2× | 1.79 | 0.35 | 3.5 |
| donut:8 | 4 | 33.6M | 53.09 | 9.64 | 5.5× | 1.58 | 0.29 | 4.1 |
| sphere-2p5:4 | 2.5 | 36.9M | 57.66 | 10.14 | 5.7× | 1.56 | 0.28 | 4.5 |
| sphere-3:4 | 3 | 63.7M | 98.36 | 16.88 | 5.8× | 1.54 | 0.26 | 7.8 |
| sphere-biotsavart-3:4 | 3 | 63.7M | 116.15 | 19.69 | 5.9× | 1.82 | 0.31 | 7.9 |
| jelly-biotsavart:8 | 2 | 67.1M | 162.42 | 35.68 | 4.6× | 2.42 | 0.53 | 8.3 |
| tgv:9 | 2 | 134.2M | 207.92 | 35.94 | 5.8× | 1.55 | 0.27 | 16.2 |
| sphere:6 | 2 | 151.0M | 232.88 | 38.93 | 6.0× | 1.54 | 0.26 | 18.3 |

### A10 (`6247e0a`, 7 upsampled grids)

| case | scale | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| donut:7 | 2 | 4.2M | 17.85 | 3.64 | 4.9× | 4.26 | 0.87 | 0.5 |
| tgv-periodic:8 | 2 | 16.8M | 69.23 | 13.03 | 5.3× | 4.13 | 0.78 | 2.1 |
| sphere-biotsavart:5 | 2 | 18.9M | 92.50 | 19.50 | 4.7× | 4.90 | 1.03 | 2.4 |
| cylinder:6 | 2 | 28.3M | 136.31 | 27.25 | 5.0× | 4.81 | 0.96 | 3.5 |
| donut:8 | 4 | 33.6M | 135.54 | 27.19 | 5.0× | 4.04 | 0.81 | 4.1 |
| sphere-biotsavart-3:4 | 3 | 63.7M | 321.05 | 70.03 | 4.6× | 5.04 | 1.10 | 7.9 |
| jelly-biotsavart:8 | 2 | 67.1M | 404.36 | 91.84 | 4.4× | 6.03 | 1.37 | 8.3 |

### Backend A/B (`tiled` vs `default`, ms per step)

| case | cells | GH200 def | GH200 tiled | GH200 ratio | A100 PCIe def | A100 PCIe tiled | PCIe ratio | A100 SXM4 def | A100 SXM4 tiled | SXM4 ratio | A10 def | A10 tiled | A10 ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sphere:4 | 2.4M | 0.86 | 0.72 | 1.19× | 1.38 | 1.19 | 1.16× | 1.61 | 1.37 | 1.18× | 2.03 | 2.08 | 0.98× |
| sphere:5 | 18.9M | 4.21 | 3.01 | 1.40× | 7.41 | 5.59 | 1.33× | 7.29 | 5.43 | 1.34× | 14.29 | 15.11 | 0.95× |
| sphere-biotsavart:4 | 2.4M | 1.68 | 1.15 | 1.46× | 2.50 | 1.83 | 1.37× | 2.50 | 2.12 | 1.18× | 3.36 | 2.88 | 1.17× |
| sphere-biotsavart:5 | 18.9M | 5.74 | 3.90 | 1.47× | 9.63 | 6.89 | 1.40× | 9.52 | 6.73 | 1.42× | 19.47 | 19.43 | 1.00× |
| tgv:8 | 16.8M | 3.88 | 2.87 | 1.35× | 6.73 | 5.33 | 1.26× | 6.63 | 5.21 | 1.27× | 12.53 | 13.80 | 0.91× |
| jelly-biotsavart:7 | 8.4M | 5.50 | 4.84 | 1.14× | 8.69 | 7.59 | 1.14× | 8.66 | 7.56 | 1.15× | 16.07 | 16.03 | 1.00× |
| **geometric mean** | — | — | — | **1.327×** | — | — | **1.272×** | — | — | **1.252×** | — | — | **0.997×** |

## A10 and RTX 2080 Ti (`2dad1ba`)

Same method as the four-GPU suite below: WaterLily-Benchmarks (`src/cases.jl` at f6034df), each case
in its own process from a developed-flow checkpoint, reference and TurboLily back to back on the
same GPU. Reference: the fastest released versions, WaterLily 1.11.2, or BiotSavartBCs 1.1.0 for
`-biotsavart`. The last column gives the reference time with WaterLily 1.12.0 / BiotSavartBCs 1.2.0.
Float32, Julia 1.13, CUDA.jl 6.5.1, KernelAbstractions 0.10.9 (2026-12-03/04).
`TurboLily.BiotSimulation` does not support periodic directions, so `cylinder-biotsavart` has
reference times only.

Over all 17 case sizes:

| GPU | speedup range | geometric mean | against WaterLily 1.12.0 |
|---|---:|---:|---:|
| A10 | 2.9–7.4× | 4.57× | 4.84× |
| RTX 2080 Ti | 2.9–6.4× | 4.13× | 4.44× |

On 2026-11-02 the same GPUs gave 3.66× (A10) and 3.40× (2080 Ti) against WaterLily 1.11.0 /
BiotSavartBCs 1.1.0. WaterLily 1.12.0 is slower than 1.11.2: 11 % (A10) and 16 % (2080 Ti) on
`tgv:8` and `sphere:5`, 0–8 % on cases below 1M cells.

The 2080 Ti suite ran on an idle host (CPU load 4–5 of 64 cores). A run on a host with CPU load 45
of 56 cores doubled the reference time of cases below 1M cells (`donut:5` 2.5 → 5.2 ms) and slowed
TurboLily's small cases too; the large cases were not affected. The A10 host had CPU load 27 of 64
cores, which did not change the small cases (checked against the 2026-11-02 run).

### A10 (`2dad1ba`)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | WaterLily 1.12 ref [ms] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.27 | 0.48 | 4.7× | 8.7 | 1.8 | 2.36 |
| tgv | 7 | 2.1M | 9.56 | 1.99 | 4.8× | 4.6 | 1.0 | 10.52 |
| tgv | 8 | 16.8M | 66.67 | 12.86 | 5.2× | 4.0 | 0.8 | 73.71 |
| tgv-periodic | 6 | 262k | 3.46 | 0.47 | 7.4× | 13.2 | 1.8 | 3.59 |
| tgv-periodic | 7 | 2.1M | 10.77 | 1.78 | 6.0× | 5.1 | 0.9 | 11.62 |
| sphere | 3 | 295k | 2.54 | 0.59 | 4.3× | 8.6 | 2.0 | 2.62 |
| sphere | 4 | 2.4M | 10.51 | 2.20 | 4.8× | 4.5 | 0.9 | 11.49 |
| sphere | 5 | 18.9M | 75.79 | 14.75 | 5.1× | 4.0 | 0.8 | 84.21 |
| sphere-biotsavart | 3 | 295k | 4.45 | 1.25 | 3.6× | 15.1 | 4.2 | 4.50 |
| sphere-biotsavart | 4 | 2.4M | 15.66 | 3.60 | 4.4× | 6.6 | 1.5 | 16.61 |
| cylinder | 4 | 442k | 5.49 | 1.11 | 5.0× | 12.4 | 2.5 | 5.82 |
| cylinder | 5 | 3.5M | 20.25 | 4.62 | 4.4× | 5.7 | 1.3 | 21.35 |
| cylinder-biotsavart | 4 | 442k | 12.23 | — | — | 27.7 | — | 12.15 |
| cylinder-biotsavart | 5 | 3.5M | 26.29 | — | — | 7.4 | — | 27.36 |
| donut | 5 | 66k | 2.39 | 0.45 | 5.3× | 36.5 | 6.8 | 2.35 |
| donut | 6 | 524k | 3.95 | 0.81 | 4.9× | 7.5 | 1.6 | 4.16 |
| jelly-biotsavart | 5 | 131k | 5.88 | 2.00 | 2.9× | 44.8 | 15.3 | 6.23 |
| jelly-biotsavart | 6 | 1.0M | 13.19 | 4.18 | 3.2× | 12.6 | 4.0 | 14.11 |
| jelly-biotsavart | 7 | 8.4M | 64.52 | 17.16 | 3.8× | 7.7 | 2.0 | 67.34 |

### RTX 2080 Ti (`2dad1ba`)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] | WaterLily 1.12 ref [ms] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.21 | 0.59 | 3.7× | 8.4 | 2.3 | 2.38 |
| tgv | 7 | 2.1M | 8.53 | 1.89 | 4.5× | 4.1 | 0.9 | 9.68 |
| tgv | 8 | 16.8M | 60.16 | 11.92 | 5.0× | 3.6 | 0.7 | 70.03 |
| tgv-periodic | 6 | 262k | 3.66 | 0.58 | 6.4× | 14.0 | 2.2 | 3.76 |
| tgv-periodic | 7 | 2.1M | 10.24 | 1.75 | 5.8× | 4.9 | 0.8 | 11.23 |
| sphere | 3 | 295k | 2.51 | 0.71 | 3.5× | 8.5 | 2.4 | 2.58 |
| sphere | 4 | 2.4M | 9.38 | 2.09 | 4.5× | 4.0 | 0.9 | 10.64 |
| sphere | 5 | 18.9M | 68.74 | 13.38 | 5.1× | 3.6 | 0.7 | 79.54 |
| sphere-biotsavart | 3 | 295k | 4.30 | 1.50 | 2.9× | 14.6 | 5.1 | 4.38 |
| sphere-biotsavart | 4 | 2.4M | 14.25 | 3.42 | 4.2× | 6.0 | 1.4 | 15.31 |
| cylinder | 4 | 442k | 5.60 | 1.28 | 4.4× | 12.7 | 2.9 | 5.81 |
| cylinder | 5 | 3.5M | 17.64 | 4.30 | 4.1× | 5.0 | 1.2 | 19.53 |
| cylinder-biotsavart | 4 | 442k | 11.69 | — | — | 26.4 | — | 11.64 |
| cylinder-biotsavart | 5 | 3.5M | 23.41 | — | — | 6.6 | — | 24.86 |
| donut | 5 | 66k | 2.46 | 0.53 | 4.6× | 37.6 | 8.1 | 2.45 |
| donut | 6 | 524k | 3.86 | 0.97 | 4.0× | 7.4 | 1.8 | 4.15 |
| jelly-biotsavart | 5 | 131k | 5.82 | 2.04 | 2.9× | 44.4 | 15.5 | 6.12 |
| jelly-biotsavart | 6 | 1.0M | 12.52 | 4.27 | 2.9× | 11.9 | 4.1 | 13.55 |
| jelly-biotsavart | 7 | 8.4M | 58.53 | 17.02 | 3.4× | 7.0 | 2.0 | 62.32 |

## A100 and RTX 3090 (`9490874`)

After the four-GPU suite (`fe0e2c6`) below, commits `3d22ba7` and `9490874` (split-precision
V(1_RBGS, 2_RBGS) multigrid, dirty-box `measure!`/`update!`, and Biot-Savart fusions) added a
further 14–17 % speedup across the suite.

Same method as below: WaterLily-Benchmarks (`src/cases.jl` at f6034df), Reference WaterLily 1.11.1
or BiotSavartBCs 1.1.0 for `-biotsavart`, Float32, Julia 1.13, CUDA.jl 6.5.1, KernelAbstractions
0.10.8 (2026-11-24).

Over all 17 case sizes:

| GPU | speedup range | geometric mean |
|---|---:|---:|
| A100 80 GB PCIe | 2.5–7.5× | 3.83× |
| RTX 3090 | 3.1–7.4× | 4.30× |

### A100 80 GB PCIe (`9490874`)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.12 | 0.47 | 4.5× | 8.1 | 1.8 |
| tgv | 7 | 2.1M | 5.15 | 1.43 | 3.6× | 2.5 | 0.7 |
| tgv | 8 | 16.8M | 28.82 | 8.12 | 3.5× | 1.7 | 0.5 |
| tgv-periodic | 6 | 262k | 3.58 | 0.48 | 7.5× | 13.7 | 1.8 |
| tgv-periodic | 7 | 2.1M | 6.70 | 1.35 | 5.0× | 3.2 | 0.6 |
| sphere | 3 | 295k | 2.36 | 0.57 | 4.1× | 8.0 | 1.9 |
| sphere | 4 | 2.4M | 5.57 | 1.61 | 3.5× | 2.4 | 0.7 |
| sphere | 5 | 18.9M | 32.02 | 8.93 | 3.6× | 1.7 | 0.5 |
| sphere-biotsavart | 3 | 295k | 4.14 | 1.33 | 3.1× | 14.0 | 4.5 |
| sphere-biotsavart | 4 | 2.4M | 9.10 | 2.81 | 3.2× | 3.9 | 1.2 |
| cylinder | 4 | 442k | 4.85 | 1.02 | 4.8× | 11.0 | 2.3 |
| cylinder | 5 | 3.5M | 10.26 | 2.99 | 3.4× | 2.9 | 0.8 |
| donut | 5 | 66k | 2.50 | 0.48 | 5.2× | 38.1 | 7.3 |
| donut | 6 | 524k | 3.04 | 0.73 | 4.1× | 5.8 | 1.4 |
| jelly-biotsavart | 5 | 131k | 6.01 | 2.03 | 3.0× | 45.9 | 15.5 |
| jelly-biotsavart | 6 | 1.0M | 8.95 | 3.52 | 2.5× | 8.5 | 3.4 |
| jelly-biotsavart | 7 | 8.4M | 30.24 | 10.69 | 2.8× | 3.6 | 1.3 |

### RTX 3090 (`9490874`)

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.08 | 0.47 | 4.4× | 8.0 | 1.8 |
| tgv | 7 | 2.1M | 6.14 | 1.50 | 4.1× | 2.9 | 0.7 |
| tgv | 8 | 16.8M | 39.68 | 8.91 | 4.5× | 2.4 | 0.5 |
| tgv-periodic | 6 | 262k | 3.50 | 0.47 | 7.4× | 13.3 | 1.8 |
| tgv-periodic | 7 | 2.1M | 7.72 | 1.47 | 5.3× | 3.7 | 0.7 |
| sphere | 3 | 295k | 2.29 | 0.56 | 4.1× | 7.8 | 1.9 |
| sphere | 4 | 2.4M | 6.82 | 1.59 | 4.3× | 2.9 | 0.7 |
| sphere | 5 | 18.9M | 45.04 | 9.93 | 4.5× | 2.4 | 0.5 |
| sphere-biotsavart | 3 | 295k | 3.74 | 1.20 | 3.1× | 12.7 | 4.1 |
| sphere-biotsavart | 4 | 2.4M | 10.46 | 2.58 | 4.1× | 4.4 | 1.1 |
| cylinder | 4 | 442k | 4.97 | 0.96 | 5.2× | 11.2 | 2.2 |
| cylinder | 5 | 3.5M | 12.56 | 3.07 | 4.1× | 3.5 | 0.9 |
| donut | 5 | 66k | 2.48 | 0.44 | 5.6× | 37.9 | 6.7 |
| donut | 6 | 524k | 3.27 | 0.70 | 4.6× | 6.2 | 1.3 |
| jelly-biotsavart | 5 | 131k | 5.57 | 1.67 | 3.3× | 42.5 | 12.8 |
| jelly-biotsavart | 6 | 1.0M | 10.12 | 3.21 | 3.2× | 9.7 | 3.1 |
| jelly-biotsavart | 7 | 8.4M | 38.79 | 12.06 | 3.2× | 4.6 | 1.4 |

## Four-GPU suite (`fe0e2c6`)

GPU cases of [WaterLily-Benchmarks](https://github.com/WaterLily-jl/WaterLily-Benchmarks)
(`src/cases.jl` at f6034df) at every size with a checkpoint, with the suite's method: each case in
its own process from a developed-flow checkpoint, a warm-up of at least 50 steps and 2 s, then 5
runs of 25 steps, each reset to the checkpoint. The time is the minimum over the runs of the mean
step. Reference and TurboLily ran back to back on the same GPU.

Reference: WaterLily 1.11.1, or BiotSavartBCs 1.1.0 for `-biotsavart`. TurboLily fe0e2c6, Float32,
Julia 1.13, CUDA.jl 6.5.1, KernelAbstractions 0.10.8 (2026-11-19).
`cylinder-biotsavart` has a periodic direction, which `TurboLily.BiotSimulation` does not support.

Over all 17 case sizes:

| GPU | speedup range | geometric mean |
|---|---:|---:|
| A100 80 GB | 2.4–5.7× | 3.27× |
| GH200 | 2.5–6.0× | 3.35× |
| RTX 3090 | 2.6–7.1× | 3.77× |
| P100 16 GB | 2.4–4.5× | 3.23× |

### A100 80 GB

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.12 | 0.54 | 3.9× | 8.1 | 2.1 |
| tgv | 7 | 2.1M | 5.16 | 1.74 | 3.0× | 2.5 | 0.8 |
| tgv | 8 | 16.8M | 28.46 | 9.52 | 3.0× | 1.7 | 0.6 |
| tgv-periodic | 6 | 262k | 3.50 | 0.62 | 5.7× | 13.4 | 2.3 |
| tgv-periodic | 7 | 2.1M | 6.62 | 1.51 | 4.4× | 3.2 | 0.7 |
| sphere | 3 | 295k | 2.35 | 0.64 | 3.7× | 8.0 | 2.2 |
| sphere | 4 | 2.4M | 5.58 | 1.91 | 2.9× | 2.4 | 0.8 |
| sphere | 5 | 18.9M | 31.57 | 10.66 | 3.0× | 1.7 | 0.6 |
| sphere-biotsavart | 3 | 295k | 4.16 | 1.44 | 2.9× | 14.1 | 4.9 |
| sphere-biotsavart | 4 | 2.4M | 8.96 | 3.15 | 2.8× | 3.8 | 1.3 |
| cylinder | 4 | 442k | 4.69 | 1.14 | 4.1× | 10.6 | 2.6 |
| cylinder | 5 | 3.5M | 10.20 | 3.83 | 2.7× | 2.9 | 1.1 |
| cylinder-biotsavart | 4 | 442k | 11.84 | — | — | 26.8 | — |
| cylinder-biotsavart | 5 | 3.5M | 15.93 | — | — | 4.5 | — |
| donut | 5 | 66k | 2.42 | 0.57 | 4.2× | 37.0 | 8.7 |
| donut | 6 | 524k | 3.04 | 0.97 | 3.1× | 5.8 | 1.9 |
| jelly-biotsavart | 5 | 131k | 6.03 | 2.11 | 2.9× | 46.0 | 16.1 |
| jelly-biotsavart | 6 | 1.0M | 8.97 | 3.74 | 2.4× | 8.6 | 3.6 |
| jelly-biotsavart | 7 | 8.4M | 30.12 | 12.51 | 2.4× | 3.6 | 1.5 |

### GH200

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 1.42 | 0.39 | 3.7× | 5.4 | 1.5 |
| tgv | 7 | 2.1M | 3.56 | 1.08 | 3.3× | 1.7 | 0.5 |
| tgv | 8 | 16.8M | 18.56 | 5.67 | 3.3× | 1.1 | 0.3 |
| tgv-periodic | 6 | 262k | 2.27 | 0.38 | 6.0× | 8.6 | 1.4 |
| tgv-periodic | 7 | 2.1M | 4.49 | 0.92 | 4.9× | 2.1 | 0.4 |
| sphere | 3 | 295k | 1.58 | 0.46 | 3.5× | 5.4 | 1.5 |
| sphere | 4 | 2.4M | 3.76 | 1.20 | 3.1× | 1.6 | 0.5 |
| sphere | 5 | 18.9M | 20.39 | 6.39 | 3.2× | 1.1 | 0.3 |
| sphere-biotsavart | 3 | 295k | 2.95 | 1.06 | 2.8× | 10.0 | 3.6 |
| sphere-biotsavart | 4 | 2.4M | 6.03 | 2.06 | 2.9× | 2.6 | 0.9 |
| cylinder | 4 | 442k | 3.28 | 0.82 | 4.0× | 7.4 | 1.9 |
| cylinder | 5 | 3.5M | 7.14 | 2.42 | 2.9× | 2.0 | 0.7 |
| cylinder-biotsavart | 4 | 442k | 8.76 | — | — | 19.8 | — |
| cylinder-biotsavart | 5 | 3.5M | 10.98 | — | — | 3.1 | — |
| donut | 5 | 66k | 1.74 | 0.46 | 3.8× | 26.6 | 7.1 |
| donut | 6 | 524k | 2.14 | 0.71 | 3.0× | 4.1 | 1.3 |
| jelly-biotsavart | 5 | 131k | 4.40 | 1.52 | 2.9× | 33.6 | 11.6 |
| jelly-biotsavart | 6 | 1.0M | 6.54 | 2.48 | 2.6× | 6.2 | 2.4 |
| jelly-biotsavart | 7 | 8.4M | 19.17 | 7.66 | 2.5× | 2.3 | 0.9 |

### RTX 3090

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.19 | 0.54 | 4.0× | 8.3 | 2.1 |
| tgv | 7 | 2.1M | 6.20 | 1.69 | 3.7× | 3.0 | 0.8 |
| tgv | 8 | 16.8M | 39.92 | 10.66 | 3.7× | 2.4 | 0.6 |
| tgv-periodic | 6 | 262k | 3.70 | 0.52 | 7.1× | 14.1 | 2.0 |
| tgv-periodic | 7 | 2.1M | 8.04 | 1.58 | 5.1× | 3.8 | 0.8 |
| sphere | 3 | 295k | 2.37 | 0.64 | 3.7× | 8.0 | 2.2 |
| sphere | 4 | 2.4M | 6.92 | 1.85 | 3.7× | 2.9 | 0.8 |
| sphere | 5 | 18.9M | 46.14 | 12.13 | 3.8× | 2.4 | 0.6 |
| sphere-biotsavart | 3 | 295k | 3.83 | 1.25 | 3.1× | 13.0 | 4.2 |
| sphere-biotsavart | 4 | 2.4M | 10.71 | 3.02 | 3.5× | 4.5 | 1.3 |
| cylinder | 4 | 442k | 4.88 | 1.12 | 4.4× | 11.0 | 2.5 |
| cylinder | 5 | 3.5M | 12.74 | 3.95 | 3.2× | 3.6 | 1.1 |
| cylinder-biotsavart | 4 | 442k | 10.68 | — | — | 24.1 | — |
| cylinder-biotsavart | 5 | 3.5M | 17.43 | — | — | 4.9 | — |
| donut | 5 | 66k | 2.62 | 0.56 | 4.7× | 39.9 | 8.6 |
| donut | 6 | 524k | 3.42 | 1.01 | 3.4× | 6.5 | 1.9 |
| jelly-biotsavart | 5 | 131k | 5.91 | 1.76 | 3.4× | 45.1 | 13.4 |
| jelly-biotsavart | 6 | 1.0M | 10.40 | 3.63 | 2.9× | 9.9 | 3.5 |
| jelly-biotsavart | 7 | 8.4M | 39.22 | 14.86 | 2.6× | 4.7 | 1.8 |

### P100 16 GB

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 3.73 | 1.30 | 2.9× | 14.2 | 5.0 |
| tgv | 7 | 2.1M | 17.75 | 4.88 | 3.6× | 8.5 | 2.3 |
| tgv | 8 | 16.8M | 126.36 | 30.83 | 4.1× | 7.5 | 1.8 |
| tgv-periodic | 6 | 262k | 5.18 | 1.16 | 4.5× | 19.8 | 4.4 |
| tgv-periodic | 7 | 2.1M | 18.96 | 4.39 | 4.3× | 9.0 | 2.1 |
| sphere | 3 | 295k | 3.98 | 1.44 | 2.8× | 13.5 | 4.9 |
| sphere | 4 | 2.4M | 19.13 | 5.18 | 3.7× | 8.1 | 2.2 |
| sphere | 5 | 18.9M | 141.54 | 34.78 | 4.1× | 7.5 | 1.8 |
| sphere-biotsavart | 3 | 295k | 7.67 | 2.61 | 2.9× | 26.0 | 8.9 |
| sphere-biotsavart | 4 | 2.4M | 28.96 | 7.88 | 3.7× | 12.3 | 3.3 |
| cylinder | 4 | 442k | 7.93 | 2.36 | 3.4× | 17.9 | 5.3 |
| cylinder | 5 | 3.5M | 34.36 | 10.52 | 3.3× | 9.7 | 3.0 |
| cylinder-biotsavart | 4 | 442k | 22.18 | — | — | 50.1 | — |
| cylinder-biotsavart | 5 | 3.5M | 48.20 | — | — | 13.6 | — |
| donut | 5 | 66k | 2.71 | 1.11 | 2.4× | 41.3 | 16.9 |
| donut | 6 | 524k | 6.45 | 2.43 | 2.6× | 12.3 | 4.6 |
| jelly-biotsavart | 5 | 131k | 9.16 | 3.54 | 2.6× | 69.9 | 27.0 |
| jelly-biotsavart | 6 | 1.0M | 22.27 | 8.99 | 2.5× | 21.2 | 8.6 |
| jelly-biotsavart | 7 | 8.4M | 111.60 | 41.06 | 2.7× | 13.3 | 4.9 |

## Large grids (GH200)

Sphere at Re=3700 from an impulsive start, 40 warm-up steps, then the minimum over 5 runs of 20
steps; same versions as above. Memory is that of the TurboLily Biot-Savart run; the others use
up to 3 % less.

| grid | cells | WaterLily [ms] | TurboLily [ms] | speedup | BiotSavartBCs [ms] | TurboLily [ms] | speedup | memory [GiB] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512×192×192 | 18.9M | 20.1 | 6.3 | 3.2× | 25.2 | 8.4 | 3.0× | 2 |
| 768×288×288 | 63.7M | 63.5 | 19.7 | 3.2× | 75.2 | 23.4 | 3.2× | 8 |
| 1024×384×384 | 151.0M | 150.5 | 45.6 | 3.3× | 169.0 | 52.6 | 3.2× | 18 |
| 1152×432×432 | 215.0M | 212.7 | 64.3 | 3.3× | 293.4 | 96.0 | 3.1× | 26 |
| 1280×480×480 | 294.9M | 290.8 | 87.6 | 3.3× | 330.3 | 100.0 | 3.3× | 36 |
| 1536×576×576 | 509.6M | 500.0 | 152.4 | 3.3× | 557.2 | 170.0 | 3.3× | 62 |
| 2048×576×576 | 679.5M | 676.9 | 205.1 | 3.3× | 750.0 | 225.9 | 3.3× | 83 |

## Earlier runs

### A10, WaterLily 1.11.0

NVIDIA A10 (22.5 GB, 600 GB/s), same software, a quiet host (load average 2–3).

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 2.26 | 0.59 | 3.9× | 8.6 | 2.2 |
| tgv | 7 | 2.1M | 9.90 | 2.58 | 3.8× | 4.7 | 1.2 |
| tgv | 8 | 16.8M | 67.36 | 17.28 | 3.9× | 4.0 | 1.0 |
| tgv-periodic | 6 | 262k | 3.67 | 0.53 | 6.9× | 14.0 | 2.0 |
| tgv-periodic | 7 | 2.1M | 10.85 | 2.39 | 4.5× | 5.2 | 1.1 |
| sphere | 3 | 295k | 2.53 | 0.69 | 3.7× | 8.6 | 2.3 |
| sphere | 4 | 2.4M | 10.80 | 2.85 | 3.8× | 4.6 | 1.2 |
| sphere | 5 | 18.9M | 77.12 | 19.89 | 3.9× | 4.1 | 1.1 |
| sphere-biotsavart | 3 | 295k | 4.46 | 1.42 | 3.1× | 15.1 | 4.8 |
| sphere-biotsavart | 4 | 2.4M | 15.59 | 4.40 | 3.5× | 6.6 | 1.9 |
| cylinder | 4 | 442k | 5.62 | 1.32 | 4.2× | 12.7 | 3.0 |
| cylinder | 5 | 3.5M | 20.56 | 6.32 | 3.3× | 5.8 | 1.8 |
| cylinder-biotsavart | 4 | 442k | 12.94 | — | — | 29.3 | — |
| cylinder-biotsavart | 5 | 3.5M | 26.72 | — | — | 7.6 | — |
| donut | 5 | 66k | 2.25 | 0.52 | 4.3× | 34.4 | 7.9 |
| donut | 6 | 524k | 4.05 | 1.27 | 3.2× | 7.7 | 2.4 |
| jelly-biotsavart | 5 | 131k | 5.45 | 2.03 | 2.7× | 41.6 | 15.5 |
| jelly-biotsavart | 6 | 1.0M | 13.43 | 5.09 | 2.6× | 12.8 | 4.9 |
| jelly-biotsavart | 7 | 8.4M | 65.90 | 24.68 | 2.7× | 7.9 | 2.9 |


### A10, WaterLily 1.10.0

The previous full run: WaterLily 1.10.0 and BiotSavartBCs 1.1.0 on an A10, Float32, Julia
1.13.2, CUDA.jl 6.4.2.

| case | log2p | cells | reference [ms] | TurboLily [ms] | speedup | ref cost [ns/cell] | Turbo cost [ns/cell] |
|---|---:|---:|---:|---:|---:|---:|---:|
| tgv | 6 | 262k | 3.15 | 0.62 | 5.1× | 12.0 | 2.4 |
| tgv | 7 | 2.1M | 11.00 | 2.64 | 4.2× | 5.2 | 1.3 |
| tgv | 8 | 16.8M | 75.85 | 17.37 | 4.4× | 4.5 | 1.0 |
| tgv-periodic | 6 | 262k | 4.27 | 0.56 | 7.6× | 16.3 | 2.2 |
| tgv-periodic | 7 | 2.1M | 12.38 | 2.43 | 5.1× | 5.9 | 1.2 |
| sphere | 3 | 295k | 3.00 | 0.73 | 4.1× | 10.2 | 2.5 |
| sphere | 4 | 2.4M | 11.76 | 2.88 | 4.1× | 5.0 | 1.2 |
| sphere | 5 | 18.9M | 85.15 | 19.94 | 4.3× | 4.5 | 1.1 |
| sphere-biotsavart | 3 | 295k | 4.96 | 1.39 | 3.6× | 16.8 | 4.7 |
| sphere-biotsavart | 4 | 2.4M | 16.80 | 4.34 | 3.9× | 7.1 | 1.8 |
| cylinder | 4 | 442k | 6.76 | 1.35 | 5.0× | 15.3 | 3.1 |
| cylinder | 5 | 3.5M | 22.22 | 6.33 | 3.5× | 6.3 | 1.8 |
| cylinder-biotsavart | 4 | 442k | 13.15 | — | — | 29.7 | — |
| cylinder-biotsavart | 5 | 3.5M | 27.57 | — | — | 7.8 | — |
| donut | 5 | 66k | 3.12 | 0.56 | 5.6× | 47.6 | 8.5 |
| donut | 6 | 524k | 5.43 | 1.29 | 4.2× | 10.4 | 2.5 |
| jelly-biotsavart | 5 | 131k | 6.53 | 2.03 | 3.2× | 49.8 | 15.5 |
| jelly-biotsavart | 6 | 1.0M | 14.35 | 4.99 | 2.9× | 13.7 | 4.8 |
| jelly-biotsavart | 7 | 8.4M | 68.29 | 24.38 | 2.8× | 8.1 | 2.9 |
