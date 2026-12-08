# Profile one developed time step of WaterLily / BiotSavartBCs / TurboLily (512x256x256) under `ncu`.
# Usage:
#   julia --project=scripts/speedup-attribution scripts/speedup-attribution/prof_roofline.jl <case: sphere|biot> <impl: ref|turbo> <backend: auto|generic|tiled> [ckpt_dir]
using CUDA, JLD2, Statistics, Printf

include(joinpath(@__DIR__, "bench_setup.jl"))

case, impl, backend = ARGS[1], ARGS[2], ARGS[3]
ckpt_dir = length(ARGS) >= 4 ? ARGS[4] : joinpath(@__DIR__, "data", "ckpt")
impl == "turbo" && (TurboLily.TILED_BACKEND[] = Symbol(backend))

n = 512
ck = load(joinpath(ckpt_dir, "$(case)_$(n).jld2"))
sim = load_state!(make_sim(case, n, impl), ck)

# Warmup 20 steps (compiles kernels and captures CUDA graphs)
for _ in 1:20
    sim_step!(sim; remeasure = false)
end
CUDA.synchronize()

# Unprofiled timing over 15 steps from checkpoint
load_state!(sim, ck)
for _ in 1:5
    sim_step!(sim; remeasure = false)
end
CUDA.synchronize()
n0 = length(viters(sim.pois))
t0 = time_ns()
for _ in 1:15
    sim_step!(sim; remeasure = false)
end
CUDA.synchronize()
ms = (time_ns() - t0) / 1e6 / 15
mv = mean(viters(sim.pois)[(n0 + 1):end])
@printf "ROOFLINE_REF tag=%s_%s_%s ms_step=%.4f mean_vcyc=%.3f cells=%d\n" case impl backend ms mv (n * (n ÷ 2)^2)
flush(stdout)

# Profile exactly one step with Nsight Compute (`--profile-from-start off`)
CUDA.@profile external = true begin
    sim_step!(sim; remeasure = false)
    CUDA.synchronize()
end
