# Profile one developed time step of WaterLily / BiotSavartBCs / TurboLily (512x256x256) under `ncu`.
# Usage:
#   julia --project=scripts/speedup-attribution scripts/speedup-attribution/prof_roofline.jl <case: sphere|biot> <impl: ref|turbo> <backend: auto|generic|tiled> [ckpt_dir] [outdir]
using CUDA, JLD2, Statistics, Printf

include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "bench_setup.jl"))

case, impl, backend = ARGS[1], ARGS[2], ARGS[3]
ckpt_dir = length(ARGS) >= 4 ? abspath(ARGS[4]) : joinpath(@__DIR__, "data", "ckpt")
outdir = length(ARGS) >= 5 ? abspath(ARGS[5]) : joinpath(@__DIR__, "data", "roofline")
impl == "turbo" && (TurboLily.TILED_BACKEND[] = Symbol(backend))

n = 512
ck = load(joinpath(ckpt_dir, "$(case)_$(n).jld2"))
sim = load_state!(make_sim(case, n, impl), ck)
step! = () -> sim_step!(sim; remeasure = false)
reset! = () -> load_state!(sim, ck)

# Warmup >= 20 steps and >= 2.0 s, then measure median step time across 3 repeats
n0 = length(viters(sim.pois))
res = timed_steps(step!, reset!; warmup_steps = 20, warmup_s = 2.0, nreps = 3, nsteps = 15)
mean_v = mean(viters(sim.pois)[(n0 + 1):end])
@printf "ROOFLINE_REF tag=%s_%s_%s ms_step=%.4f min_ms=%.4f std_ms=%.4f mean_vcyc=%.3f cells=%d\n" case impl backend res.median_ms res.min_ms res.std_ms mean_v (n * (n ÷ 2)^2)
flush(stdout)

save_provenance(
    outdir;
    prefix = "ncu_$(case)_$(impl)_$(backend)",
    env_dir = @__DIR__,
    extra = Dict("script" => "scripts/speedup-attribution/prof_roofline.jl", "case" => case, "impl" => impl, "backend" => backend),
)

# Profile exactly one developed step with Nsight Compute (`--profile-from-start off`)
reset!()
for _ in 1:5
    step!()
end
CUDA.synchronize()
CUDA.@profile external = true begin
    step!()
    CUDA.synchronize()
end
