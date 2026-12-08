# Develop the flow of one case with TurboLily and save the state as a checkpoint for bench.jl.
#
#   julia --project=scripts/speedup-attribution scripts/speedup-attribution/develop.jl <case> <n> [t_end] [ckpt_dir]
#
# t_end is in convective times (default 3).
include(joinpath(@__DIR__, "bench_setup.jl"))
using JLD2
##
case, n = ARGS[1], parse(Int, ARGS[2])
t_end = length(ARGS) > 2 ? parse(Float64, ARGS[3]) : 3.0
ckptdir = length(ARGS) > 3 ? ARGS[4] : joinpath(@__DIR__, "data", "ckpt")
sim = make_sim(case, n, "turbo")
moving = endswith(case, "moving")
t0 = time()
sim_step!(sim, t_end; remeasure = moving)
CUDA.synchronize()
@info "developed" case n steps = length(sim.flow.Δt) wall = time() - t0 mean_vcycles = sum(sim.pois.n[(end - 19):end]) / 20
##
mkpath(ckptdir)
jldsave(
    joinpath(ckptdir, "$(case)_$(n).jld2");
    u = Array(sim.flow.u), p = Array(sim.flow.p), dt = copy(sim.flow.Δt)
)
