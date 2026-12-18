# Runs one validation case on one code with optional deterministic 1e-6 velocity perturbation.
#
#     CUDA_VISIBLE_DEVICES=0 julia --project=scripts/validation scripts/validation/run_ens.jl CASE CODE SCALE SEED [TEND] [OUTDIR]
#
# CASE: cylinder100, sphere100, sphere300, sphere3700, tgv1600
# CODE: tl, wl, tlbiot, bsbc
# SEED: 0 = unperturbed; >0 = MersenneTwister(SEED) +-1e-6 perturbation on interior velocity cells
using TurboLily, WaterLily, BiotSavartBCs, CUDA, JLD2, Dates, Random, Printf
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))

case, code = ARGS[1], ARGS[2]
scale = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
seed = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 0
tend = (length(ARGS) >= 5 && ARGS[5] != "-" && !isempty(ARGS[5])) ? parse(Float64, ARGS[5]) : nothing
default_out = joinpath(@__DIR__, "runs")
outdir = length(ARGS) >= 6 ? ARGS[6] : get(ENV, "TURBOLILY_VALIDATION_DIR", default_out)
mkpath(outdir)

backend = code in ("tl", "tlbiot") ? string(TurboLily.use_tiled() ? "tiled" : "generic") : ""
tag = join(filter(!isempty, [case, code, backend, "s$scale", "seed$seed", isnothing(tend) ? "" : "t$(ARGS[5])"]), "_")
outpath = joinpath(outdir, tag * ".jld2")

function perturb_u!(sim, seed::Int)
    seed == 0 && return 0.0
    u = Array(sim.flow.u)
    D = ndims(u) - 1
    rng = MersenneTwister(seed)
    δ = 1.0f-6 .* (2.0f0 .* rand(rng, Float32, size(u)) .- 1.0f0)
    inner = ntuple(d -> 2:(size(u, d) - 1), D)
    u[inner..., :] .+= δ[inner..., :]
    copyto!(sim.flow.u, u)
    copyto!(sim.flow.u⁰, u)
    return 1.0e-6
end

## warm-up compilation on a throwaway copy, so the wall time below is the run's
let w = case_setup(case, code; scale).sim
    sim_step!(w; remeasure = false); sim_step!(w; remeasure = false)
end
GC.gc(true); CUDA.reclaim()

## run
cs = case_setup(case, code; scale)
isnothing(tend) || (cs = merge(cs, (; tend, window = (tend / 2, tend))))
sim = cs.sim
eps_val = perturb_u!(sim, seed)

ts, vals, nsteps = Float64[], Vector{Float64}[], Int[]
record!() = (
    push!(ts, sim_time(sim)); push!(nsteps, length(sim.flow.Δt) - 1);
    push!(vals, cs.kind === :force ? coeffs(sim, cs.A) : [energy(sim)])
)
record!()
CUDA.synchronize(); t0 = time(); nextlog = 0.1
@info "start $tag" size(sim.flow.p) GPU = CUDA.name(CUDA.device()) tend = cs.tend seed eps = eps_val
for t in cs.sample:cs.sample:cs.tend
    sim_step!(sim, t; remeasure = false)
    record!()
    any(isnan, vals[end]) && error("NaN at t=$(ts[end])")
    if t >= nextlog * cs.tend
        el = time() - t0
        @info @sprintf(
            "%s: t=%.1f of %.0f (%.0f%%), %.0f s elapsed, ETA %.0f s",
            tag, t, cs.tend, 100t / cs.tend, el, el * (cs.tend - t) / t
        )
        global nextlog += 0.1
    end
end
CUDA.synchronize(); wall = time() - t0

## save
prov = save_provenance(
    outdir;
    prefix = tag,
    env_dir = @__DIR__,
    extra = Dict("script" => "scripts/validation/run_ens.jl", "case" => case, "code" => code, "backend" => backend, "scale" => scale, "seed" => seed),
)
tl = prov["turbolily"]
commit = tl["commit"] * (tl["dirty"] ? "-dirty" : "")
jldsave(
    outpath; case, code, backend, scale, seed, eps = eps_val,
    t = ts, vals = reduce(hcat, vals), steps = nsteps, wall, kind = cs.kind,
    D = cs.D, window = cs.window, dims = size(sim.flow.p),
    gpu = CUDA.name(CUDA.device()), commit, date = string(now()), provenance = prov,
    versions = Dict(
        "TurboLily" => string(pkgversion(TurboLily)), "WaterLily" => string(pkgversion(WaterLily)),
        "BiotSavartBCs" => string(pkgversion(BiotSavartBCs)), "CUDA" => string(pkgversion(CUDA))
    )
)
@info "done $tag" wall steps = nsteps[end]
