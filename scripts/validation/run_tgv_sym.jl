# Runs one symmetric 1/8-subdomain Taylor-Green vortex (Re=1600) case, recording
# kinetic energy E(t) and resolved viscous dissipation ν * <|ω|²> * L / U³.
#
#     CUDA_VISIBLE_DEVICES=0 julia --project=scripts/validation scripts/validation/run_tgv_sym.jl N CODE [SEED] [OUTDIR]
using TurboLily, WaterLily, CUDA, JLD2, Random, Printf, Dates
include(joinpath(@__DIR__, "..", "common.jl"))

N = parse(Int, ARGS[1])
code = ARGS[2]  # "wl" or "tl"
seed = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 0
outdir = length(ARGS) >= 4 ? ARGS[4] : get(ENV, "TURBOLILY_VALIDATION_DIR", joinpath(@__DIR__, "runs"))
mkpath(outdir)

backend = code == "tl" ? string(TurboLily.use_tiled() ? "tiled" : "generic") : ""
tag = join(filter(!isempty, ["tgv_sym", code, backend, "N$N", "seed$seed"]), "_")
outpath = joinpath(outdir, tag * ".jld2")

function make_sim(N, code)
    T = Float32; U = T(1); κ = T(π / N); ν = T(1 / (κ * 1600))
    function u0(i, xyz)
        x, y, z = @. xyz * κ
        i == 1 && return -U * sin(x) * cos(y) * cos(z)
        i == 2 && return  U * cos(x) * sin(y) * cos(z)
        return zero(U)
    end
    ctor = code == "tl" ? TurboLily.Simulation : (a...; kw...) -> WaterLily.Simulation(a...; mem = CuArray, kw...)
    return ctor((N, N, N), (0, 0, 0), 1 / κ; U, u0, ν, T, perdir = ())
end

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

omega_sq(I, u) = sum(abs2, WaterLily.ω(I, u))
curl_sq(I, u) = abs2(WaterLily.curl(1, I, u)) + abs2(WaterLily.curl(2, I, u)) + abs2(WaterLily.curl(3, I, u))

function sample_diag!(u_diag, tmp, sim, R, ncells)
    copyto!(u_diag, sim.flow.u)
    WaterLily.BC!(u_diag, (0.0f0, 0.0f0, 0.0f0), false, (), Float32(sim_time(sim)))
    WaterLily.@inside tmp[I] = WaterLily.ke(I, u_diag)
    E = Float64(sum(view(tmp, R))) / ncells / sim.U^2
    WaterLily.@inside tmp[I] = omega_sq(I, u_diag)
    eps_cell = Float64(sum(view(tmp, R))) / ncells * sim.flow.ν * sim.L / sim.U^3
    WaterLily.@inside tmp[I] = curl_sq(I, u_diag)
    eps_edge = Float64(sum(view(tmp, R))) / ncells * sim.flow.ν * sim.L / sim.U^3
    return [E, eps_cell, eps_edge]
end

# Warm up compilation on a small 32³ copy
let w = make_sim(32, code)
    uw = similar(w.flow.u); tw = similar(w.flow.p)
    sim_step!(w; remeasure = false); sim_step!(w; remeasure = false)
    sample_diag!(uw, tw, w, WaterLily.inside(w.flow.p), 32^3)
end
GC.gc(true); CUDA.reclaim()

sim = make_sim(N, code)
eps_val = perturb_u!(sim, seed)
u_diag = similar(sim.flow.u); tmp = similar(sim.flow.p)
R = WaterLily.inside(sim.flow.p); ncells = Float64(N^3)

tend = 20.0; sample = 0.05
ts, vals, nsteps = Float64[], Vector{Float64}[], Int[]
record!() = (
    push!(ts, sim_time(sim)); push!(nsteps, length(sim.flow.Δt) - 1);
    push!(vals, sample_diag!(u_diag, tmp, sim, R, ncells))
)
record!()
CUDA.synchronize(); t0 = time(); nextlog = 0.2
@info "start $tag" N GPU = CUDA.name(CUDA.device()) seed
for t in sample:sample:tend
    sim_step!(sim, t; remeasure = false)
    record!()
    any(isnan, vals[end]) && error("NaN at t=$(ts[end])")
    if t >= nextlog * tend
        @info @sprintf("%s: t=%.1f/%.0f (%.0f%%) %.1fs", tag, t, tend, 100t / tend, time() - t0)
        global nextlog += 0.2
    end
end
CUDA.synchronize(); wall = time() - t0

prov = save_provenance(
    outdir;
    prefix = tag,
    env_dir = @__DIR__,
    extra = Dict("script" => "scripts/validation/run_tgv_sym.jl", "N" => N, "code" => code, "backend" => backend, "seed" => seed),
)
tl = prov["turbolily"]
commit = tl["commit"] * (tl["dirty"] ? "-dirty" : "")
jldsave(
    outpath; case = "tgv_sym", code, backend, N, scale = N ÷ 64, seed, eps = eps_val,
    t = ts, vals = reduce(hcat, vals), steps = nsteps, wall, kind = :tgv_sym,
    D = N, window = (0.0, tend), dims = size(sim.flow.p),
    gpu = CUDA.name(CUDA.device()), commit, date = string(now()), provenance = prov,
    versions = Dict(
        "TurboLily" => string(pkgversion(TurboLily)), "WaterLily" => string(pkgversion(WaterLily)),
        "CUDA" => string(pkgversion(CUDA))
    )
)
@info "done $tag" wall steps = nsteps[end] E20 = vals[end][1]
