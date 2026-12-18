# Runs one validation case on one code and saves its time series.
#
#     CUDA_VISIBLE_DEVICES=3 julia --project=scripts/validation scripts/validation/run.jl CASE CODE [SCALE] [TEND]
#
# CASE: cylinder100, sphere100, sphere300, sphere3700, tgv1600 (see cases.jl).
# CODE: tl (TurboLily.Simulation), wl (WaterLily on CUDA), tlbiot (TurboLily.BiotSimulation),
#       bsbc (BiotSavartBCs on CUDA). SCALE (default 1) multiplies the resolution.
# TEND (optional, for quick checks of the scripts) ends the run early; the window becomes [TEND/2, TEND].
# TURBOLILY_BACKEND=generic|tiled forces TurboLily's backend (default: auto).
# Output: $TURBOLILY_VALIDATION_DIR (default scripts/validation/runs)/CASE_CODE[_BACKEND]_sSCALE.jld2.
using TurboLily, WaterLily, BiotSavartBCs, CUDA, JLD2, Dates
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))

case, code = ARGS[1], ARGS[2]
scale = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
tend = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : nothing
outdir = get(ENV, "TURBOLILY_VALIDATION_DIR", joinpath(@__DIR__, "runs"))
mkpath(outdir)
backend = code in ("tl", "tlbiot") ? string(TurboLily.use_tiled() ? "tiled" : "generic") : ""
tag = join(filter(!isempty, [case, code, backend, "s$scale", isnothing(tend) ? "" : "t$(ARGS[4])"]), "_")

## warm-up on a throwaway copy, so the wall time below is the run's
let w = case_setup(case, code; scale).sim
    sim_step!(w; remeasure=false); sim_step!(w; remeasure=false)
end
GC.gc(true); CUDA.reclaim()

## run
cs = case_setup(case, code; scale)
isnothing(tend) || (cs = merge(cs, (; tend, window=(tend/2, tend))))
sim = cs.sim
ts, vals, nsteps = Float64[], Vector{Float64}[], Int[]
record!() = (push!(ts, sim_time(sim)); push!(nsteps, length(sim.flow.Δt) - 1);
    push!(vals, cs.kind === :force ? coeffs(sim, cs.A) : [energy(sim)]))
record!()
CUDA.synchronize(); t0 = time(); nextlog = 0.1
@info "start $tag" size(sim.flow.p) GPU=CUDA.name(CUDA.device()) tend=cs.tend
for t in cs.sample:cs.sample:cs.tend
    sim_step!(sim, t; remeasure=false)
    record!()
    any(isnan, vals[end]) && error("NaN at t=$(ts[end])")
    if t >= nextlog * cs.tend
        el = time() - t0
        @info @sprintf("%s: t=%.1f of %.0f (%.0f%%), %.0f s elapsed, about %.0f s left", tag, t, cs.tend,
            100t/cs.tend, el, el*(cs.tend - t)/t)
        global nextlog += 0.1
    end
end
CUDA.synchronize(); wall = time() - t0

## save
prov = save_provenance(
    outdir;
    prefix = tag,
    env_dir = @__DIR__,
    extra = Dict("script" => "scripts/validation/run.jl", "case" => case, "code" => code, "backend" => backend, "scale" => scale),
)
tl = prov["turbolily"]
commit = tl["commit"] * (tl["dirty"] ? "-dirty" : "")
jldsave(joinpath(outdir, tag * ".jld2"); case, code, backend, scale, t=ts, vals=reduce(hcat, vals),
    steps=nsteps, wall, kind=cs.kind, D=cs.D, window=cs.window, dims=size(sim.flow.p),
    gpu=CUDA.name(CUDA.device()), commit, date=string(now()), provenance=prov,
    versions=Dict("TurboLily" => string(pkgversion(TurboLily)), "WaterLily" => string(pkgversion(WaterLily)),
        "BiotSavartBCs" => string(pkgversion(BiotSavartBCs)), "CUDA" => string(pkgversion(CUDA))))
@info "done $tag" wall steps=nsteps[end]
