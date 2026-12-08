# Time one simulation from a developed-flow checkpoint and attribute its GPU time to the
# solver phases of phases.jl.
#
#   julia --project=scripts/speedup-attribution scripts/speedup-attribution/bench.jl <case> <n> <impl> <variant> [outdir] [ckptdir]
#
# case    sphere | biot | sphere-moving | biot-moving
# n       grid is n × n/2 × n/2, sphere diameter n/4 (Re 3700)
# impl    ref (WaterLily 1.12.0 / BiotSavartBCs 1.2.0) | turbo
# variant native   package sim_step! (wall time only)
#         ph       instrumented step, all optimizations on
#         notiled | nographs | noreg | fullfmm | fullvort   TurboLily ablations
#
# Writes <outdir>/<case>_<n>_<impl>_<variant>.jld2. Needs <ckptdir>/<case>_<n>.jld2 (develop.jl).
include(joinpath(@__DIR__, "bench_setup.jl"))
using JLD2, DataFrames, Statistics
##
# utilities
# NVTX ranges as (name, start, stop), from the start/end records of the profile
function nvtx_ranges(nv)
    open = Dict{Int, Tuple{String, Float64}}()
    out = Tuple{String, Float64, Float64}[]
    for k in eachindex(nv.id)
        if nv.type[k] == :start
            open[nv.id[k]] = (nv.name[k], nv.start[k])
        elseif nv.type[k] == :end && haskey(open, nv.id[k])
            name, t0 = pop!(open, nv.id[k])
            push!(out, (name, t0, nv.start[k]))
        end
    end
    return sort!(out; by = x -> x[2])
end

# innermost range containing time t (ranges are nested or disjoint); "step" means unattributed
function phase_at(ranges, t)
    best = "outside"; bt = -Inf
    for (name, a, b) in ranges
        a > t && break
        if a <= t <= b && a > bt
            best = name; bt = a
        end
    end
    return best == "step" ? "other" : best
end

const LAUNCH_CALLS = ("cuLaunchKernel", "cuLaunchKernelEx", "cuGraphLaunch", "cuMemcpyHtoDAsync_v2",
    "cuMemcpyDtoHAsync_v2", "cuMemsetD8Async", "cuMemsetD32Async", "cuMemsetD16Async", "cuMemcpyDtoDAsync_v2")

"Per-phase device time, kernel count and host launch count, per step."
function attribute(res, nsteps)
    ranges = nvtx_ranges(res.nvtx)
    h = res.host
    hostt = Dict{Int, Float64}()
    for k in eachindex(h.id)
        (h.name[k] in LAUNCH_CALLS || startswith(h.name[k], "cuLaunch")) && (hostt[h.id[k]] = h.start[k])
    end
    d = res.device
    rows = DataFrame(phase = String[], name = String[], ms = Float64[], kind = Symbol[])
    for k in eachindex(d.id)
        t = get(hostt, d.id[k], NaN)
        ph = isnan(t) ? "unmatched" : phase_at(ranges, t)
        nm = d.name[k]
        kind = startswith(nm, "[copy device to") ? :dtoh : startswith(nm, "[") ? :copy : :kernel
        push!(rows, (ph, first(nm, 120), 1.0e3 * (d.stop[k] - d.start[k]), kind))
    end
    rows = filter(r -> r.phase != "outside", rows)
    phases = combine(
        groupby(rows, :phase), :ms => (x -> sum(x) / nsteps) => :dev_ms,
        :kind => (x -> count(==(:kernel), x) / nsteps) => :kernels,
        :kind => (x -> count(==(:dtoh), x) / nsteps) => :dtoh
    )
    # host launch calls per phase (a CUDA graph launch counts once)
    launches = Dict{String, Float64}()
    for k in eachindex(h.id)
        nm = h.name[k]
        (startswith(nm, "cuLaunch") || nm == "cuGraphLaunch") || continue
        ph = phase_at(ranges, h.start[k])
        ph == "outside" && continue
        launches[ph] = get(launches, ph, 0.0) + 1 / nsteps
    end
    phases.launches = [get(launches, p, 0.0) for p in phases.phase]
    counts = Dict{String, Float64}()
    for (name, _, _) in ranges
        counts[name] = get(counts, name, 0.0) + 1 / nsteps
    end
    phases.calls = [get(counts, p, 0.0) for p in phases.phase]
    kernels = combine(groupby(rows, [:phase, :name]), :ms => (x -> sum(x) / nsteps) => :dev_ms, nrow => :n)
    kernels.n ./= nsteps
    sort!(kernels, :dev_ms; rev = true)
    stepwall = [1.0e3 * (b - a) for (name, a, b) in ranges if name == "step"]
    return phases, kernels, stepwall
end
##
# setup
case, n, impl, variant = ARGS[1], parse(Int, ARGS[2]), ARGS[3], ARGS[4]
outdir = length(ARGS) >= 5 ? ARGS[5] : joinpath(@__DIR__, "data", "runs")
ckptdir = length(ARGS) >= 6 ? ARGS[6] : joinpath(@__DIR__, "data", "ckpt")
moving = endswith(case, "moving")
tag = "$(case)_$(n)_$(impl)_$(variant)"
TL.TILED_BACKEND[] = (variant == "notiled" ? :generic : :auto)
ck = load(joinpath(ckptdir, "$(case)_$(n).jld2"))
sim = make_sim(case, n, impl)
load_state!(sim, ck)
variant == "noreg" && clear_reg!(sim.pois)
USE_GRAPHS[] = variant != "nographs"
INCR_FMM[] = variant ∉ ("fullfmm", "fullvort")
INCR_VORT[] = variant != "fullvort"
native = variant == "native"
step! = native ? (() -> sim_step!(sim; remeasure = moving)) : (() -> phase_step!(sim; remeasure = moving))
nsteps = n >= 512 ? 15 : 30
nreps = 3
@info "run" tag device = CUDA.name(CUDA.device())
##
# warm-up: compilation and CUDA-graph capture
for _ in 1:20
    step!()
end
CUDA.synchronize()
##
# wall time: minimum over repeats of the mean step, each repeat restarted from the checkpoint
wall = Float64[]
npois = Float64[]
for _ in 1:nreps
    load_state!(sim, ck)
    n0 = length(viters(sim.pois))
    CUDA.synchronize()
    t0 = time_ns()
    for _ in 1:nsteps
        step!()
    end
    CUDA.synchronize()
    push!(wall, (time_ns() - t0) / 1.0e6 / nsteps)
    push!(npois, mean(viters(sim.pois)[(n0 + 1):end]))
end
@info "wall" tag minimum(wall) wall npois
##
# profile: device time per phase (instrumented variants only)
phases, kernels, stepwall = nothing, nothing, Float64[]
if !native
    # the same steps as each timing repeat
    nprof = nsteps
    load_state!(sim, ck)
    CUDA.synchronize()
    res = CUDA.@profile trace = true begin
        for _ in 1:nprof
            NVTX.@range "step" step!()
        end
        CUDA.synchronize()
    end
    phases, kernels, stepwall = attribute(res, nprof)
    show(stdout, MIME"text/plain"(), sort(phases, :dev_ms; rev = true)); println()
end
##
# one "pass": copy of a full-grid Float32 scalar field (read 4 B + write 4 B per cell)
src_ = CUDA.rand(Float32, size(sim.flow.p)); dst_ = similar(src_)
tpass = minimum(1.0e3 * CUDA.@elapsed(copyto!(dst_, src_)) for _ in 1:30)
src_ = dst_ = nothing
@info "pass" tpass bandwidth_GBs = 8 * length(sim.flow.p) / tpass / 1.0e6
##
mkpath(outdir)
jldsave(
    joinpath(outdir, "$tag.jld2");
    case, n, impl, variant, wall, npois, phases, kernels, stepwall, tpass,
    gpu = CUDA.name(CUDA.device()), cells = n * (n ÷ 2)^2
)
