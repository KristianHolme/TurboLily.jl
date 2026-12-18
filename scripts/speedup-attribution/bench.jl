# Time one simulation from a developed-flow checkpoint and attribute its GPU time to
# solver phases.
#
#   julia --project=scripts/speedup-attribution scripts/speedup-attribution/bench.jl <case> <n> <impl> <variant> [outdir] [ckptdir]
#
# case    sphere | biot | sphere-moving | biot-moving
# n       grid is n × n/2 × n/2, sphere diameter n/4 (Re 3700)
# impl    ref (WaterLily 58ca859 / BiotSavartBCs 1.2.0) | turbo
# variant native | ph | noreg | notiled
#
# Writes <outdir>/<case>_<n>_<impl>_<variant>.jld2 and metadata.toml + Manifest.toml.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "bench_setup.jl"))
using JLD2, DataFrames, Statistics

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

const LAUNCH_CALLS = (
    "cuLaunchKernel", "cuLaunchKernelEx", "cuGraphLaunch", "cuMemcpyHtoDAsync_v2",
    "cuMemcpyDtoHAsync_v2", "cuMemsetD8Async", "cuMemsetD32Async", "cuMemsetD16Async", "cuMemcpyDtoDAsync_v2",
)

function _host_maps(res)
    h = res.host
    hostt = Dict{Int, Float64}()
    launch_ids = Set{Int}()
    for k in eachindex(h.id)
        nm = h.name[k]
        (nm in LAUNCH_CALLS || startswith(nm, "cuLaunch")) && (hostt[h.id[k]] = h.start[k])
        (startswith(nm, "cuLaunch") || nm == "cuGraphLaunch") && push!(launch_ids, h.id[k])
    end
    return hostt, launch_ids
end

function _summarize_rows(rows, ranges, launch_ids, hostt, d_ids, nsteps; count_calls_from_transitions::Bool = false)
    phases = combine(
        groupby(rows, :phase),
        :ms => (x -> sum(x) / nsteps) => :dev_ms,
        :kind => (x -> count(==(:kernel), x) / nsteps) => :kernels,
        :kind => (x -> count(==(:dtoh), x) / nsteps) => :dtoh,
    )
    launches = Dict{String, Float64}()
    if count_calls_from_transitions
        id_counts = Dict{Int, Int}()
        for (i, ph) in enumerate(rows.phase)
            id = rows.did[i]
            id in launch_ids && (id_counts[id] = get(id_counts, id, 0) + 1)
        end
        for (i, ph) in enumerate(rows.phase)
            id = rows.did[i]
            id in launch_ids && (launches[ph] = get(launches, ph, 0.0) + 1.0 / id_counts[id] / nsteps)
        end
        calls = Dict{String, Float64}()
        prev = ""
        for ph in rows.phase
            if ph != prev
                calls[ph] = get(calls, ph, 0.0) + 1.0 / nsteps
                prev = ph
            end
        end
    else
        h = d_ids
        for k in eachindex(h.id)
            nm = h.name[k]
            (startswith(nm, "cuLaunch") || nm == "cuGraphLaunch") || continue
            ph = phase_at(ranges, h.start[k])
            ph == "outside" && continue
            launches[ph] = get(launches, ph, 0.0) + 1.0 / nsteps
        end
        calls = Dict{String, Float64}()
        for (name, _, _) in ranges
            calls[name] = get(calls, name, 0.0) + 1.0 / nsteps
        end
    end
    phases.launches = [get(launches, p, 0.0) for p in phases.phase]
    phases.calls = [get(calls, p, 0.0) for p in phases.phase]
    kernels = combine(groupby(rows, [:phase, :name]), :ms => (x -> sum(x) / nsteps) => :dev_ms, nrow => :n)
    kernels.n ./= nsteps
    sort!(kernels, :dev_ms; rev = true)
    stepwall = [1.0e3 * (b - a) for (name, a, b) in ranges if name == "step"]
    return phases, kernels, stepwall
end

function attribute_nvtx(res, nsteps)
    ranges = nvtx_ranges(res.nvtx)
    hostt, launch_ids = _host_maps(res)
    d = res.device
    rows = DataFrame(phase = String[], name = String[], ms = Float64[], kind = Symbol[], did = Int[])
    for k in eachindex(d.id)
        t = get(hostt, d.id[k], NaN)
        ph = isnan(t) ? "unmatched" : phase_at(ranges, t)
        ph == "outside" && continue
        nm = d.name[k]
        kind = startswith(nm, "[copy device to") ? :dtoh : startswith(nm, "[") ? :copy : :kernel
        push!(rows, (ph, first(nm, 120), 1.0e3 * (d.stop[k] - d.start[k]), kind, d.id[k]))
    end
    return _summarize_rows(rows, ranges, launch_ids, hostt, res.host, nsteps; count_calls_from_transitions = false)
end

function attribute_turbo(res, nsteps)
    ranges = nvtx_ranges(res.nvtx)
    hostt, launch_ids = _host_maps(res)
    d = res.device
    st = TurboPhaseState()
    rows = DataFrame(phase = String[], name = String[], ms = Float64[], kind = Symbol[], did = Int[])
    for k in eachindex(d.id)
        t = get(hostt, d.id[k], NaN)
        if !isnan(t) && phase_at(ranges, t) == "outside"
            continue
        end
        nm = d.name[k]
        kind = startswith(nm, "[copy device to") ? :dtoh : startswith(nm, "[") ? :copy : :kernel
        ph = classify_turbo_kernel!(st, nm, kind)
        push!(rows, (ph, first(nm, 120), 1.0e3 * (d.stop[k] - d.start[k]), kind, d.id[k]))
    end
    return _summarize_rows(rows, ranges, launch_ids, hostt, res.host, nsteps; count_calls_from_transitions = true)
end

case, n, impl, variant = ARGS[1], parse(Int, ARGS[2]), ARGS[3], ARGS[4]
outdir = length(ARGS) >= 5 ? abspath(ARGS[5]) : joinpath(@__DIR__, "data", "runs")
ckptdir = length(ARGS) >= 6 ? abspath(ARGS[6]) : joinpath(@__DIR__, "data", "ckpt")
moving = endswith(case, "moving")
tag = "$(case)_$(n)_$(impl)_$(variant)"
TL.TILED_BACKEND[] = (variant == "notiled" ? :generic : :auto)

ck = load(joinpath(ckptdir, "$(case)_$(n).jld2"))
sim = make_sim(case, n, impl)
load_state!(sim, ck)
variant == "noreg" && clear_reg!(sim.pois)

native = variant == "native"
step! = if impl == "ref" && !native
    () -> phase_step!(sim; remeasure = moving)
else
    () -> sim_step!(sim; remeasure = moving)
end
reset! = () -> begin
    load_state!(sim, ck)
    variant == "noreg" && clear_reg!(sim.pois)
end

nsteps = n >= 512 ? 15 : 30
nreps = 5
@info "run" tag device = CUDA.name(CUDA.device())

# Warmup >= 20 steps and >= 2.0 s, then measure nreps repeats from checkpoint
res = timed_steps(step!, reset!; warmup_steps = 20, warmup_s = 2.0, nreps, nsteps)
wall = res.times_ms
wall_med = res.median_ms
wall_min = res.min_ms
wall_std = res.std_ms
nv = viters(sim.pois)
tail = @view nv[max(1, length(nv) - 2 * nreps * nsteps + 1):end]
npois = Float64[mean(@view tail[((r - 1) * 2 * nsteps + 1):min(length(tail), r * 2 * nsteps)]) for r in 1:nreps]
@info "wall" tag wall_med wall_min wall_std wall npois

phases, kernels, stepwall = nothing, nothing, Float64[]
if !native
    nprof = nsteps
    reset!()
    CUDA.synchronize()
    res = CUDA.@profile trace = true begin
        for _ in 1:nprof
            NVTX.@range "step" step!()
        end
        CUDA.synchronize()
    end
    phases, kernels, stepwall = impl == "ref" ? attribute_nvtx(res, nprof) : attribute_turbo(res, nprof)
    show(stdout, MIME"text/plain"(), sort(phases, :dev_ms; rev = true)); println()
end

# Scalar-copy pass benchmark: >= 0.5 s warmup + median
src_ = CUDA.rand(Float32, size(sim.flow.p)); dst_ = similar(src_)
tpass_0 = time()
while time() - tpass_0 < 0.5
    copyto!(dst_, src_); CUDA.synchronize()
end
tpass = median(1.0e3 * CUDA.@elapsed(copyto!(dst_, src_)) for _ in 1:30)
src_ = dst_ = nothing
@info "pass" tpass bandwidth_GBs = 8 * length(sim.flow.p) / tpass / 1.0e6

mkpath(outdir)
prov = save_provenance(
    outdir;
    prefix = tag,
    env_dir = @__DIR__,
    extra = Dict("script" => "scripts/speedup-attribution/bench.jl", "case" => case, "n" => n, "impl" => impl, "variant" => variant),
)
jldsave(
    joinpath(outdir, "$tag.jld2");
    case, n, impl, variant, wall, wall_med, wall_min, wall_std, timing_stat = "median",
    npois, phases, kernels, stepwall, tpass, provenance = prov,
    gpu = CUDA.name(CUDA.device()), cells = n * (n ÷ 2)^2,
)
