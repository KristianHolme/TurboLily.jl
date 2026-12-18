# End-to-end step-time benchmark suite comparing WaterLily / BiotSavartBCs (ref) and
# TurboLily (turbo, turbo-tiled, turbo-generic) from developed-flow checkpoints.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=3 julia --project=scripts/benchmarks scripts/benchmarks/suite.jl \
#     [--impl ref|turbo|turbo-tiled|turbo-generic] [--outdir data/benchmarks] \
#     [--tag NAME] [--bench-dir PATH] [--standalone] [case:p ...]
#
# Default cases (when omitted): the 17 standard WaterLily-Benchmarks 3D cases (or
# built-in sphere:3 sphere-biotsavart:3 tgv:6 if WaterLily-Benchmarks is unavailable).
using WaterLily, BiotSavartBCs, StaticArrays, CUDA, JLD2, DataFrames, Printf, Statistics
import TurboLily

include(joinpath(@__DIR__, "..", "common.jl"))

const DEFAULT_CASES = [
    "tgv:6", "tgv:7", "tgv:8",
    "tgv-periodic:6", "tgv-periodic:7",
    "sphere:3", "sphere:4", "sphere:5",
    "sphere-biotsavart:3", "sphere-biotsavart:4",
    "cylinder:4", "cylinder:5",
    "donut:5", "donut:6",
    "jelly-biotsavart:5", "jelly-biotsavart:6", "jelly-biotsavart:7",
]

const CHK_MAX_P = Dict(
    "tgv" => 8, "tgv-periodic" => 7,
    "sphere" => 5, "sphere-biotsavart" => 4,
    "cylinder" => 5, "cylinder-biotsavart" => 5,
    "donut" => 6, "jelly-biotsavart" => 7,
)

function parse_args(args)
    impl = "turbo"
    outdir = default_datadir("benchmarks")
    tag = ""
    bench_dir = get(ENV, "TURBOLILY_BENCH_DIR", joinpath(REPO_ROOT, "dev", "eco", "bench-gpu"))
    standalone = false
    nreps = 5
    nsteps = 25
    warmup_s = 2.0
    cases = String[]
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--impl"
            impl = args[i + 1]; i += 2
        elseif a == "--outdir"
            outdir = abspath(args[i + 1]); i += 2
        elseif a == "--tag"
            tag = args[i + 1]; i += 2
        elseif a == "--bench-dir"
            bench_dir = abspath(args[i + 1]); i += 2
        elseif a == "--standalone"
            standalone = true; i += 1
        elseif a == "--nreps"
            nreps = parse(Int, args[i + 1]); i += 2
        elseif a == "--nsteps"
            nsteps = parse(Int, args[i + 1]); i += 2
        elseif a == "--warmup-s"
            warmup_s = parse(Float64, args[i + 1]); i += 2
        else
            push!(cases, a); i += 1
        end
    end
    return (; impl, outdir, tag, bench_dir, standalone, nreps, nsteps, warmup_s, cases)
end

const OPTS = parse_args(ARGS)
const IS_TURBO = startswith(OPTS.impl, "turbo")
if OPTS.impl == "turbo-tiled"
    TurboLily.TILED_BACKEND[] = :tiled
elseif OPTS.impl == "turbo-generic"
    TurboLily.TILED_BACKEND[] = :generic
elseif OPTS.impl == "turbo"
    TurboLily.TILED_BACKEND[] = :auto
elseif OPTS.impl != "ref"
    error("Unknown --impl $(OPTS.impl); expected ref, turbo, turbo-tiled, or turbo-generic")
end

const CASES_FILE = joinpath(OPTS.bench_dir, "src", "cases.jl")
const CKPT_DIR = joinpath(OPTS.bench_dir, "checkpoints")
const HAS_WB = !OPTS.standalone && isfile(CASES_FILE) && isdir(CKPT_DIR)

module Cases
    using WaterLily, StaticArrays
    import BiotSavartBCs, TurboLily
    if Main.IS_TURBO
        const Simulation, BiotSimulation = TurboLily.Simulation, TurboLily.BiotSimulation
    else
        const Simulation, BiotSimulation = WaterLily.Simulation, BiotSavartBCs.BiotSimulation
    end
    if Main.HAS_WB
        include(Main.CASES_FILE)
    else
        function tgv(p, backend; Re = 1600, T = Float32, periodic = false)
            L = 2^p; U = T(1); κ = T((periodic ? 2π : π) / L); ν = T(1 / (κ * Re))
            function u0(i, xyz)
                x, y, z = @. xyz * κ
                i == 1 && return -U * sin(x) * cos(y) * cos(z)
                i == 2 && return U * cos(x) * sin(y) * cos(z)
                return zero(U)
            end
            return Simulation((L, L, L), (0, 0, 0), 1 / κ; U, u0, ν, T, mem = backend, perdir = periodic ? (1, 2, 3) : ())
        end
        tgv_periodic(p, backend; kwargs...) = tgv(p, backend; periodic = true, kwargs...)

        function sphere(p, backend; Re = 3700, U = 1, T = Float32, biot = false)
            D = 2^p; ν = T(U * D / Re)
            L = (16D, 6D, 6D)
            center = @SVector T[1.5f0 * D, 3.0f0 * D, 3.0f0 * D]; radius = T(D / 2)
            body = AutoBody((x, t) -> √sum(abs2, x .- center) - radius)
            biot && return BiotSimulation(L, (U, 0, 0), D; U, ν, body, T, mem = backend)
            return Simulation(L, (U, 0, 0), D; U, ν, body, T, mem = backend, exitBC = true)
        end
        sphere_biotsavart(p, backend; kwargs...) = sphere(p, backend; biot = true, kwargs...)
    end

    function sphere_scaled(p, factor::Real, backend; Re = 3700, U = 1, T = Float32, biot = false)
        D = Int(round(factor * 2^p)); ν = T(U * D / Re)
        L = (16D, 6D, 6D)
        center = @SVector T[1.5f0 * D, 3.0f0 * D, 3.0f0 * D]; radius = T(D / 2)
        body = AutoBody((x, t) -> √sum(abs2, x .- center) - radius)
        biot && return BiotSimulation(L, (U, 0, 0), D; U, ν, body, T, mem = backend)
        return Simulation(L, (U, 0, 0), D; U, ν, body, T, mem = backend, exitBC = true)
    end
end

function build_case(token::AbstractString)
    cname, pstr = split(token, ':')
    p = parse(Int, pstr)
    if cname == "sphere-2p5"
        sim = Cases.sphere_scaled(p, 2.5, CuArray)
        return sim, "sphere_$(p)_Float32.jld2", 2.5, false
    elseif cname == "sphere-3"
        sim = Cases.sphere_scaled(p, 3, CuArray)
        return sim, "sphere_$(p)_Float32.jld2", 3.0, false
    elseif cname == "sphere-biotsavart-3"
        sim = Cases.sphere_scaled(p, 3, CuArray; biot = true)
        return sim, "sphere-biotsavart_$(p)_Float32.jld2", 3.0, false
    elseif cname == "sphere-biotsavart-6"
        sim = Cases.sphere_scaled(p, 6, CuArray; biot = true)
        return sim, "sphere-biotsavart_$(p)_Float32.jld2", 6.0, false
    else
        fn = Symbol(replace(cname, "-" => "_"))
        isdefined(Cases, fn) || error("Case $cname unavailable (HAS_WB=$HAS_WB)")
        sim = getfield(Cases, fn)(p, CuArray)
        moving = cname in ("cylinder", "cylinder-biotsavart", "jelly-biotsavart")
        if HAS_WB
            pmax = CHK_MAX_P[cname]
            src_p = min(p, pmax)
            sc = p > pmax ? Float64(2^(p - pmax)) : 1.0
            return sim, "$(cname)_$(src_p)_Float32.jld2", sc, moving
        else
            return sim, "", 1.0, moving
        end
    end
end

viters(p) = p isa TurboLily.TPoisson ? p.n :
           p isa TurboLily.TBiotPoisson ? p.pois.n :
           p isa WaterLily.MultiLevelPoisson ? p.n : p.ml.n
backend_tag() = IS_TURBO ? (TurboLily.use_tiled() ? "tiled" : "generic") : "ref"
live_gib() = try CUDA.used_memory() / 2^30 catch; (CUDA.total_memory() - CUDA.free_memory()) / 2^30 end

case_list = isempty(OPTS.cases) ? (HAS_WB ? DEFAULT_CASES : ["sphere:3", "sphere-biotsavart:3", "tgv:6"]) : OPTS.cases
gpu_slug = replace(CUDA.name(CUDA.device()), r"[^A-Za-z0-9]+" => "_")
out_tag = isempty(OPTS.tag) ? "$(OPTS.impl)_$(gpu_slug)" : OPTS.tag

mkpath(OPTS.outdir)
save_provenance(
    OPTS.outdir;
    prefix = "suite_$(out_tag)",
    env_dir = @__DIR__,
    extra = Dict("script" => "scripts/benchmarks/suite.jl", "impl" => OPTS.impl, "backend" => backend_tag(), "has_wb" => HAS_WB),
)

rows = DataFrame(
    case = String[], p = Int[], scale = Float64[], cells = Int[],
    impl = String[], backend = String[],
    median_ms = Float64[], min_ms = Float64[], std_ms = Float64[], ns_per_cell = Float64[],
    mean_vcycles = Float64[], mem_gib = Float64[], gpu = String[], status = String[],
)

for token in case_list
    cname, pstr = split(token, ':')
    p = parse(Int, pstr)
    if IS_TURBO && cname == "cylinder-biotsavart"
        @info "skip" token reason = "periodic BiotSavartBCs unsupported in TurboLily"
        continue
    end
    row = try
        sim, fname, sc, moving = build_case(token)
        ckpt_path = isempty(fname) ? "" : joinpath(CKPT_DIR, fname)
        if !isempty(ckpt_path) && isfile(ckpt_path)
            reset! = () -> begin
                WaterLily.load!(sim.flow; fname, dir = CKPT_DIR, scale = sc)
                measure!(sim)
                sc > 1 && WaterLily.BC!(sim.flow.u, sim.flow.uBC, sim.flow.exitBC, sim.flow.perdir, WaterLily.time(sim.flow))
                GC.gc(false); CUDA.reclaim()
            end
        else
            # Standalone fallback: advance 30 steps to develop flow, snapshot in host memory
            for _ in 1:30
                sim_step!(sim; remeasure = moving)
            end
            CUDA.synchronize()
            u0 = Array(sim.flow.u); p0 = Array(sim.flow.p); dt0 = copy(sim.flow.Δt)
            reset! = () -> begin
                copyto!(sim.flow.u, u0); copyto!(sim.flow.u⁰, u0); copyto!(sim.flow.f, u0)
                copyto!(sim.flow.p, p0)
                empty!(sim.flow.Δt); append!(sim.flow.Δt, dt0)
                moving && measure!(sim)
                GC.gc(false); CUDA.reclaim()
            end
        end

        step! = () -> sim_step!(sim; remeasure = moving)
        res = timed_steps(step!, reset!; warmup_steps = 50, warmup_s = OPTS.warmup_s, nreps = OPTS.nreps, nsteps = OPTS.nsteps)
        med_ms = res.median_ms
        min_ms = res.min_ms
        sd_ms = res.std_ms
        nv = viters(sim.pois)
        expected_n = 2 * OPTS.nreps * OPTS.nsteps
        vc = length(nv) >= expected_n ? 2 * mean(@view nv[(end - expected_n + 1):end]) : NaN
        cells = prod(size(sim.flow.p) .- 2)
        nscell = med_ms * 1.0e6 / cells
        mem = live_gib()
        bname = backend_tag()
        gname = CUDA.name(CUDA.device())
        @printf "%-22s %-13s %-7s scale=%-4g %10d cells  med=%8.3f ms (min=%8.3f, std=%6.3f)  %6.3f ns/cell  V=%5.2f  %5.1f GiB\n" token OPTS.impl bname sc cells med_ms min_ms sd_ms nscell vc mem
        sim = nothing; GC.gc(true); CUDA.reclaim()
        (String(cname), p, sc, cells, OPTS.impl, bname, med_ms, min_ms, sd_ms, nscell, vc, mem, gname, "ok")
    catch e
        GC.gc(true); CUDA.reclaim()
        msg = replace(first(sprint(showerror, e), 180), '\n' => ' ', ',' => ';')
        @warn "failed" token error = msg
        (String(cname), p, 1.0, 0, OPTS.impl, backend_tag(), NaN, NaN, NaN, NaN, NaN, NaN, CUDA.name(CUDA.device()), "error: $msg")
    end
    push!(rows, row)
end

csv_path = joinpath(OPTS.outdir, "suite_$(out_tag).csv")
open(csv_path, "w") do io
    println(io, join(names(rows), ","))
    for r in eachrow(rows)
        vals = map(names(rows)) do nm
            v = r[nm]
            v isa AbstractString ? "\"" * replace(v, "\"" => "\"\"") * "\"" :
            v isa AbstractFloat ? (isnan(v) ? "NaN" : @sprintf("%.4f", v)) : string(v)
        end
        println(io, join(vals, ","))
    end
end
@info "wrote" csv_path
