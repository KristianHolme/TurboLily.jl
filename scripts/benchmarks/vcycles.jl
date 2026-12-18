# Measure step-time scaling against forced multigrid V-cycles per projection (1, 2, 4, 8)
# plus default (tol=2e-3, speculative 1-cycle active) on the Re=3700 sphere benchmark.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=3 julia --project=scripts/benchmarks scripts/benchmarks/vcycles.jl \
#     [--cases sphere,biot] [--sizes 256,512] [--cycles 1,2,4,8] \
#     [--backend auto|generic|tiled] [--outdir data/benchmarks] [--ckptdir PATH] [--tag NAME]
using CUDA, WaterLily, BiotSavartBCs, TurboLily, StaticArrays, JLD2, DataFrames, Statistics, Printf

include(joinpath(@__DIR__, "..", "common.jl"))

function parse_args(args)
    cases = ["sphere", "biot"]
    sizes = [256, 512]
    cycles = [1, 2, 4, 8]
    backend = :auto
    outdir = default_datadir("benchmarks")
    ckptdir = ""
    tag = ""
    nreps = 5
    nsteps = 15
    warmup_s = 2.0
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--cases"
            cases = split(args[i + 1], ','); i += 2
        elseif a == "--sizes"
            sizes = parse.(Int, split(args[i + 1], ',')); i += 2
        elseif a == "--cycles"
            cycles = parse.(Int, split(args[i + 1], ',')); i += 2
        elseif a == "--backend"
            backend = Symbol(args[i + 1]); i += 2
        elseif a == "--outdir"
            outdir = abspath(args[i + 1]); i += 2
        elseif a == "--ckptdir"
            ckptdir = abspath(args[i + 1]); i += 2
        elseif a == "--tag"
            tag = args[i + 1]; i += 2
        elseif a == "--nreps"
            nreps = parse(Int, args[i + 1]); i += 2
        elseif a == "--nsteps"
            nsteps = parse(Int, args[i + 1]); i += 2
        elseif a == "--warmup-s"
            warmup_s = parse(Float64, args[i + 1]); i += 2
        else
            error("Unknown argument: $a")
        end
    end
    return (; cases, sizes, cycles, backend, outdir, ckptdir, tag, nreps, nsteps, warmup_s)
end

const OPTS = parse_args(ARGS)
TurboLily.TILED_BACKEND[] = OPTS.backend

function make_sphere(case::AbstractString, n::Int, impl::AbstractString)
    dims = (n, n ÷ 2, n ÷ 2)
    L = n ÷ 4
    c = SA[n / 4, n / 4, n / 4] .|> Float32
    R = Float32(L / 2)
    body = AutoBody((x, t) -> √sum(abs2, x .- c) - R)
    kw = (; ν = Float32(L / 3700), body, T = Float32)
    biot = case == "biot"
    if impl == "turbo"
        return biot ? TurboLily.BiotSimulation(dims, (1, 0, 0), L; kw...) : TurboLily.Simulation(dims, (1, 0, 0), L; kw...)
    else
        return biot ? BiotSimulation(dims, (1, 0, 0), L; mem = CuArray, kw...) : WaterLily.Simulation(dims, (1, 0, 0), L; mem = CuArray, kw...)
    end
end

function get_checkpoint(case::AbstractString, n::Int, ckptdir::AbstractString)
    if !isempty(ckptdir)
        p = joinpath(ckptdir, "$(case)_$(n).jld2")
        isfile(p) && return load(p)
    end
    sim = make_sphere(case, n, "turbo")
    sim_step!(sim, 3.0; remeasure = false)
    CUDA.synchronize()
    ck = Dict("u" => Array(sim.flow.u), "p" => Array(sim.flow.p), "dt" => copy(sim.flow.Δt))
    if !isempty(ckptdir)
        mkpath(ckptdir)
        jldsave(joinpath(ckptdir, "$(case)_$(n).jld2"); u = ck["u"], p = ck["p"], dt = ck["dt"])
    end
    sim = nothing; GC.gc(true); CUDA.reclaim()
    return ck
end

function load_state!(sim, ck)
    f = sim.flow
    for a in (f.u, f.u⁰, f.f)
        copyto!(a, ck["u"])
    end
    copyto!(f.p, ck["p"])
    empty!(f.Δt); append!(f.Δt, ck["dt"])
    return sim
end

function reset_spec_streak!(sim, is_biot::Bool)
    sim.pois.streak1 = Int8(-100)
    sim.pois.streak2 = Int8(-100)
    if is_biot
        sim.pois.pois.streak1 = Int8(-100)
        sim.pois.pois.streak2 = Int8(-100)
    end
end

viters(p::TurboLily.TBiotPoisson) = p.n
viters(p::BiotSavartBCs.BiotSavartPoisson) = p.ml.n
viters(p) = p.n

gpu_slug = replace(CUDA.name(CUDA.device()), r"[^A-Za-z0-9]+" => "_")
tl_backend = TurboLily.use_tiled() ? "tiled" : "generic"
out_tag = isempty(OPTS.tag) ? "$(tl_backend)_$(gpu_slug)" : OPTS.tag

mkpath(OPTS.outdir)
save_provenance(
    OPTS.outdir;
    prefix = "vcycles_$(out_tag)",
    env_dir = @__DIR__,
    extra = Dict("script" => "scripts/benchmarks/vcycles.jl", "backend" => tl_backend),
)

rows = DataFrame(
    case = String[], n = Int[], cells = Int[], mode = String[], itmx = Int[],
    ref_med_ms = Float64[], ref_min_ms = Float64[], ref_std_ms = Float64[], ref_vcyc = Float64[],
    tl_med_ms = Float64[], tl_min_ms = Float64[], tl_std_ms = Float64[], tl_vcyc = Float64[],
    speedup = Float64[], backend = String[], gpu = String[],
)

for case in OPTS.cases, n in OPTS.sizes
    is_biot = case == "biot"
    cells = n * (n ÷ 2)^2
    ck = get_checkpoint(case, n, OPTS.ckptdir)
    sim_ref = make_sphere(case, n, "ref")
    sim_tl = make_sphere(case, n, "turbo")
    gname = CUDA.name(CUDA.device())

    configs = [("default", 32, 2.0f-3); [("forced", c, 0.0f0) for c in OPTS.cycles]]
    for (mode, itmx, tol) in configs
        function run_one(sim, is_tl::Bool)
            reset! = () -> begin
                load_state!(sim, ck)
                is_tl && mode == "forced" && reset_spec_streak!(sim, is_biot)
            end
            step! = () -> begin
                is_tl && mode == "forced" && reset_spec_streak!(sim, is_biot)
                sim_step!(sim; remeasure = false, poisson_kwargs = (; tol, itmx))
            end
            res = timed_steps(step!, reset!; warmup_steps = 20, warmup_s = OPTS.warmup_s, nreps = OPTS.nreps, nsteps = OPTS.nsteps)
            v = viters(sim.pois)
            vc = isempty(v) ? NaN : Float64(v[end])
            return res, vc
        end
        r_ref, vc_ref = run_one(sim_ref, false)
        r_tl, vc_tl = run_one(sim_tl, true)
        sp = r_ref.median_ms / r_tl.median_ms
        @printf "%-6s n=%3d %-7s itmx=%2d | ref=%8.3f ms (V=%.0f) | TL=%8.3f ms (V=%.0f) | speedup=%.3fx\n" case n mode itmx r_ref.median_ms vc_ref r_tl.median_ms vc_tl sp
        push!(rows, (case, n, cells, mode, itmx, r_ref.median_ms, r_ref.min_ms, r_ref.std_ms, vc_ref, r_tl.median_ms, r_tl.min_ms, r_tl.std_ms, vc_tl, sp, tl_backend, gname))
    end
    sim_ref = nothing; sim_tl = nothing; GC.gc(true); CUDA.reclaim()
end

csv_path = joinpath(OPTS.outdir, "vcycles_$(out_tag).csv")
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
