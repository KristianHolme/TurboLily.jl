# Split the momentum phase (predictor + corrector) of both codes into its kernels and time
# each part on the GPU, from the developed-flow checkpoint of bench.jl.
#
#   julia --project=scripts/speedup-attribution scripts/speedup-attribution/momentum_split.jl <n> [outdir] [ckptdir]
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "bench_setup.jl"))
using JLD2, DataFrames, Statistics
using WaterLily: boundaries!, inside_u, ϕu, ϕ, CI, size_u, δ, BDIM!

"Median over `reps` of the device time of `f()` in ms after `>= warmup_s` warmup."
function devtime(f; warmup_s = 2.0, reps = 20)
    f(); CUDA.synchronize()
    t0 = time()
    while time() - t0 < warmup_s
        f(); CUDA.synchronize()
    end
    return median(1.0e3 * CUDA.@elapsed(f()) for _ in 1:reps)
end

function cd_zero!(r)
    r .= zero(eltype(r))
    return nothing
end
function cd_boundary!(r, u, Φ, λ; ν, perdir = ())
    N, n = size_u(u)
    for j in 1:n
        boundaries!(r, u, ν, j, N, λ, WaterLily.boundary_type(j, perdir))
    end
    return nothing
end
function cd_interior!(r, u, Φ, λ; ν)
    N, n = size_u(u)
    for i in 1:n, j in 1:n
        @loop (Φ[I] = ϕu(j, CI(I, i), u, ϕ(i, CI(I, j), u), λ) - ν * ∂(j, CI(I, i), u);
            r[I, i] += Φ[I]) over I ∈ inside_u(N, j)
        @loop r[I - δ(j, I), i] -= Φ[I] over I ∈ inside_u(N, j)
    end
    return nothing
end

n = parse(Int, ARGS[1])
outdir = length(ARGS) >= 2 ? abspath(ARGS[2]) : joinpath(@__DIR__, "data")
ckptdir = length(ARGS) >= 3 ? abspath(ARGS[3]) : joinpath(@__DIR__, "data", "ckpt")
ck = load(joinpath(ckptdir, "sphere_$(n).jld2"))
rows = DataFrame(impl = String[], part = String[], ms = Float64[], launches = Int[])

# Reference (WaterLily 58ca859): one predictor + one corrector, as mom_step!
sim = load_state!(make_sim("sphere", n, "ref"), ck)
a = sim.flow
push!(rows, ("ref", "u⁰ .= u, fill!(u, 0)", devtime(() -> (a.u⁰ .= a.u; fill!(a.u, 0))), 2))
push!(rows, ("ref", "conv_diff!: zero r (×2)", 2 * devtime(() -> cd_zero!(a.f)), 2))
push!(rows, ("ref", "conv_diff!: interior fluxes (×2)", 2 * devtime(() -> cd_interior!(a.f, a.u, a.σ, a.λ; ν = a.ν)), 2 * 18))
push!(rows, ("ref", "conv_diff!: boundary fluxes (×2)", 2 * devtime(() -> cd_boundary!(a.f, a.u, a.σ, a.λ; ν = a.ν)), 2 * 6))
push!(rows, ("ref", "BDIM! (×2)", 2 * devtime(() -> BDIM!(a)), 4))
sim = nothing; GC.gc(true); CUDA.reclaim()

# TurboLily: core + slabs via TL.launch_mom! / TL.launch_core!, and BDIM band/shell lists
sim = load_state!(make_sim("sphere", n, "turbo"), ck)
a = sim.flow
t = Float32(sum(a.Δt))
clo, chi = a.mom_clo, a.mom_chi
slabs_ms = devtime(
    () -> TL.launch1(
        TL.k_momslabs!, a.slab_nt, a.slab_lo, a.slab_ext, a.slab_start, a.f, a.u, a.u⁰, a.grid,
        a.Δt[end], a.ν, TL.quick_fast, a.per, a.acc, t, false
    )
)
core_ms = if TL.use_tiled()
    mom_ms = devtime(() -> TL.launch_mom!(a, a.f, a.u, t, false))
    max(0.0, mom_ms - slabs_ms)
else
    devtime(() -> TL.launch_core!(a, clo, chi, a.f, a.u, t, false, TL.quick_fast))
end
push!(rows, ("turbo", "core kernel (×2)", 2 * core_ms, 2))
push!(rows, ("turbo", "boundary slabs (×2)", 2 * slabs_ms, 2))
push!(
    rows, (
        "turbo", "BDIM band lists (×2)", 2 * devtime(
            () -> begin
                g = a.grid
                TL.launch1(TL.k_band!, a.nband, a.band, a.f, a.u, a.u⁰, a.V, a.μ₀, a.μ₁, g, a.Δt[end], a.ν, TL.quick_fast, a.per, a.acc, t, false)
                TL.launch1(TL.k_shell!, 8a.nshell, a.nshell, a.shell, a.f, a.u, a.u⁰, a.V, a.μ₀, a.μ₁, g, a.Δt[end], a.ν, TL.quick_fast, a.per, a.acc, t, false)
            end
        ), 4,
    )
)
src_ = CUDA.rand(Float32, size(a.p)); dst_ = similar(src_)
tpass = devtime(() -> copyto!(dst_, src_); warmup_s = 0.5, reps = 30)
@info "band" a.nband a.nshell cells = prod(size(a.p))
show(stdout, MIME"text/plain"(), rows); println()

mkpath(outdir)
prov = save_provenance(outdir; prefix = "momentum_split_$(n)", env_dir = @__DIR__, extra = Dict("script" => "scripts/speedup-attribution/momentum_split.jl", "n" => n))
jldsave(joinpath(outdir, "momentum_split_$(n).jld2"); rows, tpass, nband = a.nband, nshell = a.nshell, timing_stat = "median", provenance = prov)
