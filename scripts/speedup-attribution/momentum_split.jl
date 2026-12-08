# Split the momentum phase (predictor + corrector) of both codes into its kernels and time
# each part on the GPU, from the developed-flow checkpoint of bench.jl.
#
#   julia --project=scripts/speedup-attribution scripts/speedup-attribution/momentum_split.jl <n> [outdir] [ckptdir]
include(joinpath(@__DIR__, "bench_setup.jl"))
using JLD2, DataFrames
using WaterLily: boundaries!, inside_u, ϕu, ϕ, CI, size_u
##
# utilities
"Minimum over `reps` of the device time of `f()` in ms."
function devtime(f; reps = 20)
    f(); CUDA.synchronize()
    return minimum(1.0e3 * CUDA.@elapsed(f()) for _ in 1:reps)
end

# WaterLily.conv_diff! split into its three kinds of launch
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
using WaterLily: δ
##
# setup
n = parse(Int, ARGS[1])
outdir = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__, "data")
ckptdir = length(ARGS) >= 3 ? ARGS[3] : joinpath(@__DIR__, "data", "ckpt")
ck = load(joinpath(ckptdir, "sphere_$(n).jld2"))
rows = DataFrame(impl = String[], part = String[], ms = Float64[], launches = Int[])
##
# reference (WaterLily 1.12.0): one predictor + one corrector, as mom_step!
sim = load_state!(make_sim("sphere", n, "ref"), ck)
a = sim.flow
push!(rows, ("ref", "u⁰ .= u, fill!(u, 0)", devtime(() -> (a.u⁰ .= a.u; fill!(a.u, 0))), 2))
push!(rows, ("ref", "conv_diff!: zero r (×2)", 2 * devtime(() -> cd_zero!(a.f)), 2))
push!(rows, ("ref", "conv_diff!: interior fluxes (×2)", 2 * devtime(() -> cd_interior!(a.f, a.u, a.σ, a.λ; ν = a.ν)), 2 * 18))
push!(rows, ("ref", "conv_diff!: boundary fluxes (×2)", 2 * devtime(() -> cd_boundary!(a.f, a.u, a.σ, a.λ; ν = a.ν)), 2 * 6))
push!(rows, ("ref", "BDIM! (×2)", 2 * devtime(() -> BDIM!(a)), 4))
sim = nothing; GC.gc(); CUDA.reclaim()
##
# TurboLily (a6895d2): core kernel over the full x range (tiled on sm_80/sm_90+ for large planes),
# the y/z boundary slabs in one launch, BDIM band and shell lists
sim = load_state!(make_sim("sphere", n, "turbo"), ck)
a = sim.flow
t = sum(a.Δt)
clo, chi = a.mom_clo, a.mom_chi
ext = chi .- clo .+ 1
core_call = if TL.use_tiled() && (chi[1] - clo[1] >= 2) && (chi[2] - clo[2] >= 2) &&
               (ext[1] * ext[2] >= TL.BIG_PLANE || (ext[1] * ext[2] * ext[3] >= 6_000_000 && ext[3] >= 256))
    bx = cld(ext[1], 31); by = cld(ext[2], 7); zc = Int32(16); bl = (bx, by, cld(ext[3], Int(zc)))
    sm80 = TL.is_sm80()
    () -> @cuda threads=(32, 8, 1) blocks=bl TL.k_momc_tiled!(
        Int32.(clo), Int32.(chi), zc, a.f, a.u, a.u⁰, a.sgrid, a.Δt[end], a.ν, TL.quick_fast, a.per, a.acc, Float32(t),
        Val(false), Val(false), Val(!TL.is_sm90()),
        Val(sm80 ? :last_l2 : :def), Val(sm80 ? :cs : :def), Val(sm80 ? :na : :def))
else
    () -> TL.launch_core!(a, clo, chi, a.f, a.u, t, false, TL.quick_fast)
end
push!(rows, ("turbo", "core kernel (×2)", 2 * devtime(core_call), 2))
push!(
    rows, (
        "turbo", "boundary slabs (×2)", 2 * devtime(
            () -> TL.launch1(
                TL.k_momslabs!, a.slab_nt, a.slab_lo, a.slab_ext, a.slab_start, a.f, a.u, a.u⁰, a.grid,
                a.Δt[end], a.ν, TL.quick_fast, a.per, a.acc, Float32(t), false
            )
        ), 2,
    )
)
push!(
    rows, (
        "turbo", "BDIM band lists (×2)", 2 * devtime(
            () -> begin
                g = a.grid
                TL.launch1(TL.k_band!, a.nband, a.band, a.f, a.u, a.u⁰, a.V, a.μ₀, a.μ₁, g, a.Δt[end], a.ν, TL.quick_fast, a.per, a.acc, Float32(t), false)
                TL.launch1(TL.k_shell!, 8a.nshell, a.nshell, a.shell, a.f, a.u, a.u⁰, a.V, a.μ₀, a.μ₁, g, a.Δt[end], a.ν, TL.quick_fast, a.per, a.acc, Float32(t), false)
            end
        ), 4,
    )
)
src_ = CUDA.rand(Float32, size(a.p)); dst_ = similar(src_)
tpass = devtime(() -> copyto!(dst_, src_))
@info "band" a.nband a.nshell cells = prod(size(a.p))
show(stdout, MIME"text/plain"(), rows); println()
##
mkpath(outdir)
jldsave(joinpath(outdir, "momentum_split_$(n).jld2"); rows, tpass, nband = a.nband, nshell = a.nshell)
