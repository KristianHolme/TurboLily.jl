# Shared helpers and simulation constructors for runtests.jl and long_tests.jl.
using Test, TurboLily, WaterLily, BiotSavartBCs, CUDA, StaticArrays

const T = Float32
maxdiff(a, b) = maximum(abs, Array(a) .- Array(b))
# Velocity difference on the faces a step defines: component i on the interior cells and on
# both boundary faces normal to i. Tangential ghost values are left out: neither code uses
# them, and their contents depend on which scratch buffer became `u`.
function udiff(a, b)
    A, B = Array(a), Array(b); N = size(A)[1:end-1]; D = length(N)
    maximum(1:D) do i
        R = CartesianIndices(ntuple(d -> d == i ? (2:N[d]) : (2:N[d]-1), D))
        maximum(I -> abs(A[I, i] - B[I, i]), R)
    end
end
# cells with no fully closed face (μ₀>0 on every face); pressure in cells with a closed face
# at the body surface is ill-conditioned and differs between any two runs (also between two
# BiotSavartBCs runs), so pressure is not compared there
fluid(sim) = dropdims(minimum(Array(sim.flow.μ₀), dims=ndims(sim.flow.μ₀)), dims=ndims(sim.flow.μ₀)) .> 0
piters(sim) = sim.pois isa BiotSavartPoisson ? sim.pois.ml.n : sim.pois.n

# Backends the TurboLily runs use (`TurboLily.TILED_BACKEND`): both by default, or the
# comma-separated list in TURBOLILY_TEST_BACKENDS. `:tiled` runs on any GPU, so a 2080 Ti or
# an A10 also tests the code that `:auto` selects only on sm_80 and sm_90+.
const BACKENDS = Symbol.(split(get(ENV, "TURBOLILY_TEST_BACKENDS", "generic,tiled"), ','))
# runs `f()` with `r[] = v` and restores the old value, also when `f` throws
function with_value(f, r::Ref, v)
    old = r[]; r[] = v
    try
        return f()
    finally
        r[] = old
    end
end
# The backend is read at every step, and a simulation's captured CUDA graphs belong to the
# backend that captured them, so each simulation must be built and stepped on one backend.
with_backend(f, bk) = with_value(f, TurboLily.TILED_BACKEND, bk)
# Every level with enough cells uses the fused Gauss-Seidel pair (`usegs2`), also on grids
# with fewer blocks per SM than the default threshold.
with_gs2(f) = with_value(f, TurboLily.GS2_MIN_BLOCKS_PER_SM, 0)
meaniters(n) = sum(n)/length(n)
# runs `f()` in one test set per backend, for tests that build their own TurboLily simulations
for_backends(f, name) = for bk in BACKENDS
    @testset "$name [$bk]" begin
        with_backend(f, bk)
    end
end

# Runs `nstep` steps of the reference and of one TurboLily simulation per backend. Returns one
# named tuple per backend: bk, max |Δu|, max |Δp - mean| on fluid cells, and the V-cycle counts
# of all solves of the reference (na) and of TurboLily (nb).
function compare(mk, nstep; remeasure=false, backends=BACKENDS, kw...)
    a = mk(:ref)
    bs = [with_backend(() -> mk(:turbo), bk) for bk in backends]
    @test all(b -> b.flow isa TurboLily.TFlow, bs)
    for _ in 1:nstep
        sim_step!(a; remeasure, kw...)
        for (b, bk) in zip(bs, backends)
            with_backend(() -> sim_step!(b; remeasure, kw...), bk)
        end
    end
    fl = fluid(a)
    return map(zip(bs, backends)) do (b, bk)
        dp = (Array(a.flow.p) .- Array(b.flow.p))[fl]
        (; bk, du=udiff(a.flow.u, b.flow.u), dp=maximum(abs, dp .- sum(dp)/length(dp)),
           na=copy(piters(a)), nb=copy(piters(b)))
    end
end
# `@test`s on the result of `compare`, in one test set per backend. TurboLily may take more
# V-cycles than the reference (another smoother), but not many more: a solver that converges
# badly could still meet the velocity tolerance.
function check(name, res; tolu=3e-3, tolp=3e-2, iters=true)
    for r in res
        @testset "$name [$(r.bk)]" begin
            @test r.du < tolu
            tolp === nothing || @test r.dp < tolp
            iters && @test meaniters(r.nb) <= ITER_RATIO*meaniters(r.na) + 1
        end
    end
end
const ITER_RATIO = 2
ctor(which) = which == :ref ? WaterLily.Simulation : TurboLily.Simulation
bctor(which) = which == :ref ? BiotSavartBCs.BiotSimulation : TurboLily.BiotSimulation

circle(which; n=128, m=64, R=8f0, kw...) = (c = SA[m/2f0, m/2f0];
    ctor(which)((n,m),(1,0),R; ν=R/200, body=AutoBody((x,t)->√sum(abs2,x .- c)-R), T, kw...))
sphere(which; n=64, m=32, R=6f0, kw...) = (c = SA[m/2f0, m/2f0, m/2f0];
    ctor(which)((n,m,m),(1,0,0),R; ν=R/300, body=AutoBody((x,t)->√sum(abs2,x .- c)-R), T, kw...))
oscillating(which; n=96, m=48, R=6f0) = (c = SA[m/2f0, m/2f0]; z = 0f0;
    ctor(which)((n,m),(1,0),R; ν=R/200, T,
        body=AutoBody((x,t)->√sum(abs2,x .- c)-R, (x,t)->x - SA[z, 3f0*sin(0.2f0*t)])))
Ufun(i,x,t) = i==1 ? 1f0 - exp(-t/5f0) : 0f0
function tgv(which; L=32, Re=1600)
    κ = Float32(2π/L)
    function uλ(i, xyz)
        x, y, z = @. (xyz - 1)*κ
        return i == 1 ? -sin(x)*cos(y)*cos(z) : i == 2 ? cos(x)*sin(y)*cos(z) : zero(eltype(xyz))
    end
    ctor(which)((L,L,L), (0,0,0), 1/κ; U=1, u0=uλ, ν=1/(κ*Re), T, perdir=(1,2,3))
end

# WaterLily's deforming-body test: a circle pulsating through a scaling map (V ≠ 0)
const Rd, εd, Tcd = 8f0, 0.25f0, 64f0
sd(t) = 1-εd*(1-cospi(2t/Tcd))
pulsing(c, s) = AutoBody((x,t)->√(x'*x)-Rd, (x,t)->(x .- c)/s(t))
bcircle(which; m=128, D=32f0, kw...) = (c = SA[m/2f0, m/2f0];
    bctor(which)((m,m),(1,0),D; ν=D/1f3, body=AutoBody((x,t)->√sum(abs2,x .- c)-D/2), T, kw...))
bsphere(which; m=48, D=24f0, kw...) = (c = SA[m/2f0, m/2f0, m/2f0];
    bctor(which)((2m,m,m),(1,0,0),D; ν=D/1f3, body=AutoBody((x,t)->√sum(abs2,x .- c)-D/2), T, kw...))
bmoving(which; m=48, D=24f0) = (c = SA[m/2f0, m/2f0, m/2f0]; z = 0f0;
    bctor(which)((2m,m,m),(1,0,0),D; ν=D/1f3, T,
        body=AutoBody((x,t)->√sum(abs2,x .- c)-D/2, (x,t)->x - SA[z, 3f0*sin(0.1f0*t), z])))

# square plate on two symmetry planes (BiotSavartBCs README / former examples/square_sym.jl)
bplate(which; sym=(-2,-3)) = bctor(which)((64,32,32), (1,0,0), 16f0; ν=2*16f0/500, T, symmetry=sym,
    body=AutoBody(((x,y,z),t)->hypot(x-16f0, y-min(y,14f0), z-min(z,14f0))-2f0))
bhalfcircle(which) = bctor(which)((128,64),(1,0),32f0; ν=32f0/1f3, T, symmetry=(-2,),
    body=AutoBody((x,t)->√sum(abs2,x .- SA[64f0,0f0])-16f0))
