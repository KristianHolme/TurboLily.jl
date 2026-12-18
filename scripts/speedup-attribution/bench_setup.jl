# Case definitions shared by develop.jl and bench.jl.
using StaticArrays
include(joinpath(@__DIR__, "phases.jl"))

function make_sim(case, n, impl)
    dims = (n, n ÷ 2, n ÷ 2)
    L = n ÷ 4
    c = SA[n / 4, n / 4, n / 4] .|> Float32
    R = Float32(L / 2)
    moving = endswith(case, "moving")
    body = if moving
        # 8 convective times per period, amplitude L/4 in y
        ω = Float32(2π / 8 / L); A = Float32(L / 4)
        AutoBody((x, t) -> √sum(abs2, x .- c) - R, (x, t) -> x .- SA[0.0f0, A * sin(ω * t), 0.0f0])
    else
        AutoBody((x, t) -> √sum(abs2, x .- c) - R)
    end
    biot = startswith(case, "biot")
    kw = (; ν = Float32(L / 3700), body, T = Float32)
    if impl == "turbo"
        return biot ? TurboLily.BiotSimulation(dims, (1, 0, 0), L; kw...) : TurboLily.Simulation(dims, (1, 0, 0), L; kw...)
    else
        return biot ? BiotSimulation(dims, (1, 0, 0), L; mem = CuArray, kw...) : WaterLily.Simulation(dims, (1, 0, 0), L; mem = CuArray, kw...)
    end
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

"Pressure V-cycle counts, one entry per projection."
viters(p::BiotSavartPoisson) = p.ml.n
viters(p::TurboLily.TBiotPoisson) = p.n
viters(p) = p.n
