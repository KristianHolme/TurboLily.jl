# Validation cases: long runs whose statistics (drag, lift, shedding frequency, kinetic energy
# decay) are compared with WaterLily / BiotSavartBCs on the same GPU and with published values.
# `run.jl` steps a case and saves its time series; `analyze.jl` makes the plots and the table.
using StaticArrays, Statistics, Printf

"""
Published reference values, with the source. Coarse implicit-LES grids do not reach DNS
values exactly, so these are a sanity band, not a pass/fail bound; the pass/fail comparison is
TurboLily against the reference code at the same grid (see `analyze.jl`).
"""
const PUBLISHED = Dict(
    "cylinder100" => (; Cd=1.33, Cl_amp=0.33, St=0.165,
        src="2D cylinder Re=100: Cd≈1.33, Cl amplitude≈0.33, St≈0.164-0.166 (Park, Kwon & Choi 1998; Williamson 1996)"),
    "sphere100" => (; Cd=1.09, St=NaN,
        src="sphere Re=100, steady axisymmetric: Cd≈1.09 (Fornberg 1988: 1.085; Johnson & Patel 1999: 1.112)"),
    "sphere300" => (; Cd=0.656, St=0.137,
        src="sphere Re=300, periodic shedding: Cd≈0.656, St≈0.137 (Johnson & Patel 1999)"),
    "sphere3700" => (; Cd=0.394, St=0.215,
        src="sphere Re=3700, turbulent wake: Cd≈0.394, St≈0.215 (Rodriguez et al. 2011, DNS)"),
    "tgv1600" => (; eps_peak=0.0127, t_peak=9.0,
        src="Taylor-Green vortex Re=1600: peak dissipation ≈0.0127 V₀³/L at t≈9 L/V₀ (Brachet et al. 1983; van Rees et al. 2011; DeBonis 2013)"),
)

# The codes a case can run on. All on CUDA in Float32.
const CODES = ("tl", "wl", "tlbiot", "bsbc")
function constructor(code)
    code == "tl" && return TurboLily.Simulation
    code == "wl" && return (a...; kw...) -> WaterLily.Simulation(a...; mem=CuArray, kw...)
    code == "tlbiot" && return TurboLily.BiotSimulation
    code == "bsbc" && return (a...; kw...) -> BiotSavartBCs.BiotSimulation(a...; mem=CuArray, kw...)
    throw(ArgumentError("code $code: use one of $CODES"))
end
isbiot(code) = code in ("tlbiot", "bsbc")
# a circle or sphere of diameter D at c (a separate function, so the closure captures plain values)
ball(c, D) = AutoBody((x, t) -> √sum(abs2, x .- c) - D/2f0)
# Taylor-Green initial velocity, wavenumber κ in cells
tgv_u0(κ) = (i, xyz) -> (x = (xyz .- 1) .* κ;
    i == 1 ? -sin(x[1])*cos(x[2])*cos(x[3]) : i == 2 ? cos(x[1])*sin(x[2])*cos(x[3]) : zero(κ))

"""
    case_setup(case, code; scale=1)

Returns `(; sim, tend, window, sample, kind, D, A)`: the simulation, the end time and the
statistics window in convective units `t U/D`, the sampling interval, the kind of output
(`:force` or `:energy`), the body diameter in cells and the reference area for the force
coefficients. `scale` multiplies the resolution (cells per diameter, or grid size for the TGV).
Biot-Savart codes use a tight domain (the far-field condition is exact), the others a box with
room for the wake.
"""
function case_setup(case, code; scale=1)
    T = Float32; ctor = constructor(code)
    if case == "cylinder100"
        isbiot(code) && throw(ArgumentError("cylinder100 runs on tl and wl"))
        D = 48scale; c = SA{T}[4D, 4D + 1]   # one cell off the center line starts the shedding
        sim = ctor((16D, 8D), (1, 0), D; ν=T(D/100), T, body=ball(c, D))
        return (; sim, tend=250.0, window=(150.0, 250.0), sample=0.05, kind=:force, D, A=Float64(D))
    elseif startswith(case, "sphere")
        Re = parse(Int, chop(case; head=6, tail=0))
        D = (Re == 3700 ? 48 : 32)scale
        tend, window = Re == 100 ? (80.0, (60.0, 80.0)) : Re == 300 ? (250.0, (150.0, 250.0)) : (150.0, (50.0, 150.0))
        dims, c = isbiot(code) ? ((4D, 2D, 2D), SA{T}[D, D, D]) : ((8D, 4D, 4D), SA{T}[2D, 2D, 2D])
        sim = ctor(dims, (1, 0, 0), D; ν=T(D/Re), T, body=ball(c, D))
        return (; sim, tend, window, sample=0.05, kind=:force, D, A=π*D^2/4)
    elseif case == "tgv1600"
        isbiot(code) && throw(ArgumentError("tgv1600 runs on tl and wl"))
        N = 128scale; κ = T(2π/N)
        sim = ctor((N, N, N), (0, 0, 0), 1/κ; U=1, u0=tgv_u0(κ), ν=1/(κ*1600), T, perdir=(1, 2, 3))
        return (; sim, tend=20.0, window=(0.0, 20.0), sample=0.05, kind=:energy, D=N, A=NaN)
    end
    throw(ArgumentError("unknown case $case"))
end

# Force coefficients on the body, all components: drag is the x component. WaterLily's
# `total_force` (pressure and viscous) is the force the body exerts on the fluid, hence the sign.
coeffs(sim, A) = -2 .* Float64.(Array(WaterLily.total_force(sim))) ./ (sim.U^2 * A)

# Kinetic energy per unit volume in units of U², on the interior cells (periodic box).
function energy(sim)
    u = sim.flow.u; N = size(u)[1:end-1]; D = length(N)
    inner = ntuple(d -> 2:N[d]-1, D)
    return 0.5 * Float64(sum(abs2, view(u, inner..., :))) / prod(length.(inner)) / sim.U^2
end
