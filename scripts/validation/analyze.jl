# Plots and a summary table for the validation runs that `run.jl` saved: for each case, the time
# series of every code, the statistics in the case's window, published values, and the
# TurboLily-vs-reference agreement checks. Runs anywhere (no GPU needed):
#
#     julia --project=scripts/validation scripts/validation/analyze.jl
#
# Reads $TURBOLILY_VALIDATION_DIR (default scripts/validation/runs) and writes
# $TURBOLILY_PLOT_DIR (default plots/validation/*.png) plus summary.md.
using JLD2, CairoMakie, Statistics, Printf
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))   # PUBLISHED

## Utilities
# the reference code each TurboLily code is checked against
reference(code) = code == "tl" ? "wl" : code == "tlbiot" ? "bsbc" : nothing

# Frequency (in U/D) of the strongest peak in the one-sided spectrum of x, sampled every dt.
# A Hann window and a zero-padded DFT; the peak is refined by a parabola through 3 bins.
function peak_frequency(x, dt; fmin=0.02)
    n = length(x); x = (x .- mean(x)) .* (0.5 .- 0.5 .* cospi.(2 .* (0:n-1) ./ (n - 1)))
    m = 8nextpow(2, n); f = (0:m÷2) ./ (m * dt)
    P = [abs2(sum(x[j] * cispi(-2 * (j - 1) * k / m) for j in 1:n)) for k in 0:m÷2]
    k = argmax(ifelse.(f .>= fmin, P, 0.0))
    (k == 1 || k == length(P)) && return f[k], f, P
    a, b, c = log.(P[k-1:k+1]); δ = (a - c) / (2(a - 2b + c))
    return f[k] + δ / (m * dt), f, P
end

# statistics of one run in its window
function stats(r)
    w = r.window[1] .<= r.t .<= r.window[2]
    if r.kind === :energy
        E = r.vals[1, :]; t = r.t
        ε = -[(E[min(i+1, end)] - E[max(i-1, 1)]) / (t[min(i+1, end)] - t[max(i-1, 1)]) for i in eachindex(t)]
        k = argmax(ε)
        return (; E0=E[1], eps_peak=ε[k], t_peak=t[k], eps=ε)
    end
    Cd = r.vals[1, w]; lift = r.vals[2:end, w]
    # the lift direction with most variance (3D: the shedding plane wanders)
    l = argmax(vec(var(lift; dims=2))); Cl = lift[l, :]
    periodic = std(Cl) > 1e-3
    St = periodic ? peak_frequency(Cl, r.t[2] - r.t[1])[1] : NaN
    return (; Cd=mean(Cd), Cd_std=std(Cd), Cl_rms=std(Cl), Cl_amp=(maximum(Cl) - minimum(Cl)) / 2, St)
end

# TurboLily-vs-reference checks for one case kind, as (name, value, bound) triples
function checks(case, s, ref)
    rel(a, b) = abs(a - b) / abs(b)
    case == "tgv1600" && return [("max|ΔE|/E₀", NaN, 0.01), ("peak ε rel. diff", rel(s.eps_peak, ref.eps_peak), 0.02),
        ("t of peak ε diff", abs(s.t_peak - ref.t_peak), 0.3)]
    case == "sphere100" && return [("Cd rel. diff", rel(s.Cd, ref.Cd), 0.01)]
    case == "sphere3700" && return [("Cd rel. diff", rel(s.Cd, ref.Cd), 0.03), ("St rel. diff", rel(s.St, ref.St), 0.10)]
    c = [("Cd rel. diff", rel(s.Cd, ref.Cd), 0.01)]
    # shedding: both runs shed, or neither does (then St and the lift amplitude are noise)
    isnan(s.St) && isnan(ref.St) && return push!(c, ("both steady (no shedding)", 0.0, 0.0))
    return append!(c, [("St rel. diff", rel(s.St, ref.St), 0.02), ("Cl amp rel. diff", rel(s.Cl_amp, ref.Cl_amp), 0.05)])
end

label(r) = isempty(r.backend) ? r.code : "$(r.code) ($(r.backend))"
codecolor(code) = Dict("tl" => Makie.wong_colors()[1], "wl" => Makie.wong_colors()[2],
    "tlbiot" => Makie.wong_colors()[3], "bsbc" => Makie.wong_colors()[6])[code]
codestyle(r) = r.backend == "tiled" ? :dash : :solid

function force_panels!(gl, runs, pub)
    axd = Axis(gl[1, 1]; ylabel="C_d", title="Drag")
    axl = Axis(gl[2, 1]; ylabel="C_l", title="Lift (largest-variance direction)")
    axs = Axis(gl[3, 1]; xlabel="f D/U", ylabel="PSD of C_l (window)", yscale=log10, title="Lift spectrum")
    axz = Axis(gl[1:3, 2]; xlabel="t U/D", ylabel="C_d", title="Drag in the statistics window")
    linkxaxes!(axd, axl)
    axl.xlabel = "t U/D"
    for r in runs
        c = codecolor(r.code); ls = codestyle(r); w = r.window[1] .<= r.t .<= r.window[2]
        lines!(axd, r.t, r.vals[1, :]; color=c, linestyle=ls, label=label(r))
        lift = r.vals[2:end, w]; l = argmax(vec(var(lift; dims=2)))
        lines!(axl, r.t, r.vals[1+l, :]; color=c, linestyle=ls)
        lines!(axz, r.t[w], r.vals[1, w]; color=c, linestyle=ls)
        if std(r.vals[1+l, w]) > 1e-3
            _, f, P = peak_frequency(r.vals[1+l, w], r.t[2] - r.t[1])
            keep = 0 .< f .<= 1
            lines!(axs, f[keep], P[keep] .+ eps(); color=c, linestyle=ls)
        end
    end
    hlines!(axz, [pub.Cd]; color=:black, linestyle=:dot)
    isnan(get(pub, :St, NaN)) || vlines!(axs, [pub.St]; color=:black, linestyle=:dot)
    hlines!(axd, [pub.Cd]; color=:black, linestyle=:dot, label="published")
    lo, hi = extrema(reduce(vcat, [r.vals[1, r.window[1] .<= r.t .<= r.window[2]] for r in runs]))
    ylims!(axd, min(lo, pub.Cd) - 0.5(hi - lo + 0.05), max(hi, pub.Cd) + 2(hi - lo + 0.05))
    return axd
end

function energy_panels!(gl, runs, pub)
    axe = Axis(gl[1, 1]; xlabel="t U/L", ylabel="E / E₀", title="Kinetic energy")
    axε = Axis(gl[1, 2]; xlabel="t U/L", ylabel="ε = -dE/dt", title="Dissipation rate")
    axd = Axis(gl[2, 1:2]; xlabel="t U/L", ylabel="E - E_ref", title="Energy difference to the reference code")
    for r in runs
        c = codecolor(r.code); ls = codestyle(r); s = stats(r)
        lines!(axe, r.t, r.vals[1, :] ./ s.E0; color=c, linestyle=ls)
        lines!(axε, r.t, s.eps; color=c, linestyle=ls, label=label(r))
        ref = findfirst(q -> q.code == reference(r.code), runs)
        ref === nothing || length(runs[ref].t) != length(r.t) ||
            lines!(axd, r.t, r.vals[1, :] .- runs[ref].vals[1, :]; color=c, linestyle=ls)
    end
    scatter!(axε, [pub.t_peak], [pub.eps_peak]; color=:black, marker=:xcross, markersize=14, label="published peak")
    return axε
end

## Load
outdir = get(ENV, "TURBOLILY_VALIDATION_DIR", joinpath(@__DIR__, "runs"))
files = filter(endswith(".jld2"), readdir(outdir; join=true))
runs = map(files) do f
    d = load(f)
    (; (Symbol(k) => v for (k, v) in d)...)
end
groups = Dict{Tuple{String,Int},Vector{Any}}()
for r in runs
    push!(get!(groups, (r.case, r.scale), Any[]), r)
end
@info "$(length(runs)) runs in $(length(groups)) case groups" outdir

## Table and checks
io = IOBuffer()
println(io, "# Validation summary\n\nGenerated by `scripts/validation/analyze.jl` from the runs in `$outdir`.\n")
allpass = true
for key in sort(collect(keys(groups)))
    case, scale = key; rs = sort(groups[key]; by=label); pub = PUBLISHED[case]
    println(io, "## $case, scale $scale\n\nPublished: ", pub.src, "\n")
    if case == "tgv1600"
        println(io, "| code | GPU | commit | steps | wall [s] | peak ε | t of peak | published peak ε, t |\n|---|---|---|---:|---:|---:|---:|---|")
        for r in rs
            s = stats(r)
            @printf io "| %s | %s | %s | %d | %.0f | %.5f | %.2f | %.4f, %.1f |\n" label(r) r.gpu r.commit r.steps[end] r.wall s.eps_peak s.t_peak pub.eps_peak pub.t_peak
        end
    else
        println(io, "| code | GPU | commit | array size | steps | wall [s] | C_d | std C_d | C_l amp | St | published C_d, St |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
        for r in rs
            s = stats(r)
            @printf io "| %s | %s | %s | %s | %d | %.0f | %.4f | %.4f | %.4f | %.4f | %.3f, %s |\n" label(r) r.gpu r.commit join(r.dims, "×") r.steps[end] r.wall s.Cd s.Cd_std s.Cl_amp s.St pub.Cd string(get(pub, :St, "-"))
        end
    end
    println(io, "\nTurboLily against the reference code on the same grid:\n\n| run | check | value | bound | |\n|---|---|---:|---:|---|")
    for r in rs
        ri = findfirst(q -> q.code == reference(r.code), rs)
        ri === nothing && continue
        q = rs[ri]
        for (name, v, bound) in checks(case, stats(r), stats(q))
            if name == "max|ΔE|/E₀"
                v = length(r.t) == length(q.t) ? maximum(abs, r.vals[1, :] .- q.vals[1, :]) / q.vals[1, 1] : NaN
            end
            ok = v <= bound
            global allpass &= ok
            @printf io "| %s vs %s | %s | %.4g | %.3g | %s |\n" label(r) label(q) name v bound ok ? "pass" : "**FAIL**"
        end
    end
    println(io)
end
println(io, allpass ? "All checks pass." : "**Some checks fail.**")
summary = String(take!(io))
write(joinpath(outdir, "summary.md"), summary)
print(summary)

## Plots
plotdir = length(ARGS) >= 1 ? abspath(ARGS[1]) : get(ENV, "TURBOLILY_PLOT_DIR", default_figdir("validation"))
mkpath(plotdir)
set_theme!(theme_light(); fontsize=14)
figs = Dict{String,Figure}()
for key in sort(collect(keys(groups)))
    case, scale = key; rs = sort(groups[key]; by=label); pub = PUBLISHED[case]
    fig = Figure(; size=case == "tgv1600" ? (1100, 750) : (1300, 900))
    Label(fig[0, 1:2], "$case, scale $scale"; fontsize=18, font=:bold)
    gl = fig[1, 1] = GridLayout()
    ax = case == "tgv1600" ? energy_panels!(gl, rs, pub) : force_panels!(gl, rs, pub)
    Legend(fig[1, 2], ax; framevisible=false)
    figs["$(case)_s$(scale)"] = fig
    isinteractive() && display(fig)
end

## Save
for (name, fig) in figs
    save(joinpath(plotdir, name * ".png"), fig)
end
@info "plots in $plotdir"
