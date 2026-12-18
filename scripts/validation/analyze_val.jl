# Analyze multi-seed validation ensemble runs and export CSV tables and SVG figures.
#
#   julia --project=scripts/analysis scripts/validation/analyze_val.jl [RUNDIR] [FIGDIR] [TABDIR]
using JLD2, DataFrames, CairoMakie, Statistics, Printf
include(joinpath(@__DIR__, "..", "common.jl"))

function writecsv_df(path, df::DataFrame)
    open(path, "w") do io
        println(io, join(names(df), ","))
        for r in eachrow(df)
            vals = map(names(df)) do nm
                v = r[nm]
                v isa AbstractString ? "\"" * replace(v, "\"" => "\"\"") * "\"" :
                v isa AbstractFloat ? (isnan(v) ? "NaN" : @sprintf("%.6f", v)) : string(v)
            end
            println(io, join(vals, ","))
        end
    end
end

rundir = length(ARGS) >= 1 ? ARGS[1] : get(ENV, "TURBOLILY_VALIDATION_DIR", joinpath(@__DIR__, "runs"))
figdir = length(ARGS) >= 2 ? ARGS[2] : default_figdir(joinpath("figures", "v1"))
tabdir = length(ARGS) >= 3 ? ARGS[3] : default_datadir("validation")
mkpath(figdir); mkpath(tabdir)

function load_dairay_tgv(path)
    t = Float64[]; E = Float64[]; eps_t = Float64[]; eps = Float64[]
    for line in eachline(path)
        s = strip(line)
        (isempty(s) || startswith(s, '#')) && continue
        cols = split(s)
        push!(t, parse(Float64, cols[1]))
        push!(E, parse(Float64, cols[2]))
        push!(eps_t, parse(Float64, cols[3]))
        push!(eps, parse(Float64, cols[4]))
    end
    return (; t, E, eps_t, eps)
end
const DAIRAY_TGV = let p = joinpath(@__DIR__, "..", "..", "data", "validation", "TGV_Re1600.dat")
    load_dairay_tgv(isfile(p) ? p : joinpath(tabdir, "TGV_Re1600.dat"))
end

# Curated experimental and DNS/LES reference data
LITERATURE = DataFrame(
    case = [
        "cylinder100", "cylinder100", "cylinder100", "cylinder100",
        "tgv1600", "tgv1600",
        "sphere100", "sphere100", "sphere100",
        "sphere300", "sphere300", "sphere300", "sphere300",
        "sphere3700", "sphere3700", "sphere3700", "sphere3700", "sphere3700",
    ],
    source = [
        "Williamson (1996)", "Tritton (1959)", "Park, Kwon & Choi (1998)", "Henderson (1995)",
        "Brachet et al. (1983)", "van Rees et al. (2011)",
        "Clift, Grace & Weber (1978)", "Fornberg (1988)", "Johnson & Patel (1999)",
        "Roos & Willmarth (1971)", "Sakamoto & Haniu (1990)", "Johnson & Patel (1999)", "Tomboulides & Orszag (2000)",
        "Achenbach (1972) / Clift et al.", "Kim & Durbin (1988)", "Sakamoto & Haniu (1990)", "Rodriguez et al. (2011)", "Yun, Kim & Choi (2006)",
    ],
    kind = [
        "Experiment", "Experiment", "DNS", "DNS",
        "Spectral", "DNS (256³–512³)",
        "Exp. correlation", "Numerical", "DNS",
        "Experiment", "Experiment", "DNS", "DNS",
        "Experiment", "Experiment", "Experiment", "DNS", "LES",
    ],
    cd = [NaN, 1.30, 1.33, 1.35, NaN, NaN, 1.096, 1.085, 1.112, 0.66, NaN, 0.656, 0.671, 0.39, NaN, NaN, 0.394, 0.355],
    cl_amp = [NaN, NaN, 0.332, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
    st = [0.1643, NaN, 0.165, NaN, NaN, NaN, NaN, NaN, NaN, NaN, 0.137, 0.137, 0.136, NaN, 0.225, 0.210, 0.215, 0.210],
    eps_peak = [NaN, NaN, NaN, NaN, 0.0127, 0.0127, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
    t_peak = [NaN, NaN, NaN, NaN, 9.0, 9.0, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN],
)
writecsv_df(joinpath(tabdir, "val_literature.csv"), LITERATURE)

function peak_frequency(x, dt; fmin = 0.05)
    n = length(x)
    xw = (x .- mean(x)) .* (0.5 .- 0.5 .* cospi.(2 .* (0:(n - 1)) ./ (n - 1)))
    m = 8 * nextpow(2, n)
    f = (0:(m ÷ 2)) ./ (m * dt)
    P = [abs2(sum(xw[j] * cispi(-2 * (j - 1) * k / m) for j in 1:n)) for k in 0:(m ÷ 2)]
    k = argmax(ifelse.(f .>= fmin, P, 0.0))
    (k == 1 || k == length(P)) && return f[k], f, P
    a, b, c = log.(P[(k - 1):(k + 1)] .+ eps())
    denom = 2 * (a - 2b + c)
    δ = abs(denom) > 1.0e-12 ? (a - c) / denom : 0.0
    return f[k] + clamp(δ, -0.5, 0.5) / (m * dt), f, P
end

function run_stats(r)
    w = r.window[1] .<= r.t .<= r.window[2]
    if r.kind === :energy
        E = vec(r.vals[1, :]); t = r.t
        ε = -[(E[min(i + 1, end)] - E[max(i - 1, 1)]) / (t[min(i + 1, end)] - t[max(i - 1, 1)]) for i in eachindex(t)]
        k = argmax(ε)
        return (; E0 = E[1], E, eps = ε, eps_peak = ε[k], t_peak = t[k], cd = NaN, cd_std = NaN, cl_rms = NaN, cl_amp = NaN, st = NaN, cl_dir = 2)
    end
    Cd = vec(r.vals[1, w])
    lift = r.vals[2:end, w]
    l = argmax(vec(var(lift; dims = 2)))
    Cl = vec(lift[l, :])
    periodic = std(Cl) > 1.0e-4
    st, _, _ = periodic ? peak_frequency(Cl, r.t[2] - r.t[1]) : (NaN, Float64[], Float64[])
    return (; E0 = NaN, E = Float64[], eps = Float64[], eps_peak = NaN, t_peak = NaN,
              cd = mean(Cd), cd_std = std(Cd), cl_rms = std(Cl), cl_amp = (maximum(Cl) - minimum(Cl)) / 2, st, cl_dir = 1 + l)
end

files = sort(filter(f -> endswith(f, ".jld2") && !startswith(basename(f), "tgv_sym_"), readdir(rundir; join = true)))
runs = map(files) do f
    d = load(f)
    (; (Symbol(k) => v for (k, v) in d)...)
end
@info "Loaded validation runs" n = length(runs)

## Compute summary table + max|ΔE|/E0 vs unperturbed ref for TGV
ref_tgv = Dict{Int, Any}()
for r in runs
    r.case == "tgv1600" && r.code == "wl" && r.seed == 0 && (ref_tgv[r.scale] = r)
end

function dedup_series(t, y)
    tu = Float64[]; yu = Float64[]
    for i in eachindex(t)
        if isempty(tu) || t[i] > tu[end]
            push!(tu, t[i]); push!(yu, y[i])
        end
    end
    return tu, yu
end

function interp_cubic(t_in, y_in, xq)
    x, y = dedup_series(t_in, y_in)
    n = length(x); out = similar(xq)
    j = 1
    for (k, xi) in enumerate(xq)
        while j < n - 1 && x[j + 1] < xi; j += 1; end
        i0 = clamp(j - 1, 1, n - 3)
        x0, x1, x2, x3 = x[i0], x[i0 + 1], x[i0 + 2], x[i0 + 3]
        y0, y1, y2, y3 = y[i0], y[i0 + 1], y[i0 + 2], y[i0 + 3]
        l0 = ((xi - x1) * (xi - x2) * (xi - x3)) / ((x0 - x1) * (x0 - x2) * (x0 - x3))
        l1 = ((xi - x0) * (xi - x2) * (xi - x3)) / ((x1 - x0) * (x1 - x2) * (x1 - x3))
        l2 = ((xi - x0) * (xi - x1) * (xi - x3)) / ((x2 - x0) * (x2 - x1) * (x2 - x3))
        l3 = ((xi - x0) * (xi - x1) * (xi - x2)) / ((x3 - x0) * (x3 - x1) * (x3 - x2))
        out[k] = y0 * l0 + y1 * l1 + y2 * l2 + y3 * l3
    end
    return out
end

const TQ_TGV = collect(0.05:0.05:19.95)

sum_df = DataFrame(
    case = String[], code = String[], backend = String[], scale = Int[], seed = Int[],
    dims = String[], steps = Int[], wall_s = Float64[],
    cd = Float64[], cd_std = Float64[], cl_rms = Float64[], cl_amp = Float64[], st = Float64[],
    eps_peak = Float64[], t_peak = Float64[], max_dE_rel = Float64[],
)

for r in runs
    s = run_stats(r)
    dE = if r.case == "tgv1600" && haskey(ref_tgv, r.scale)
        ref = ref_tgv[r.scale]
        r === ref ? 0.0 :
        maximum(abs, interp_cubic(r.t, vec(r.vals[1, :]), TQ_TGV) .- interp_cubic(ref.t, vec(ref.vals[1, :]), TQ_TGV)) / ref.vals[1, 1]
    else
        NaN
    end
    push!(
        sum_df, (
            r.case, r.code, isempty(r.backend) ? "ref" : r.backend, r.scale, r.seed,
            join(r.dims, "×"), r.steps[end], r.wall,
            s.cd, s.cd_std, s.cl_rms, s.cl_amp, s.st, s.eps_peak, s.t_peak, dE,
        )
    )
end
writecsv_df(joinpath(tabdir, "val_summary.csv"), sum_df)

## Ensemble aggregation by (case, scale, code, backend)
nanmean(x) = (v = filter(!isnan, x); isempty(v) ? NaN : mean(v))
nanstd(x) = (v = filter(!isnan, x); length(v) <= 1 ? NaN : std(v))
nanmin(x) = (v = filter(!isnan, x); isempty(v) ? NaN : minimum(v))
nanmax(x) = (v = filter(!isnan, x); isempty(v) ? NaN : maximum(v))

ens_df = combine(
    groupby(sum_df, [:case, :scale, :code, :backend]),
    :dims => first => :dims,
    nrow => :nseeds,
    :wall_s => mean => :wall_mean,
    :steps => (x -> round(Int, mean(x))) => :steps_mean,
    :cd => nanmean => :cd_mean, :cd => nanstd => :cd_seed_std, :cd => nanmin => :cd_min, :cd => nanmax => :cd_max,
    :cd_std => nanmean => :cd_rms_mean,
    :cl_rms => nanmean => :cl_rms_mean,
    :cl_amp => nanmean => :cl_amp_mean, :cl_amp => nanstd => :cl_amp_seed_std,
    :st => nanmean => :st_mean, :st => nanstd => :st_seed_std, :st => nanmin => :st_min, :st => nanmax => :st_max,
    :eps_peak => nanmean => :eps_peak_mean, :t_peak => nanmean => :t_peak_mean,
    :max_dE_rel => nanmean => :max_dE_rel_mean,
)
ens_df.speedup_vs_ref = ones(nrow(ens_df))
ref_code_for(c) = c == "tl" ? "wl" : c == "tlbiot" ? "bsbc" : c
for i in 1:nrow(ens_df)
    r = ens_df[i, :]
    rc = ref_code_for(r.code)
    m = filter(x -> x.case == r.case && x.scale == r.scale && x.code == rc, ens_df)
    nrow(m) >= 1 && (ens_df.speedup_vs_ref[i] = m.wall_mean[1] / r.wall_mean)
end
sort!(ens_df, [:case, :scale, :code, :backend])
writecsv_df(joinpath(tabdir, "val_ensemble.csv"), ens_df)
show(stdout, MIME"text/plain"(), ens_df; allcols = true); println()

## Figures (following makie-core skill)
set_theme!(theme_light(); fontsize = 12)
CCOL = Dict("wl" => colorant"#7f8c8d", "tl" => colorant"#3b6fb6", "bsbc" => colorant"#c9822b", "tlbiot" => colorant"#1b7a5a")
CLAB(code, bk) = code == "wl" ? "WaterLily" : code == "bsbc" ? "BiotSavartBCs" :
                 code == "tl" ? "TurboLily ($bk)" : "TurboLily BS ($bk)"

# Render z-order: published reference (back) -> WaterLily / BiotSavartBCs -> TurboLily (front).
zrank(r) = (r.code in ("wl", "bsbc") ? 0 : 1, r.seed, r.backend == "tiled" ? 1 : 0)

function runs_for(case, scale = 1)
    return sort(filter(r -> r.case == case && r.scale == scale, runs); by = zrank)
end

function grouped_legend(pos, groups, labels, titles; nbanks = 2, groupgap = 28)
    Legend(
        pos, groups, labels, titles;
        orientation = :horizontal, nbanks, titleposition = :top,
        titlehalign = :left, gridshalign = :left, gridsvalign = :top,
        groupgap, titlegap = 4, labelsize = 11, titlesize = 11,
        framevisible = false,
    )
end

# 1. Cylinder Re=100
let rs1 = runs_for("cylinder100", 1), rs2 = runs_for("cylinder100", 2)
    if !isempty(rs1)
        fig = Figure(size = (1060, 580), fontsize = 12)
        axd = Axis(fig[1, 1]; ylabel = "Drag coefficient C_d", title = "Cylinder Re = 100 · full time series (D = 48)", titlealign = :left)
        axz = Axis(fig[1, 2]; ylabel = "C_d", title = "Statistics window t U/D ∈ [150, 250]", titlealign = :left)
        axl = Axis(fig[2, 1]; xlabel = "t U/D", ylabel = "Lift coefficient C_l", title = "Transverse lift", titlealign = :left)
        axp = Axis(fig[2, 2]; xlabel = "Strouhal frequency f D/U", ylabel = "PSD of C_l", yscale = log10, title = "Lift power spectrum", titlealign = :left)
        linkxaxes!(axd, axl)
        hlines!(axz, [1.33]; color = :black, linestyle = :dot, linewidth = 1.3)
        vlines!(axp, [0.1643]; color = :black, linestyle = :dot, linewidth = 1.3)
        for r in rs1
            c = CCOL[r.code]; α = r.seed == 0 ? 0.95 : 0.40; lw = r.seed == 0 ? 1.8 : 0.9
            w = r.window[1] .<= r.t .<= r.window[2]
            lines!(axd, r.t, vec(r.vals[1, :]); color = (c, α), linewidth = lw)
            lines!(axz, r.t[w], vec(r.vals[1, w]); color = (c, α), linewidth = lw)
            lines!(axl, r.t, vec(r.vals[2, :]); color = (c, α), linewidth = lw)
            if r.seed == 0
                _, f, P = peak_frequency(vec(r.vals[2, w]), r.t[2] - r.t[1])
                keep = 0.02 .< f .<= 0.6
                lines!(axp, f[keep], P[keep] .+ eps(); color = c, linewidth = 1.6)
            end
        end
        for r in rs2
            c = CCOL[r.code]; w = r.window[1] .<= r.t .<= r.window[2]
            lines!(axz, r.t[w], vec(r.vals[1, w]); color = c, linestyle = :dash, linewidth = 1.6)
            _, f, P = peak_frequency(vec(r.vals[2, w]), r.t[2] - r.t[1])
            keep = 0.02 .< f .<= 0.6
            lines!(axp, f[keep], P[keep] .+ eps(); color = c, linestyle = :dash, linewidth = 1.5)
        end
        xlims!(axz, 190, 230); xlims!(axp, 0.05, 0.5)
        grouped_legend(
            fig[3, 1:2],
            [
                [
                    LineElement(color = CCOL["wl"], linewidth = 1.8),
                    LineElement(color = CCOL["tl"], linewidth = 1.8),
                    LineElement(color = (CCOL["tl"], 0.45), linewidth = 1.0),
                ],
                [
                    LineElement(color = :gray45, linestyle = :solid, linewidth = 1.6),
                    LineElement(color = :gray45, linestyle = :dash, linewidth = 1.6),
                ],
                [
                    LineElement(color = :black, linestyle = :dot, linewidth = 1.3),
                ],
            ],
            [
                ["WaterLily", "TurboLily (:generic)", "10⁻⁶ perturbed seeds"],
                ["D = 48", "D = 96"],
                ["Park et al. (1998) / Williamson (1996)"],
            ],
            ["Solver", "Resolution", "Reference"];
            nbanks = 2,
        )
        save(joinpath(figdir, "val_cylinder100.svg"), fig)
    end
end

# 2. TGV Re=1600
let rs1 = runs_for("tgv1600", 1), rs2 = runs_for("tgv1600", 2)
    if !isempty(rs1)
        fig = Figure(size = (1060, 465), fontsize = 12)
        axe = Axis(fig[1, 1]; xlabel = "t U/L", ylabel = "E / E₀", title = "Kinetic energy decay", titlealign = :left)
        axε = Axis(fig[1, 2]; xlabel = "t U/L", ylabel = "Dissipation rate ε = -dE/dt", title = "Energy dissipation rate", titlealign = :left)
        axd = Axis(fig[1, 3]; xlabel = "t U/L", ylabel = "|E - E_WL| / E₀", yscale = log10, title = "Difference to WaterLily", titlealign = :left)
        ref1 = first(filter(r -> r.code == "wl" && r.seed == 0, rs1))
        lines!(axe, DAIRAY_TGV.t, DAIRAY_TGV.E ./ DAIRAY_TGV.E[1]; color = :black, linewidth = 2.4)
        lines!(axε, DAIRAY_TGV.t, DAIRAY_TGV.eps_t; color = :black, linewidth = 2.4)
        for (rs, ls_base) in ((rs1, :solid), (rs2, :dash))
            isempty(rs) && continue
            ref = first(filter(r -> r.code == "wl" && r.seed == 0, rs))
            for r in rs
                s = run_stats(r)
                c = r.code == "wl" ? (r.seed > 0 ? colorant"#c9822b" : CCOL["wl"]) :
                    (r.backend == "tiled" ? colorant"#1b7a5a" : CCOL["tl"])
                ls = ls_base
                lines!(axe, r.t, s.E ./ s.E0; color = c, linestyle = ls, linewidth = 1.6)
                lines!(axε, r.t, s.eps; color = c, linestyle = ls, linewidth = 1.6)
                if !(r === ref)
                    diff = abs.(interp_cubic(r.t, vec(r.vals[1, :]), TQ_TGV) .- interp_cubic(ref.t, vec(ref.vals[1, :]), TQ_TGV)) ./ ref.vals[1, 1]
                    lines!(axd, TQ_TGV, max.(diff, 1.0e-8); color = c, linestyle = ls, linewidth = 1.5)
                end
            end
        end
        grouped_legend(
            fig[2, 1:3],
            [
                [
                    LineElement(color = CCOL["wl"], linewidth = 1.8),
                    LineElement(color = colorant"#c9822b", linewidth = 1.6),
                    LineElement(color = CCOL["tl"], linewidth = 1.8),
                    LineElement(color = colorant"#1b7a5a", linewidth = 1.8),
                ],
                [
                    LineElement(color = :gray45, linestyle = :solid, linewidth = 1.6),
                    LineElement(color = :gray45, linestyle = :dash, linewidth = 1.6),
                ],
                [
                    LineElement(color = :black, linewidth = 2.4),
                ],
            ],
            [
                ["WaterLily", "WaterLily (+10⁻⁶ seed)", "TurboLily (:generic)", "TurboLily (:tiled)"],
                ["128³", "256³"],
                ["Dairay et al. (2017) 512³ DNS"],
            ],
            ["Solver", "Resolution", "Reference"];
            nbanks = 2,
        )
        save(joinpath(figdir, "val_tgv1600.svg"), fig)
    end
end

# 3. Sphere Re=100 (steady) & Re=300 (periodic)
let r100 = runs_for("sphere100", 1), r300 = runs_for("sphere300", 1)
    if !isempty(r100) || !isempty(r300)
        fig = Figure(size = (1060, 540), fontsize = 12)
        ax1 = Axis(fig[1, 1]; xlabel = "t U/D", ylabel = "C_d", title = "Sphere Re = 100 · steady drag", titlealign = :left)
        ax2 = Axis(fig[1, 2]; xlabel = "t U/D", ylabel = "C_d", title = "Sphere Re = 300 · periodic window [150, 250]", titlealign = :left)
        ax3 = Axis(fig[1, 3]; xlabel = "f D/U", ylabel = "PSD of C_l", yscale = log10, title = "Sphere Re = 300 · lift spectrum", titlealign = :left)
        hlines!(ax1, [1.096]; color = :black, linestyle = :dot, linewidth = 1.4)
        for r in r100
            c = CCOL[r.code]; ls = r.backend == "tiled" ? :dash : :solid
            lines!(ax1, r.t, vec(r.vals[1, :]); color = c, linestyle = ls, linewidth = 1.6)
        end
        ylims!(ax1, 0.85, 1.55)
        hlines!(ax2, [0.656]; color = :black, linestyle = :dot, linewidth = 1.4)
        vlines!(ax3, [0.137]; color = :black, linestyle = :dot, linewidth = 1.4)
        for r in r300
            c = CCOL[r.code]; α = r.seed == 0 ? 0.95 : 0.35; lw = r.seed == 0 ? 1.7 : 0.9
            ls = r.backend == "tiled" ? :dash : :solid
            w = r.window[1] .<= r.t .<= r.window[2]
            lines!(ax2, r.t[w], vec(r.vals[1, w]); color = (c, α), linestyle = ls, linewidth = lw)
            if r.seed == 0
                s = run_stats(r)
                _, f, P = peak_frequency(vec(r.vals[s.cl_dir, w]), r.t[2] - r.t[1])
                keep = 0.03 .< f .<= 0.45
                lines!(ax3, f[keep], P[keep] .+ eps(); color = c, linestyle = ls, linewidth = 1.6)
            end
        end
        xlims!(ax2, 180, 250); ylims!(ax2, 0.53, 0.68)
        xlims!(ax3, 0.04, 0.35)
        grouped_legend(
            fig[2, 1:3],
            [
                [
                    LineElement(color = CCOL["wl"], linewidth = 1.8),
                    LineElement(color = CCOL["tl"], linewidth = 1.8),
                    LineElement(color = CCOL["bsbc"], linewidth = 1.8),
                    LineElement(color = CCOL["tlbiot"], linewidth = 1.8),
                ],
                [
                    LineElement(color = :gray45, linestyle = :solid, linewidth = 1.8),
                    LineElement(color = :gray45, linestyle = :dash, linewidth = 1.8),
                ],
                [
                    LineElement(color = :black, linestyle = :dot, linewidth = 1.4),
                ],
            ],
            [
                ["WaterLily (Free-slip, 8D×4D×4D)", "TurboLily (Free-slip, 8D×4D×4D)", "BiotSavartBCs (Biot-Savart, 4D×2D×2D)", "TurboLily (Biot-Savart, 4D×2D×2D)"],
                ["Ref / :generic", ":tiled"],
                ["Published DNS / Exp. (unbounded)"],
            ],
            ["Solver & BC", "Backend", "Reference"];
            nbanks = 2,
        )
        save(joinpath(figdir, "val_sphere100_300.svg"), fig)
    end
end

# 4. Sphere Re=3700 multi-seed ensemble trajectories & running mean
let r37 = runs_for("sphere3700", 1), r37_s2 = runs_for("sphere3700", 2)
    if !isempty(r37)
        fig = Figure(size = (1060, 705), fontsize = 12)
        pairs = [("Free-slip BCs (8D×4D×4D, 5% blockage)", ("wl", "tl")), ("Biot-Savart BCs (4D×2D×2D, unbounded)", ("bsbc", "tlbiot"))]
        for (col, (ptitle, (c_ref, c_tl))) in enumerate(pairs)
            ax_t = Axis(fig[1, col]; ylabel = col == 1 ? "C_d(t)" : "", xlabel = "t U/D", title = "$ptitle · seeds", titlealign = :left)
            ax_m = Axis(fig[2, col]; ylabel = col == 1 ? "Running mean C̄_d(50..T)" : "", xlabel = "Window end T [D/U]", title = "Cumulative mean convergence", titlealign = :left)
            ax_p = Axis(fig[3, col]; ylabel = col == 1 ? "Mean lift PSD" : "", xlabel = "Strouhal frequency f D/U", yscale = log10, title = "Ensemble lift spectrum", titlealign = :left)
            hlines!(ax_t, [0.394]; color = :black, linestyle = :dot, linewidth = 1.3)
            hlines!(ax_m, [0.394]; color = :black, linestyle = :dot, linewidth = 1.3)
            vlines!(ax_p, [0.215]; color = :black, linestyle = :dot, linewidth = 1.3)
            hlines!(ax_t, [0.355]; color = :gray45, linestyle = :dashdot, linewidth = 1.3)
            hlines!(ax_m, [0.355]; color = :gray45, linestyle = :dashdot, linewidth = 1.3)
            vlines!(ax_p, [0.210]; color = :gray45, linestyle = :dashdot, linewidth = 1.3)
            for code in (c_ref, c_tl)
                sub = filter(r -> r.code == code && (code in ("wl", "bsbc") || r.backend == "tiled"), r37)
                isempty(sub) && continue
                c = CCOL[code]
                tgrid = sub[1].t
                w = sub[1].window[1] .<= tgrid .<= sub[1].window[2]
                cd_mat = zeros(length(tgrid), length(sub))
                cm_mat = zeros(count(w), length(sub))
                psd_mat = nothing; fvec = Float64[]
                for (k, r) in enumerate(sub)
                    cdv = vec(r.vals[1, :])
                    cd_mat[:, k] .= cdv
                    lines!(ax_t, r.t, cdv; color = (c, 0.25), linewidth = 0.8)
                    cdw = cdv[w]
                    cm = cumsum(cdw) ./ collect(1:length(cdw))
                    cm_mat[:, k] .= cm
                    lines!(ax_m, tgrid[w], cm; color = (c, 0.30), linewidth = 0.9)
                    s = run_stats(r)
                    _, fv, P = peak_frequency(vec(r.vals[s.cl_dir, w]), r.t[2] - r.t[1])
                    if psd_mat === nothing
                        fvec = fv
                        psd_mat = zeros(length(fv), length(sub))
                    end
                    psd_mat[:, k] .= P
                end
                lines!(ax_t, tgrid, vec(mean(cd_mat; dims = 2)); color = c, linewidth = 2.1)
                lines!(ax_m, tgrid[w], vec(mean(cm_mat; dims = 2)); color = c, linewidth = 2.1)
                if psd_mat !== nothing
                    keep = 0.04 .< fvec .<= 0.45
                    pm = vec(mean(psd_mat; dims = 2))[keep]
                    lines!(ax_p, fvec[keep], pm .+ eps(); color = c, linewidth = 1.9)
                end
            end
            xlims!(ax_t, 30, 150); ylims!(ax_t, 0.34, 0.45)
            xlims!(ax_m, 60, 150); ylims!(ax_m, 0.345, 0.425)
            xlims!(ax_p, 0.04, 0.45)
        end
        grouped_legend(
            fig[4, 1:2],
            [
                [
                    LineElement(color = CCOL["wl"], linewidth = 2.0),
                    LineElement(color = CCOL["tl"], linewidth = 2.0),
                    LineElement(color = CCOL["bsbc"], linewidth = 2.0),
                    LineElement(color = CCOL["tlbiot"], linewidth = 2.0),
                ],
                [
                    LineElement(color = (:gray, 0.35), linewidth = 1.0),
                ],
                [
                    LineElement(color = :black, linestyle = :dot, linewidth = 1.3),
                    LineElement(color = :gray45, linestyle = :dashdot, linewidth = 1.3),
                ],
            ],
            [
                ["WaterLily (Free-slip)", "TurboLily (:tiled, Free-slip)", "BiotSavartBCs (Biot-Savart)", "TurboLily (:tiled, Biot-Savart)"],
                ["Individual 10⁻⁶ seeds"],
                ["Rodriguez et al. (2011) DNS (Cd=0.394, St=0.215)", "Yun et al. (2006) LES (Cd=0.355, St=0.21)"],
            ],
            ["5-seed mean", "Seeds", "Reference"];
            nbanks = 2,
        )
        save(joinpath(figdir, "val_sphere3700_ens.svg"), fig)

        # 5. Ensemble summary strip chart at Re=3700
        fig5 = Figure(size = (1060, 445), fontsize = 12)
        groups = [
            ("WL (Slip)", "wl", "ref", 1),
            ("TL :tiled (Slip)", "tl", "tiled", 1),
            ("TL :gen (Slip)", "tl", "generic", 1),
            ("BSBC (BS)", "bsbc", "ref", 1),
            ("TL :tiled (BS)", "tlbiot", "tiled", 1),
            ("TL :gen (BS)", "tlbiot", "generic", 1),
            ("TL :tiled (BS D96)", "tlbiot", "tiled", 2),
        ]
        metrics = [(:cd, "Mean C_d", 0.394, 0.39, 0.355), (:cd_std, "std(C_d)", NaN, NaN, NaN), (:cl_rms, "C_l,rms", NaN, NaN, NaN), (:st, "Strouhal St", 0.215, 0.225, 0.210)]
        for (mi, (col, mtitle, dns_v, exp_v, les_v)) in enumerate(metrics)
            ax = Axis(fig5[1, mi]; title = mtitle, titlealign = :left, xticks = (1:length(groups), [g[1] for g in groups]), xticklabelrotation = π / 4)
            isnan(dns_v) || hlines!(ax, [dns_v]; color = :black, linestyle = :dot, linewidth = 1.3)
            isnan(exp_v) || hlines!(ax, [exp_v]; color = :gray50, linestyle = :dash, linewidth = 1.1)
            isnan(les_v) || hlines!(ax, [les_v]; color = :gray45, linestyle = :dashdot, linewidth = 1.2)
            for (gi, (_, code, bk, sc)) in enumerate(groups)
                sub = filter(r -> r.case == "sphere3700" && r.code == code && r.backend == bk && r.scale == sc, sum_df)
                isempty(sub) && continue
                vals = filter(!isnan, sub[!, col])
                isempty(vals) && continue
                c = CCOL[code]
                scatter!(ax, fill(Float64(gi), length(vals)), vals; color = (c, 0.50), markersize = 7)
                m = mean(vals)
                scatter!(ax, [Float64(gi)], [m]; color = c, marker = :diamond, markersize = 11, strokecolor = :black, strokewidth = 1.0)
                if length(vals) > 1
                    s = std(vals)
                    errorbars!(ax, [Float64(gi)], [m], [s], [s]; color = c, whiskerwidth = 6, linewidth = 1.5)
                end
            end
        end
        grouped_legend(
            fig5[2, 1:4],
            [
                [
                    MarkerElement(color = (:gray50, 0.5), marker = :circle, markersize = 8),
                    MarkerElement(color = :gray50, marker = :diamond, markersize = 10, strokecolor = :black, strokewidth = 1.0),
                ],
                [
                    LineElement(color = :black, linestyle = :dot, linewidth = 1.3),
                    LineElement(color = :gray45, linestyle = :dashdot, linewidth = 1.2),
                    LineElement(color = :gray50, linestyle = :dash, linewidth = 1.1),
                ],
            ],
            [
                ["Individual seed run", "Ensemble mean ± 1σ"],
                ["Rodriguez et al. (2011) DNS", "Yun et al. (2006) LES", "Achenbach (1972) / Kim & Durbin (1988) Exp."],
            ],
            ["Ensemble", "Reference"];
            nbanks = 2,
        )
        save(joinpath(figdir, "val_sphere3700_stats.svg"), fig5)
    end
end

# 6. Symmetric 1/8 TGV Re=1600 (kinetic energy & resolved enstrophy dissipation, WaterLily CPC benchmark)
let sym_files = sort(filter(f -> endswith(f, ".jld2") && startswith(basename(f), "tgv_sym_"), readdir(rundir; join = true)))
    if !isempty(sym_files)
        sruns = map(sym_files) do f
            d = load(f)
            (; (Symbol(k) => v for (k, v) in d)...)
        end
        ref_sym = Dict{Int, Any}()
        for r in sruns
            r.code == "wl" && r.seed == 0 && (ref_sym[r.N] = r)
        end
        sym_df = DataFrame(
            N = Int[], code = String[], backend = String[], seed = Int[], steps = Int[], wall_s = Float64[],
            speedup_vs_ref = Float64[], E0 = Float64[], E20 = Float64[],
            eps_tot_peak = Float64[], t_tot_peak = Float64[],
            eps_cell_peak = Float64[], t_cell_peak = Float64[],
            eps_edge_peak = Float64[], t_edge_peak = Float64[],
            max_dE_rel = Float64[], max_deps_cell_rel = Float64[], max_deps_edge_rel = Float64[],
        )
        sym_diag(r) = begin
            E = vec(r.vals[1, :]); ec = vec(r.vals[2, :]); ee = vec(r.vals[3, :]); t = r.t
            et = -[(E[min(i + 1, end)] - E[max(i - 1, 1)]) / (t[min(i + 1, end)] - t[max(i - 1, 1)]) for i in eachindex(t)]
            (; E, et, ec, ee)
        end
        for r in sruns
            d = sym_diag(r)
            kt = argmax(d.et); kc = argmax(d.ec); ke = argmax(d.ee)
            dE = NaN; dec = NaN; dee = NaN; sp = 1.0
            if haskey(ref_sym, r.N)
                ref = ref_sym[r.N]; dr = sym_diag(ref)
                sp = ref.wall / r.wall
                if !(r === ref)
                    dE = maximum(abs, interp_cubic(r.t, d.E, TQ_TGV) .- interp_cubic(ref.t, dr.E, TQ_TGV)) / dr.E[1]
                    dec = maximum(abs, interp_cubic(r.t, d.ec, TQ_TGV) .- interp_cubic(ref.t, dr.ec, TQ_TGV)) / maximum(dr.ec)
                    dee = maximum(abs, interp_cubic(r.t, d.ee, TQ_TGV) .- interp_cubic(ref.t, dr.ee, TQ_TGV)) / maximum(dr.ee)
                end
            end
            push!(
                sym_df, (
                    r.N, r.code, isempty(r.backend) ? "ref" : r.backend, r.seed, r.steps[end], r.wall,
                    sp, d.E[1], d.E[end],
                    d.et[kt], r.t[kt], d.ec[kc], r.t[kc], d.ee[ke], r.t[ke],
                    dE, dec, dee,
                )
            )
        end
        sort!(sym_df, [:N, :code, :backend, :seed])
        writecsv_df(joinpath(tabdir, "val_tgv_sym.csv"), sym_df)
        show(stdout, MIME"text/plain"(), sym_df; allcols = true); println()

        fig6 = Figure(size = (1060, 465), fontsize = 12)
        axe = Axis(fig6[1, 1]; xlabel = "t U/L", ylabel = "E / U²", title = "Symmetric 1/8 TGV · kinetic energy", titlealign = :left)
        axε = Axis(fig6[1, 2]; xlabel = "t U/L", ylabel = "ε_res = ν⟨|ω|²⟩ [U³/L]", title = "Resolved dissipation rate", titlealign = :left)
        axd = Axis(fig6[1, 3]; xlabel = "t U/L", ylabel = "|Δε_res| / ε_peak", yscale = log10, title = "Dissipation difference vs WL", titlealign = :left)
        lstyles = Dict(64 => :dot, 128 => :dash, 256 => :solid)
        lines!(axe, DAIRAY_TGV.t, DAIRAY_TGV.E; color = :black, linewidth = 2.4)
        lines!(axε, DAIRAY_TGV.t, DAIRAY_TGV.eps; color = :black, linewidth = 2.4)
        for r in sort(sruns; by = r -> (r.N, zrank(r)))
            d = sym_diag(r)
            c = r.code == "wl" ? (r.seed > 0 ? colorant"#c9822b" : CCOL["wl"]) :
                (r.backend == "tiled" ? colorant"#1b7a5a" : CCOL["tl"])
            ls = get(lstyles, r.N, :solid)
            lines!(axe, r.t, d.E; color = c, linestyle = ls, linewidth = r.N == 256 ? 1.8 : 1.3)
            lines!(axε, r.t, d.ec; color = c, linestyle = ls, linewidth = r.N == 256 ? 1.8 : 1.3)
            if haskey(ref_sym, r.N) && !(r === ref_sym[r.N])
                ref = ref_sym[r.N]; dr = sym_diag(ref)
                diff = abs.(interp_cubic(r.t, d.ec, TQ_TGV) .- interp_cubic(ref.t, dr.ec, TQ_TGV)) ./ maximum(dr.ec)
                lines!(axd, TQ_TGV, max.(diff, 1.0e-7); color = c, linestyle = ls, linewidth = 1.4)
            end
        end
        grouped_legend(
            fig6[2, 1:3],
            [
                [
                    LineElement(color = CCOL["wl"], linewidth = 1.8),
                    LineElement(color = colorant"#c9822b", linewidth = 1.6),
                    LineElement(color = CCOL["tl"], linewidth = 1.8),
                    LineElement(color = colorant"#1b7a5a", linewidth = 1.8),
                ],
                [
                    LineElement(color = :gray45, linestyle = :solid, linewidth = 1.8),
                    LineElement(color = :gray45, linestyle = :dash, linewidth = 1.4),
                    LineElement(color = :gray45, linestyle = :dot, linewidth = 1.4),
                ],
                [
                    LineElement(color = :black, linewidth = 2.4),
                ],
            ],
            [
                ["WaterLily", "WaterLily (+10⁻⁶ seed)", "TurboLily (:generic)", "TurboLily (:tiled)"],
                ["256³", "128³", "64³"],
                ["Dairay et al. (2017) 512³ DNS"],
            ],
            ["Solver", "Resolution", "Reference"];
            nbanks = 2,
        )
        save(joinpath(figdir, "val_tgv_sym.svg"), fig6)
    end
end
@info "Validation analysis complete"
