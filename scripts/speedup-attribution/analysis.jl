# Decompose the TurboLily speedup from bench.jl runs: phase breakdowns, a ledger of
# savings per change (algorithmic / kernel efficiency / host overhead), ablations, and
# SVG figures and CSV tables.
#
#   julia --project=scripts/analysis scripts/speedup-attribution/analysis.jl <a10|gh200> [RUNDIR] [FIGDIR] [TABDIR]
using JLD2, DataFrames, Statistics, Printf, CairoMakie
include(joinpath(@__DIR__, "..", "common.jl"))
##
# utilities
mode = length(ARGS) >= 1 ? ARGS[1] : "a10"
prefix = mode == "a10" ? "" : "$(mode)_"
gpu_label = mode == "a10" ? "NVIDIA A10" : "NVIDIA GH200 96GB"
default_rundir = let r = joinpath(@__DIR__, "data", "runs_$(mode)"); isdir(r) ? r : joinpath(@__DIR__, "data", "runs") end
rundir = length(ARGS) >= 2 ? ARGS[2] : default_rundir
figdir = length(ARGS) >= 3 ? ARGS[3] : default_figdir(joinpath("figures", "v1"))
tabdir = length(ARGS) >= 4 ? ARGS[4] : default_datadir("speedup-attribution")
mkpath(figdir); mkpath(tabdir)

wall(r) = haskey(r, "wall_med") ? r["wall_med"] : minimum(r["wall"])

function load_runs(dir)
    runs = Dict{NTuple{4, Any}, Dict{String, Any}}()
    for f in readdir(dir; join = true)
        b = basename(f)
        (endswith(b, ".jld2") && !startswith(b, "momentum_split") && !endswith(b, "attribution.jld2")) || continue
        d = load(f)
        haskey(d, "phases") || continue
        # CUPTI tracing inflates kernel durations slightly. Where the profiled device time
        # exceeds the unprofiled wall time, scale the phases down to it (host gap = 0).
        ph = d["phases"]
        if ph !== nothing
            total = sum(ph.dev_ms)
            d["devscale"] = min(1.0, wall(d) / total)
            ph.dev_ms .*= d["devscale"]
        end
        runs[(d["case"], d["n"], d["impl"], d["variant"])] = d
    end
    return runs
end

dev(r, ps...) = sum((row.dev_ms for row in eachrow(r["phases"]) if row.phase in ps); init = 0.0)
devall(r) = sum(r["phases"].dev_ms)
idle(r) = wall(r) - devall(r)
col(r, c, ps...) = sum((row[c] for row in eachrow(r["phases"]) if row.phase in ps); init = 0.0)
calls(r, p) = col(r, :calls, p)

# phase → display group
const GROUPS = [
    "Measure + coefficients" => ["measure", "pois_update"],
    "Momentum" => ["momentum"],
    "Domain BCs" => ["bc", "pflow"],
    "Pressure scaling" => ["scale"],
    "Source + residual" => ["src", "mg_resid", "mg_resid_fix"],
    "V-cycles" => ["mg_cycle"],
    "Convergence checks" => ["mg_norm"],
    "Velocity correction" => ["correct", "p_update"],
    "Vorticity" => ["vort1", "vortN"],
    "FMM" => ["fmm1", "fmmN"],
    "Biot-Savart BC update" => ["biot_bc1", "biot_bcN", "biot_fix", "biot_norm"],
    "CFL" => ["cfl"],
    "Other" => ["other", "unmatched"],
]
group_names = [first(g) for g in GROUPS]
push!(group_names, "Host gaps (GPU idle)")

function breakdown(r)
    v = [dev(r, last(g)...) for g in GROUPS]
    push!(v, idle(r))
    return v
end

"""
Savings ledger, reference → TurboLily, in ms per step. Each entry is (item, category, ms).
The entries sum to wall(ref) - wall(turbo). Ablation runs split items where they exist.
"""
function ledger(runs, case, n)
    R = runs[(case, n, "ref", "ph")]; T = runs[(case, n, "turbo", "ph")]
    get_ = v -> get(runs, (case, n, "turbo", v), nothing)
    Tng, Tnr, Tff, Tfv = get_("nographs"), get_("noreg"), get_("fullfmm"), get_("fullvort")
    L = Tuple{String, Symbol, Float64}[]
    d(ps...) = dev(R, ps...) - dev(T, ps...)
    # the phases that read the regular-cell flags are priced against the noreg run first
    B = Tnr === nothing ? T : Tnr
    db(ps...) = dev(R, ps...) - dev(B, ps...)
    biot = startswith(case, "biot")
    push!(L, ("Measure: band-only rewrite (1.5)", :alg, d("measure", "pois_update")))
    push!(L, ("Momentum: one fused kernel per phase (2.1)", :kern, d("momentum")))
    push!(L, ("Domain BCs and pflowBC (2.4, 2.5)", :kern, d("bc", "pflow")))
    # per-call device time
    pc(r, p) = dev(r, p) / max(calls(r, p), 1)
    if biot
        # BiotSavartBCs 1.2 also keeps the pressure cumulative (one velocity update per
        # projection), refreshes ω only in the body's bounding box after the first evaluation,
        # and re-sums the FMM only at the targets that see that box. The updates (vortN, fmmN)
        # are split into kernel efficiency and algorithm with the ratio k of a full evaluation
        # in both codes: the reference's update priced in TurboLily's kernels is dev(R)/k.
        push!(L, ("Pressure solved in physical units (1.3)", :alg, d("scale")))
        push!(L, ("Residual source kernel", :kern, db("src")))
        push!(L, ("Velocity correction kernel + CFL", :kern, db("correct", "cfl")))
        # full vorticity per call: reference first evaluation, TurboLily fullvort update
        kv = Tfv === nothing ? NaN : pc(R, "vort1") / pc(Tfv, "vortN")
        if Tfv === nothing
            push!(L, ("Vorticity", :kern, d("vort1", "vortN")))
        else
            full1 = calls(T, "vort1") * pc(Tfv, "vortN")      # TurboLily, full ω at each first evaluation
            push!(L, ("Vorticity: kernels (2.4)", :kern, dev(R, "vort1") - full1 + dev(R, "vortN") * (1 - 1 / kv)))
            push!(L, ("Vorticity: layer + fused curl-restrict (1.1)", :alg, full1 - dev(T, "vort1")))
            push!(L, ("Vorticity: affected cells vs body box", :alg, dev(R, "vortN") / kv - dev(T, "vortN")))
        end
        kf = pc(R, "fmm1") / pc(T, "fmm1")
        push!(L, ("FMM kernel: split lines, rsqrt / tables, P lanes (2.4, 2.6)", :kern, d("fmm1") + dev(R, "fmmN") * (1 - 1 / kf)))
        push!(L, ("Incremental FMM on Δω", :alg, dev(R, "fmmN") / kf - dev(T, "fmmN")))
        push!(L, ("Boundary-only norms and flux fix (1.2)", :alg, d("biot_bc1", "biot_bcN", "biot_fix", "biot_norm")))
    else
        push!(L, ("Pressure solved in physical units (1.3)", :alg, d("scale")))
        push!(L, ("Residual source kernel", :kern, db("src")))
        push!(L, ("Residual folded into source kernel (1.4, 2.3)", :alg, d("mg_resid", "mg_resid_fix")))
        push!(L, ("Velocity correction kernel + CFL", :kern, db("correct", "cfl")))
    end
    if Tnr === nothing
        push!(L, ("V-cycles", :kern, d("mg_cycle")))
    else
        push!(L, ("V-cycles: fused smoother/prolongation kernels (2.3)", :kern, dev(R, "mg_cycle") - dev(Tnr, "mg_cycle")))
        push!(L, ("Compressed regular-cell stencil (2.2)", :kern, dev(Tnr, "mg_cycle", "src", "correct", "cfl") - dev(T, "mg_cycle", "src", "correct", "cfl")))
    end
    push!(L, ("Convergence norms inside kernels (2.3)", :kern, d("mg_norm")))
    push!(L, ("Other", :kern, d("other", "unmatched")))
    if Tng === nothing
        push!(L, ("Host gaps: fewer launches and syncs", :host, idle(R) - idle(T)))
    else
        push!(L, ("Host gaps: fewer launches and syncs", :host, idle(R) - idle(Tng)))
        push!(L, ("Host gaps: CUDA graphs (2.3)", :host, idle(Tng) - idle(T)))
    end
    # Alternative ordering (algorithmic change priced in the reference's kernels): the
    # update items 1.2 and 1.3 cost k times more there.
    alt = 0.0
    if biot
        alt += (kf - 1) * (dev(R, "fmmN") / kf - dev(T, "fmmN"))
        Tfv === nothing || (alt += (kv - 1) * (dev(R, "vortN") / kv - dev(T, "vortN")))
    end
    ALT[(case, n)] = alt
    total = sum(x[3] for x in L)
    @assert isapprox(total, wall(R) - wall(T); atol = 1.0e-9) "ledger does not close: $total vs $(wall(R) - wall(T))"
    return L
end

const ALT = Dict{Tuple{String, Int}, Float64}()
catsum(L, c) = sum((x[3] for x in L if x[2] == c); init = 0.0)

# --- plotting
const CATCOL = Dict(:alg => colorant"#1b7a5a", :kern => colorant"#3b6fb6", :host => colorant"#c9822b")
const CATLABEL = Dict(:alg => "Algorithmic (less work)", :kern => "Kernel efficiency (same work, faster)", :host => "Host gaps (launches, syncs)")
group_colors = [
    colorant"#8c6bb1", colorant"#3b6fb6", colorant"#9ecae1", colorant"#b15928", colorant"#fdbf6f",
    colorant"#1b7a5a", colorant"#e31a1c", colorant"#a6d854", colorant"#f781bf", colorant"#6a3d9a",
    colorant"#fb9a99", colorant"#666666", colorant"#bbbbbb", colorant"#ffd92f",
]
case_title(c) = Dict(
    "sphere" => "Free-slip BCs (sphere)", "biot" => "Biot-Savart BCs (sphere)",
    "sphere-moving" => "Free-slip BCs (moving sphere)", "biot-moving" => "Biot-Savart BCs (moving sphere)"
)[c]
grid_label(n) = "$(n)×$(n ÷ 2)×$(n ÷ 2)"
cells_label(n) = (c = n * (n ÷ 2)^2; c ≥ 1.0e6 ? @sprintf("%.1fM", c / 1.0e6) : @sprintf("%.0fk", c / 1.0e3))

"Horizontal stacked bars: reference and TurboLily, one pair per case."
function plot_breakdown!(ax, runs, keys_; labels)
    ys = Float64[]; xs = Float64[]; grp = Int[]; ticks = String[]
    for (k, (case, n)) in enumerate(keys_)
        for (j, impl) in enumerate(("ref", "turbo"))
            r = runs[(case, n, impl, "ph")]
            y = 3k - j + 1
            v = breakdown(r)
            for (g, x) in enumerate(v)
                x > 0 || continue
                push!(ys, y); push!(xs, x); push!(grp, g)
            end
        end
    end
    isempty(xs) && return ax
    barplot!(ax, ys, xs; stack = grp, color = group_colors[grp], direction = :x, gap = 0.15)
    ax.yticks = ([3k - j + 1 for k in eachindex(keys_) for j in 1:2], [l for l in labels for _ in 1:2] .* repeat([" · ref", " · Turbo"], length(keys_)))
    return ax
end

function waterfall!(ax, L; title = "")
    items = filter(x -> abs(x[3]) > 0.0, L)
    sort!(items; by = x -> -x[3])
    y = length(items):-1:1
    barplot!(ax, collect(y), [x[3] for x in items]; direction = :x, color = [CATCOL[x[2]] for x in items])
    ax.yticks = (collect(y), [x[1] for x in items])
    ax.title = title
    vlines!(ax, [0]; color = :black, linewidth = 0.8)
    return ax
end
##
# load
runs = load_runs(rundir)
mkpath(figdir); mkpath(tabdir)
sizes = sort(unique(k[2] for k in keys(runs) if k[1] == "sphere"))
@info "runs" length(runs) sizes
##
# summary table: wall times, speedups, iterations, launches, syncs
summary = DataFrame(
    case = String[], n = Int[], cells = Int[], ref_ms = Float64[], turbo_ms = Float64[], speedup = Float64[],
    ref_dev = Float64[], turbo_dev = Float64[], ref_idle = Float64[], turbo_idle = Float64[],
    ref_vcyc = Float64[], turbo_vcyc = Float64[], ref_launch = Float64[], turbo_launch = Float64[],
    ref_kern = Float64[], turbo_kern = Float64[], ref_dtoh = Float64[], turbo_dtoh = Float64[],
    ref_native = Float64[], turbo_native = Float64[], tpass = Float64[],
)
for case in ("sphere", "biot", "sphere-moving", "biot-moving"), n in sizes
    haskey(runs, (case, n, "ref", "ph")) && haskey(runs, (case, n, "turbo", "ph")) || continue
    R = runs[(case, n, "ref", "ph")]; T = runs[(case, n, "turbo", "ph")]
    nat(impl) = haskey(runs, (case, n, impl, "native")) ? wall(runs[(case, n, impl, "native")]) : NaN
    push!(
        summary, (
            case, n, R["cells"], wall(R), wall(T), wall(R) / wall(T), devall(R), devall(T), idle(R), idle(T),
            mean(R["npois"]), mean(T["npois"]),
            sum(R["phases"].launches), sum(T["phases"].launches), sum(R["phases"].kernels), sum(T["phases"].kernels),
            sum(R["phases"].dtoh), sum(T["phases"].dtoh), nat("ref"), nat("turbo"), T["tpass"],
        )
    )
end
show(stdout, MIME"text/plain"(), summary; allcols = true); println()
##
# ledgers for all cases and sizes
ledgers = Dict((case, n) => ledger(runs, case, n) for (case, n) in zip(summary.case, summary.n))
attr = DataFrame(case = String[], n = Int[], ref_ms = Float64[], turbo_ms = Float64[], alg = Float64[], kern = Float64[], host = Float64[])
for row in eachrow(summary)
    L = ledgers[(row.case, row.n)]
    push!(attr, (row.case, row.n, row.ref_ms, row.turbo_ms, catsum(L, :alg), catsum(L, :kern), catsum(L, :host)))
end
attr.alg_refunits = attr.alg .+ [ALT[(r.case, r.n)] for r in eachrow(attr)]
attr.devscale_ref = [runs[(r.case, r.n, "ref", "ph")]["devscale"] for r in eachrow(attr)]
attr.devscale_turbo = [runs[(r.case, r.n, "turbo", "ph")]["devscale"] for r in eachrow(attr)]
attr.saved = attr.ref_ms .- attr.turbo_ms
attr.alg_pct = 100 .* attr.alg ./ attr.saved
attr.alg_refunits_pct = 100 .* attr.alg_refunits ./ attr.saved
attr.kern_pct = 100 .* attr.kern ./ attr.saved
attr.host_pct = 100 .* attr.host ./ attr.saved
# speedup if only one category had been applied
attr.speedup_alg_only = attr.ref_ms ./ (attr.ref_ms .- attr.alg)
attr.speedup_without_alg = attr.ref_ms ./ (attr.turbo_ms .+ attr.alg)
show(stdout, MIME"text/plain"(), attr; allcols = true); println()
##
# ablation table: wall and changed phase
abl = DataFrame(case = String[], n = Int[], variant = String[], wall = Float64[], dwall = Float64[], dwall_pct = Float64[])
abl_vars = mode == "gh200" ? ("nographs", "noreg", "fullfmm", "fullvort", "notiled") : ("nographs", "noreg", "fullfmm", "fullvort")
for (case, n) in zip(summary.case, summary.n), v in abl_vars
    haskey(runs, (case, n, "turbo", v)) || continue
    T = runs[(case, n, "turbo", "ph")]; A = runs[(case, n, "turbo", v)]
    push!(abl, (case, n, v, wall(A), wall(A) - wall(T), 100 * (wall(A) / wall(T) - 1)))
end
show(stdout, MIME"text/plain"(), abl); println()
##
# Figure 1: phase breakdown at 256 and 512 (or available sizes)
fig1 = Figure(size = (1000, 640), fontsize = 13)
fig1_sizes = let s256 = filter(≥(256), sizes); isempty(s256) ? sizes : s256 end
for (j, n) in enumerate(fig1_sizes)
    ax = Axis(fig1[j, 1]; xlabel = j == length(fig1_sizes) ? "time per step [ms]" : "", title = "$(grid_label(n)) ($(cells_label(n)) cells), $gpu_label", titlealign = :left)
    ks = [(c, n) for c in ("sphere", "biot") if haskey(runs, (c, n, "ref", "ph"))]
    plot_breakdown!(ax, runs, ks; labels = [case_title(c) for (c, _) in ks])
end
present = [g for (g, nm) in enumerate(group_names) if any(breakdown(r)[g] > 1.0e-3 for r in values(runs) if r["variant"] == "ph")]
Legend(fig1[:, 2], [PolyElement(color = group_colors[g]) for g in present], group_names[present]; framevisible = false)
isinteractive() && display(fig1)
##
# Figure 2: share of time per phase group vs size, both codes
fig2 = Figure(size = (1000, 560), fontsize = 13)
for (i, case) in enumerate(("sphere", "biot")), (j, impl) in enumerate(("ref", "turbo"))
    ns = [n for n in sizes if haskey(runs, (case, n, impl, "ph"))]
    ax = Axis(
        fig2[i, j]; title = "$(case_title(case)) · $(impl == "ref" ? "Reference" : "TurboLily")",
        titlealign = :left, xticks = (eachindex(ns), cells_label.(ns)), ylabel = j == 1 ? "share of step time [%]" : "",
        xlabel = i == 2 ? "grid cells" : "", limits = (nothing, (0, 100))
    )
    xs = Int[]; ys = Float64[]; gs = Int[]
    for (k, n) in enumerate(ns)
        v = breakdown(runs[(case, n, impl, "ph")])
        v = 100 .* v ./ sum(v)
        for (g, y) in enumerate(v)
            y > 0 || continue
            push!(xs, k); push!(ys, y); push!(gs, g)
        end
    end
    barplot!(ax, xs, ys; stack = gs, color = group_colors[gs], gap = 0.2)
end
Legend(fig2[:, 3], [PolyElement(color = group_colors[g]) for g in present], group_names[present]; framevisible = false)
isinteractive() && display(fig2)
##
# Figure 3: savings ledgers (waterfalls) at 256 (or largest available)
nmid = 256 in sizes ? 256 : maximum(sizes)
fig3 = Figure(size = (1100, 820), fontsize = 13)
for (i, case) in enumerate(("sphere", "biot"))
    haskey(ledgers, (case, nmid)) || continue
    row = only(eachrow(filter(r -> r.case == case && r.n == nmid, summary)))
    ax = Axis(fig3[i, 1]; xlabel = i == 2 ? "time saved per step [ms]" : "")
    waterfall!(ax, ledgers[(case, nmid)]; title = @sprintf("%s, %s: %.2f → %.2f ms/step (%.1f×)", case_title(case), grid_label(nmid), row.ref_ms, row.turbo_ms, row.speedup))
end
any(haskey(ledgers, (c, nmid)) for c in ("sphere", "biot")) && haskey(ledgers, ("biot", nmid)) && rowsize!(fig3.layout, 2, Relative(0.6))
Legend(fig3[3, 1], [PolyElement(color = CATCOL[c]) for c in (:alg, :kern, :host)], [CATLABEL[c] for c in (:alg, :kern, :host)]; orientation = :horizontal, framevisible = false)
isinteractive() && display(fig3)
##
# Figure 4: attribution vs size (ms saved per category, and as share)
fig4 = Figure(size = (1000, 420), fontsize = 13)
for (i, case) in enumerate(("sphere", "biot"))
    a = filter(r -> r.case == case, attr)
    isempty(a) && continue
    ax = Axis(
        fig4[1, i]; title = case_title(case), titlealign = :left, xticks = (1:nrow(a), cells_label.(a.n)),
        xlabel = "grid cells", ylabel = i == 1 ? "share of time saved [%]" : "", limits = (nothing, (0, 100))
    )
    xs = repeat(1:nrow(a); inner = 3); cats = repeat([:alg, :kern, :host]; outer = nrow(a))
    ys = vec(permutedims(hcat(a.alg_pct, a.kern_pct, a.host_pct)))
    barplot!(ax, xs, ys; stack = repeat(1:3; outer = nrow(a)), color = [CATCOL[c] for c in cats], gap = 0.25)
    text!(ax, 1:nrow(a), fill(101, nrow(a)); text = [@sprintf("%.1f×", s) for s in a.ref_ms ./ a.turbo_ms], align = (:center, :bottom), fontsize = 12)
    ylims!(ax, 0, 110)
end
Legend(fig4[2, 1:2], [PolyElement(color = CATCOL[c]) for c in (:alg, :kern, :host)], [CATLABEL[c] for c in (:alg, :kern, :host)]; orientation = :horizontal, framevisible = false)
isinteractive() && display(fig4)
##
# Figure 5: pass equivalents per phase group (device time / time of one scalar copy pass)
fig5 = Figure(size = (1000, 420), fontsize = 13)
for (i, case) in enumerate(("sphere", "biot"))
    ns_c = [n for n in sizes if haskey(runs, (case, n, "ref", "ph"))]
    isempty(ns_c) && continue
    n = maximum(ns_c)
    R = runs[(case, n, "ref", "ph")]; T = runs[(case, n, "turbo", "ph")]
    gs = [g for g in eachindex(GROUPS) if max(breakdown(R)[g], breakdown(T)[g]) > 0.02 * devall(R) / length(GROUPS)]
    ax = Axis(
        fig5[1, i]; title = "$(case_title(case)), $(grid_label(n))", titlealign = :left,
        xticks = (eachindex(gs), group_names[gs]), xticklabelrotation = π / 5, ylabel = i == 1 ? "device time per step [scalar-copy passes]" : ""
    )
    barplot!(
        ax, repeat(eachindex(gs); inner = 2), vec(permutedims(hcat(breakdown(R)[gs], breakdown(T)[gs]))) ./ T["tpass"];
        dodge = repeat([1, 2]; outer = length(gs)), color = repeat([colorant"#888888", colorant"#3b6fb6"]; outer = length(gs))
    )
end
Legend(fig5[1, 3], [PolyElement(color = colorant"#888888"), PolyElement(color = colorant"#3b6fb6")], ["reference", "TurboLily"]; framevisible = false)
isinteractive() && display(fig5)
##
# Figure 6: speedup vs size with what-if bars
fig6 = Figure(size = (1000, 400), fontsize = 13)
for (i, case) in enumerate(("sphere", "biot"))
    a = filter(r -> r.case == case, attr)
    isempty(a) && continue
    ax = Axis(
        fig6[1, i]; title = case_title(case), titlealign = :left, xscale = log10, xlabel = "grid cells",
        ylabel = i == 1 ? "speedup over reference" : "", xticks = (a.n .* (a.n .÷ 2) .^ 2, cells_label.(a.n))
    )
    c = a.n .* (a.n .÷ 2) .^ 2
    scatterlines!(ax, c, a.ref_ms ./ a.turbo_ms; label = "TurboLily", color = :black)
    scatterlines!(ax, c, a.speedup_alg_only; label = "only the algorithmic savings", color = CATCOL[:alg])
    scatterlines!(ax, c, a.ref_ms ./ (a.ref_ms .- a.kern .- a.host); label = "only the kernel and host savings", color = CATCOL[:kern])
    hlines!(ax, [1]; color = :gray, linestyle = :dash)
    i == 2 && Legend(fig6[2, 1:2], ax; orientation = :horizontal, framevisible = false)
end
isinteractive() && display(fig6)
##
# Figure 7: Biot-Savart update detail: time per call of vorticity and FMM
fig7 = Figure(size = (1000, 400), fontsize = 13)
for (i, n) in enumerate(filter(≥(128), sizes))
    k(v, impl = "turbo") = runs[("biot", n, impl, v)]
    all(haskey(runs, ("biot", n, "turbo", v)) for v in ("ph", "fullfmm", "fullvort")) || continue
    per(r, p) = dev(r, p) / max(calls(r, p), 1)
    labs = ["BSBC\nfirst", "BSBC\nupdate", "Turbo\nfirst", "Turbo full\nupdate", "Turbo\nupdate"]
    R = k("ph", "ref"); T = k("ph"); Tf = k("fullvort")
    vort = [per(R, "vort1"), per(R, "vortN"), per(T, "vort1"), per(Tf, "vortN"), per(T, "vortN")]
    fmm = [per(R, "fmm1"), per(R, "fmmN"), per(T, "fmm1"), per(Tf, "fmmN"), per(T, "fmmN")]
    ax = Axis(fig7[1, i]; title = grid_label(n), titlealign = :left, xticks = (1:5, labs), ylabel = i == 1 ? "device time per call [ms]" : "")
    barplot!(ax, repeat(1:5; inner = 2), vec(permutedims(hcat(vort, fmm))); dodge = repeat([1, 2]; outer = 5), color = repeat([group_colors[9], group_colors[10]]; outer = 5))
end
Legend(fig7[2, :], [PolyElement(color = group_colors[9]), PolyElement(color = group_colors[10])], ["vorticity", "FMM + projection"]; orientation = :horizontal, framevisible = false)
isinteractive() && display(fig7)
##
# Figure 8: momentum phase split (momentum_split.jl), in scalar-copy passes
TURBOCOL = [colorant"#08306b", colorant"#6baed6", colorant"#1b7a5a"]
fig8 = Figure(size = (1000, 380), fontsize = 13)
for (i, n) in enumerate((256, 512))
    f = joinpath(rundir, "momentum_split_$n.jld2")
    isfile(f) || (f = joinpath(dirname(rundir), "momentum_split_$n.jld2"))
    isfile(f) || (f = joinpath(@__DIR__, "data", "momentum_split_$n.jld2"))
    isfile(f) || continue
    m = load(f); rows = m["rows"]
    ax = Axis(
        fig8[1, i]; title = "momentum, predictor + corrector, $(grid_label(n))", titlealign = :left,
        xlabel = "device time per step [scalar-copy passes]"
    )
    for (k, impl) in enumerate(("ref", "turbo"))
        r = filter(x -> x.impl == impl, rows)
        x0 = 0.0
        for (j, row) in enumerate(eachrow(r))
            w = row.ms / m["tpass"]
            c = impl == "ref" ? Makie.wong_colors()[j] : TURBOCOL[j]
            barplot!(ax, [3 - k], [w]; offset = x0, direction = :x, color = c, strokewidth = 0.5, strokecolor = :white)
            w > 6 && text!(ax, x0 + w / 2, 3 - k; text = string(round(w; digits = 1)), align = (:center, :center), fontsize = 10, color = :white)
            x0 += w
        end
    end
    ax.yticks = ([2, 1], ["WaterLily", "TurboLily"])
end
refparts = ["u⁰ .= u, u .= 0", "zero r", "interior fluxes (stored Φ)", "boundary fluxes", "BDIM! (all faces)"]
turboparts = ["core kernel", "boundary slabs", "BDIM band lists"]
Legend(
    fig8[2, 1:2], [[PolyElement(color = Makie.wong_colors()[j]) for j in 1:5], [PolyElement(color = TURBOCOL[j]) for j in 1:3]],
    [refparts, turboparts], ["WaterLily", "TurboLily"]; orientation = :horizontal, framevisible = false, nbanks = 2
)
isinteractive() && display(fig8)
# Optional GH200 figure comparing :tiled (PTX + PDL), :generic (notiled), and whole-halfstep CUDA graphs (native vs ph)
if mode == "gh200"
    fig_tiled = Figure(size = (1020, 400), fontsize = 12)
    for (ci, (c, ttl)) in enumerate((("sphere", "Free-slip BCs (sphere)"), ("biot", "Biot-Savart BCs (sphere)")))
        ns = [n for n in sizes if haskey(runs, (c, n, "turbo", "notiled")) && haskey(runs, (c, n, "turbo", "native"))]
        isempty(ns) && continue
        ax = Axis(
            fig_tiled[1, ci]; title = ttl, titlealign = :left,
            xticks = (eachindex(ns), cells_label.(ns)), xlabel = "grid cells",
            ylabel = ci == 1 ? "speedup over :generic (notiled)" : ""
        )
        y_ph = [wall(runs[(c, n, "turbo", "notiled")]) / wall(runs[(c, n, "turbo", "ph")]) for n in ns]
        y_nat = [wall(runs[(c, n, "turbo", "notiled")]) / wall(runs[(c, n, "turbo", "native")]) for n in ns]
        xs = repeat(eachindex(ns); inner = 2)
        ys = vec(permutedims(hcat(y_ph, y_nat)))
        dodge = repeat([1, 2]; outer = length(ns))
        cols = repeat([colorant"#3b6fb6", colorant"#1b7a5a"]; outer = length(ns))
        barplot!(ax, xs, ys; dodge, color = cols, gap = 0.25)
        hlines!(ax, [1.0]; color = :gray50, linestyle = :dash, linewidth = 1.0)
        for (x, d, y) in zip(xs, dodge, ys)
            ox = x + (d == 1 ? -0.18 : 0.18)
            text!(ax, ox, y; text = @sprintf("%.2f×", y), align = (:center, :bottom), fontsize = 9)
        end
        ylims!(ax, 0, max(1.3, maximum(ys) * 1.18))
    end
    Legend(
        fig_tiled[2, 1:2],
        [PolyElement(color = colorant"#3b6fb6"), PolyElement(color = colorant"#1b7a5a")],
        [":tiled (per-phase NVTX, V-cycle/FMM graphs)", ":tiled native (with half-step & Biot 1-cycle outer graphs)"];
        orientation = :horizontal, framevisible = false
    )
    save(joinpath(figdir, "$(prefix)tiled_ablation.svg"), fig_tiled)
end
##
# save
for (name, f) in (("breakdown", fig1), ("shares", fig2), ("ledger", fig3), ("attribution", fig4), ("passes", fig5), ("whatif", fig6), ("biot_calls", fig7), ("momentum", fig8))
    save(joinpath(figdir, "$(prefix)$name.svg"), f)
end
jldsave(joinpath(rundir, "$(prefix)attribution.jld2"); summary, attr, abl, ledgers)
##
# CSV tables read by the Typst report
function writecsv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for r in rows
            println(io, join([x isa AbstractString ? "\"$x\"" : x isa AbstractFloat ? @sprintf("%.3f", x) : string(x) for x in r], ","))
        end
    end
    return path
end
writecsv(
    joinpath(tabdir, "$(prefix)summary.csv"),
    ["case", "n", "cells", "ref_ms", "turbo_ms", "speedup", "ref_idle", "turbo_idle", "ref_launch", "turbo_launch", "ref_kern", "turbo_kern", "ref_sync", "turbo_sync", "ref_native", "turbo_native"],
    [
        (
            r.case, r.n, r.cells, r.ref_ms, r.turbo_ms, r.speedup, r.ref_idle, r.turbo_idle, r.ref_launch, r.turbo_launch,
            r.ref_kern, r.turbo_kern, r.ref_dtoh, r.turbo_dtoh, r.ref_native, r.turbo_native,
        ) for r in eachrow(summary)
    ]
)
writecsv(
    joinpath(tabdir, "$(prefix)attribution.csv"),
    ["case", "n", "ref_ms", "turbo_ms", "saved", "alg", "alg_pct", "alg_refunits_pct", "kern", "kern_pct", "host", "host_pct"],
    [(r.case, r.n, r.ref_ms, r.turbo_ms, r.saved, r.alg, r.alg_pct, r.alg_refunits_pct, r.kern, r.kern_pct, r.host, r.host_pct) for r in eachrow(attr)]
)
writecsv(
    joinpath(tabdir, "$(prefix)ablations.csv"), ["case", "n", "variant", "wall", "dwall", "dwall_pct"],
    [(r.case, r.n, r.variant, r.wall, r.dwall, r.dwall_pct) for r in eachrow(abl)]
)
# ledger: one row per item, columns per (case, size)
lkeys = [(c, n) for c in ("sphere", "biot") for n in (256, 512) if haskey(ledgers, (c, n))]
isempty(lkeys) && (lkeys = [(c, n) for c in ("sphere", "biot") for n in sizes if haskey(ledgers, (c, n))])
items = unique(x[1] for k in lkeys for x in ledgers[k])
writecsv(
    joinpath(tabdir, "$(prefix)ledger.csv"), ["item", "category", ["$(c)_$n" for (c, n) in lkeys]...],
    [
        (
            it, string(first(x[2] for k in lkeys for x in ledgers[k] if x[1] == it)),
            [(v = [x[3] for x in ledgers[k] if x[1] == it]; isempty(v) ? NaN : sum(v)) for k in lkeys]...,
        ) for it in items
    ]
)
