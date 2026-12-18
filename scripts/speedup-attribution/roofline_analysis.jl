# Parse Nsight Compute Roofline and memory-hierarchy CSVs and compute per-kernel and
# step-aggregate FLOPs, DRAM/L2/L1 traffic, Arithmetic Intensity, bandwidth utilisation
# (% HBM3 peak and % empirical STREAM triad), and speedup decomposition.
#
#   julia --project=scripts/analysis scripts/speedup-attribution/roofline_analysis.jl [RESDIR] [FIGDIR] [TABDIR]
using DataFrames, CairoMakie, Statistics, Printf
include(joinpath(@__DIR__, "..", "common.jl"))

function parse_csv_line(line::AbstractString)
    fields = String[]
    buf = IOBuffer()
    inq = false
    i = firstindex(line)
    while i <= lastindex(line)
        c = line[i]
        if inq
            if c == '"'
                ni = nextind(line, i)
                if ni <= lastindex(line) && line[ni] == '"'
                    write(buf, '"')
                    i = nextind(line, ni)
                    continue
                else
                    inq = false
                end
            else
                write(buf, c)
            end
        else
            if c == '"'
                inq = true
            elseif c == ','
                push!(fields, String(take!(buf)))
            else
                write(buf, c)
            end
        end
        i = nextind(line, i)
    end
    push!(fields, String(take!(buf)))
    return fields
end

function writecsv_df(path, df::DataFrame)
    open(path, "w") do io
        println(io, join(names(df), ","))
        for r in eachrow(df)
            vals = map(names(df)) do nm
                v = r[nm]
                v isa AbstractString ? "\"" * replace(v, "\"" => "\"\"") * "\"" :
                v isa AbstractFloat ? (isnan(v) ? "NaN" : @sprintf("%.4f", v)) : string(v)
            end
            println(io, join(vals, ","))
        end
    end
end

resdir = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "data", "roofline")
figdir = length(ARGS) >= 2 ? ARGS[2] : default_figdir(joinpath("figures", "v1"))
tabdir = length(ARGS) >= 3 ? ARGS[3] : default_datadir("speedup-attribution")
mkpath(figdir); mkpath(tabdir)

## Parse empirical streaming bandwidth (correcting ms/GB vs TB formatting if needed)
function parse_stream_bw(path)
    lines = readlines(path)
    triad_tbs = NaN
    copy_tbs = NaN
    for l in lines
        m = match(r"\(([\d.]+)\s*TB/s\)", l)
        m === nothing && continue
        v = parse(Float64, m.captures[1])
        v > 100 && (v /= 1000.0) # handle GB/s accidentally labeled TB/s
        startswith(l, "STREAM triad") && (triad_tbs = v)
        startswith(l, "copyto!") && (copy_tbs = v)
    end
    return (; triad_tbs, copy_tbs)
end

function parse_unprofiled(logpath)
    txt = read(logpath, String)
    m = match(r"ROOFLINE_REF\s+tag=\S+\s+ms_step=([\d.]+)\s+mean_vcyc=([\d.]+)\s+cells=(\d+)", txt)
    m === nothing && return (; ms_step = NaN, mean_vcyc = NaN, cells = 33_554_432)
    return (; ms_step = parse(Float64, m.captures[1]), mean_vcyc = parse(Float64, m.captures[2]), cells = parse(Int, m.captures[3]))
end

function parse_unit_scale(u::AbstractString)
    s = strip(u)
    (isempty(s) || s in ("inst", "inst/cycle", "%", "register/thread")) && return 1.0
    s == "ns" && return 1.0e-9
    s == "us" && return 1.0e-6
    s == "ms" && return 1.0e-3
    s == "s" && return 1.0
    any(p -> startswith(s, p), ("Khz", "Kbyte", "Kinst")) && return 1.0e3
    any(p -> startswith(s, p), ("Mhz", "Mbyte", "Minst")) && return 1.0e6
    any(p -> startswith(s, p), ("Ghz", "Gbyte", "Ginst")) && return 1.0e9
    any(p -> startswith(s, p), ("Thz", "Tbyte", "Tinst")) && return 1.0e12
    any(p -> startswith(s, p), ("byte/s", "byte/cycle", "hz", "cycle")) && return 1.0
    return 1.0
end

function short_kname(raw::AbstractString, grid::AbstractString = "")
    if startswith(raw, "gpu___kern_")
        occursin("quick,", raw) && return "WL conv_diff! (flux)"
        if occursin("CartesianIndices<3", raw)
            occursin(", Int64, Int64,", raw) && return "WL conv_diff! (accum)"
            if occursin(", Float32, Int64, CartesianIndices<3>", raw)
                return grid == "(8, 256, 128)" ? "WL GaussSeidelRB! (L1)" : "WL GaussSeidelRB! (coarse)"
            end
            occursin(", Float32, Float32, Float32, CartesianIndices<3>", raw) && return "WL Jacobi!/incr! (L1)"
            occursin(", Float32, Float32, CartesianIndices<3>", raw) && return "WL resid!/source"
            return grid == "(8, 256, 256)" ? "WL scalar L1 op" : "WL coarse/BC op"
        elseif occursin("CartesianIndices<4", raw)
            occursin("Float32, Float32, Float32, Int64", raw) && return "WL BDIM!"
            occursin("CartesianIndices<4, Tuple<OneTo", raw) && return "WL BC!"
            return "WL proj!/vel op"
        elseif occursin("CartesianIndices<1", raw)
            occursin("SubArray<Tuple<Int64, CartesianIndex<4>", raw) && return "BSBC fmmBC! (near/tree)"
            occursin("Tuple<Int64, CartesianIndex<4>>", raw) && return "BSBC fmmBC! (FMM)"
            return "BSBC list op"
        end
        return "WL KA kernel"
    elseif startswith(raw, "gpu_broadcast_kernel")
        return "WL scale/broadcast"
    elseif startswith(raw, "gpu_mapreduce")
        return "WL mapreduce"
    elseif startswith(raw, "gpu_any_kernel")
        return "WL any/reduce"
    end
    s = replace(raw, r"\(.*$" => "")
    m = match(r"([A-Za-z0-9_!]+)$", strip(s))
    name = m === nothing ? s : m.captures[1]
    name = replace(name, r"^_+" => "")
    return replace(name, r"_+$" => "")
end

function load_ncu_csv(csvpath)
    lines = readlines(csvpath)
    h = parse_csv_line(lines[1])
    u = parse_csv_line(lines[2])
    colidx = Dict(nm => i for (i, nm) in enumerate(h))
    units = Dict(h[i] => u[i] for i in eachindex(h))
    function getcol(flds, nm)
        i = get(colidx, nm, 0)
        i == 0 && return 0.0
        s = replace(strip(flds[i]), "," => "")
        isempty(s) && return 0.0
        p = tryparse(Float64, s)
        p === nothing && return 0.0
        return p * parse_unit_scale(get(units, nm, ""))
    end
    getstr(flds, nm) = (i = get(colidx, nm, 0); i == 0 ? "" : flds[i])

    rows = DataFrame(
        kernel = String[], block = String[], dur_s = Float64[],
        dram_Bps = Float64[], dram_peak_Bps = Float64[], dram_pct = Float64[],
        l2_Bps = Float64[], l1_Bps = Float64[],
        l2_hit = Float64[], l1_hit = Float64[],
        fp32_flops = Float64[], fp16_flops = Float64[], fp64_flops = Float64[],
        fp32_peak_flops = Float64[],
        sm_pct = Float64[], iss_pct = Float64[], occ_pct = Float64[], regs = Float64[],
    )
    for line in @view(lines[3:end])
        isempty(strip(line)) && continue
        flds = parse_csv_line(line)
        dur = getcol(flds, "gpu__time_duration.sum") # seconds
        dur > 0 || continue
        kname = short_kname(getstr(flds, "Kernel Name"), getstr(flds, "Grid Size"))
        blk = getstr(flds, "Block Size")
        sm_freq = getcol(flds, "sm__cycles_elapsed.avg.per_second")
        smsp_freq = getcol(flds, "smsp__cycles_elapsed.avg.per_second")
        dram_freq = getcol(flds, "dram__cycles_elapsed.avg.per_second")
        dram_bps = getcol(flds, "dram__bytes.sum.per_second")
        dram_peak = getcol(flds, "dram__bytes.sum.peak_sustained") * dram_freq
        l2_bps = getcol(flds, "derived__lts__lts2xbar_bytes.sum.per_second")
        l1_bps = max(
            getcol(flds, "derived__l1tex__lsu_writeback_bytes_mem_lgds.sum.per_second"),
            getcol(flds, "derived__l1tex__lsu_writeback_bytes_mem_lg.sum.per_second")
        )
        fadd = getcol(flds, "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum.per_cycle_elapsed")
        fmul = getcol(flds, "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum.per_cycle_elapsed")
        ffma2 = getcol(flds, "derived__smsp__sass_thread_inst_executed_op_ffma_pred_on_x2")
        if ffma2 == 0.0
            ffma2 = 2.0 * getcol(flds, "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.per_cycle_elapsed")
        end
        fp32_rate = (fadd + fmul + ffma2) * smsp_freq

        hadd2 = getcol(flds, "derived__smsp__sass_thread_inst_executed_op_hadd_pred_on_x2")
        hmul2 = getcol(flds, "derived__smsp__sass_thread_inst_executed_op_hmul_pred_on_x2")
        hfma4 = getcol(flds, "derived__smsp__sass_thread_inst_executed_op_hfma_pred_on_x4")
        fp16_rate = (hadd2 + hmul2 + hfma4) * smsp_freq

        dadd = getcol(flds, "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum.per_cycle_elapsed")
        dmul = getcol(flds, "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum.per_cycle_elapsed")
        dfma2 = getcol(flds, "derived__smsp__sass_thread_inst_executed_op_dfma_pred_on_x2")
        fp64_rate = (dadd + dmul + dfma2) * smsp_freq

        fp32_peak = getcol(flds, "derived__sm__sass_thread_inst_executed_op_ffma_pred_on_x2") * sm_freq

        push!(
            rows, (
                kname, blk, dur,
                dram_bps, dram_peak, getcol(flds, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
                l2_bps, l1_bps,
                getcol(flds, "lts__t_sector_hit_rate.pct"), getcol(flds, "l1tex__t_sector_hit_rate.pct"),
                fp32_rate * dur, fp16_rate * dur, fp64_rate * dur, fp32_peak,
                getcol(flds, "sm__throughput.avg.pct_of_peak_sustained_elapsed"),
                getcol(flds, "sm__issue_active.avg.pct_of_peak_sustained_elapsed"),
                getcol(flds, "sm__warps_active.avg.pct_of_peak_sustained_active"),
                getcol(flds, "launch__registers_per_thread"),
            )
        )
    end
    return rows
end

bw = parse_stream_bw(joinpath(resdir, "stream_bw.txt"))
@info "GH200 empirical STREAM" bw

configs = [
    ("sphere", "ref", "WaterLily 1.12", "sphere_ref_auto"),
    ("sphere", "generic", "TurboLily (:generic)", "sphere_turbo_generic"),
    ("sphere", "tiled", "TurboLily (:tiled)", "sphere_turbo_tiled"),
    ("biot", "ref", "BiotSavartBCs 1.2", "biot_ref_auto"),
    ("biot", "generic", "TurboLily (:generic)", "biot_turbo_generic"),
    ("biot", "tiled", "TurboLily (:tiled)", "biot_turbo_tiled"),
]

summary = DataFrame(
    case = String[], impl = String[], label = String[], tag = String[],
    cells = Int[], unprof_ms = Float64[], ncu_ms = Float64[], launches = Int[],
    dram_GB = Float64[], l2_GB = Float64[], l1_GB = Float64[],
    bytes_per_cell = Float64[], l2_bytes_per_cell = Float64[],
    gflop_total = Float64[], gflop_fp32 = Float64[], gflop_fp16 = Float64[], gflop_fp64 = Float64[],
    flop_per_cell = Float64[], ai_dram = Float64[], ai_l2 = Float64[],
    tflops = Float64[], dram_TBps = Float64[], pct_hw_peak = Float64[], pct_stream = Float64[],
    l2_hit_pct = Float64[], sm_pct = Float64[],
    hw_dram_peak_TBps = Float64[], hw_fp32_peak_TFLOPs = Float64[],
)

kern_rows = DataFrame(
    case = String[], impl = String[], label = String[],
    kernel = String[], block = String[], calls = Int[], ms = Float64[], share_pct = Float64[],
    dram_GB = Float64[], l2_GB = Float64[], gflops = Float64[],
    ai_dram = Float64[], ai_l2 = Float64[], tflops = Float64[],
    dram_TBps = Float64[], pct_stream = Float64[], pct_hw_peak = Float64[],
    l2_hit_pct = Float64[], sm_pct = Float64[], iss_pct = Float64[], occ_pct = Float64[], regs = Float64[],
)

for (case, impl, label, tag) in configs
    csvp = joinpath(resdir, "ncu_$(tag)_raw.csv")
    logp = joinpath(resdir, "ncu_$(tag).log")
    isfile(csvp) || (@warn "Missing $csvp"; continue)
    raw = load_ncu_csv(csvp)
    u = parse_unprofiled(logp)

    tot_s = sum(raw.dur_s)
    tot_dram_B = sum(raw.dram_Bps .* raw.dur_s)
    tot_l2_B = sum(raw.l2_Bps .* raw.dur_s)
    tot_l1_B = sum(raw.l1_Bps .* raw.dur_s)
    tot_fp32 = sum(raw.fp32_flops)
    tot_fp16 = sum(raw.fp16_flops)
    tot_fp64 = sum(raw.fp64_flops)
    tot_flops = tot_fp32 + tot_fp16 + tot_fp64
    dram_tbps = tot_dram_B / tot_s / 1e12
    hw_peak_tbps = maximum(raw.dram_peak_Bps) / 1e12
    hw_fp32_peak = maximum(raw.fp32_peak_flops) / 1e12
    w_dram_pct = sum(raw.dram_pct .* raw.dur_s) / tot_s
    w_l2_hit = sum(raw.l2_hit .* raw.dur_s) / tot_s
    w_sm_pct = sum(raw.sm_pct .* raw.dur_s) / tot_s

    push!(
        summary, (
            case, impl, label, tag, u.cells, u.ms_step, 1e3 * tot_s, nrow(raw),
            tot_dram_B / 1e9, tot_l2_B / 1e9, tot_l1_B / 1e9,
            tot_dram_B / u.cells, tot_l2_B / u.cells,
            tot_flops / 1e9, tot_fp32 / 1e9, tot_fp16 / 1e9, tot_fp64 / 1e9,
            tot_flops / u.cells, tot_flops / tot_dram_B, tot_flops / max(tot_l2_B, 1.0),
            tot_flops / tot_s / 1e12, dram_tbps, w_dram_pct, 100 * dram_tbps / bw.triad_tbs,
            w_l2_hit, w_sm_pct, hw_peak_tbps, hw_fp32_peak,
        )
    )

    # Aggregate per (kernel, block) -> collapse 2D/3D directional launches for cleaner KA summary
    raw.dram_B = raw.dram_Bps .* raw.dur_s
    raw.l2_B = raw.l2_Bps .* raw.dur_s
    raw.tot_flops = raw.fp32_flops .+ raw.fp16_flops .+ raw.fp64_flops
    agg = combine(
        groupby(raw, [:kernel]),
        :block => first => :block,
        nrow => :calls,
        :dur_s => sum => :dur_s,
        :dram_B => sum => :dram_B,
        :l2_B => sum => :l2_B,
        :tot_flops => sum => :flops,
        [:l2_hit, :dur_s] => ((h, t) -> sum(h .* t) / sum(t)) => :l2_hit,
        [:sm_pct, :dur_s] => ((s, t) -> sum(s .* t) / sum(t)) => :sm_pct,
        [:iss_pct, :dur_s] => ((s, t) -> sum(s .* t) / sum(t)) => :iss_pct,
        [:occ_pct, :dur_s] => ((o, t) -> sum(o .* t) / sum(t)) => :occ_pct,
        :regs => maximum => :regs,
    )
    sort!(agg, :dur_s; rev = true)
    for r in eachrow(agg)
        tbps = r.dram_B / r.dur_s / 1e12
        push!(
            kern_rows, (
                case, impl, label, r.kernel, r.block, r.calls, 1e3 * r.dur_s, 100 * r.dur_s / tot_s,
                r.dram_B / 1e9, r.l2_B / 1e9, r.flops / 1e9,
                r.flops / max(r.dram_B, 1.0), r.flops / max(r.l2_B, 1.0), r.flops / r.dur_s / 1e12,
                tbps, 100 * tbps / bw.triad_tbs, 100 * tbps / hw_peak_tbps,
                r.l2_hit, r.sm_pct, r.iss_pct, r.occ_pct, r.regs,
            )
        )
    end
end

## Add speedup factorization relative to ref (`t_dev_ref/t_dev = traffic_ratio * bw_ratio`)
summary.traffic_vs_ref = ones(nrow(summary))
summary.bw_vs_ref = ones(nrow(summary))
summary.ncu_speedup = ones(nrow(summary))
summary.ai_vs_ref = ones(nrow(summary))
for case in ("sphere", "biot")
    ref_rows = filter(r -> r.case == case && r.impl == "ref", summary)
    nrow(ref_rows) == 1 || continue
    ref = ref_rows[1, :]
    for i in findall(summary.case .== case)
        summary.traffic_vs_ref[i] = ref.dram_GB / summary.dram_GB[i]
        summary.bw_vs_ref[i] = summary.dram_TBps[i] / ref.dram_TBps
        summary.ncu_speedup[i] = ref.ncu_ms / summary.ncu_ms[i]
        summary.ai_vs_ref[i] = summary.ai_dram[i] / ref.ai_dram
        @assert isapprox(summary.ncu_speedup[i], summary.traffic_vs_ref[i] * summary.bw_vs_ref[i]; rtol = 1.0e-6)
    end
end

show(stdout, MIME"text/plain"(), summary[:, [:case, :impl, :unprof_ms, :ncu_ms, :bytes_per_cell, :flop_per_cell, :ai_dram, :dram_TBps, :pct_stream, :l2_hit_pct, :traffic_vs_ref, :bw_vs_ref]]; allcols = true)
println()

writecsv_df(joinpath(tabdir, "gh200_roofline_summary.csv"), summary)
writecsv_df(joinpath(tabdir, "gh200_roofline_kernels.csv"), kern_rows)

## Figures (following makie-core skill)
set_theme!(theme_light(); fontsize = 12)
IMP_COL = Dict("ref" => colorant"#7f8c8d", "generic" => colorant"#3b6fb6", "tiled" => colorant"#1b7a5a")
IMP_LAB = Dict("ref" => "Reference", "generic" => "TurboLily (:generic)", "tiled" => "TurboLily (:tiled)")

function build_roofline_panel!(ax, summary_df, kernels_df, bw_triad, case_name, title_str)
    hw_peak_tbps = maximum(summary_df.hw_dram_peak_TBps)
    hw_fp32_peak = maximum(summary_df.hw_fp32_peak_TFLOPs)
    ais = 10.0 .^ range(-2.0, 2.2; length = 200)
    roof_hw = min.(hw_fp32_peak, hw_peak_tbps .* ais)
    roof_stream = min.(hw_fp32_peak, bw_triad .* ais)
    lines!(ax, ais, roof_hw; color = :black, linewidth = 1.5, linestyle = :solid)
    lines!(ax, ais, roof_stream; color = :black, linewidth = 1.2, linestyle = :dash)
    ridge = hw_fp32_peak / hw_peak_tbps
    vlines!(ax, [ridge]; color = :gray70, linestyle = :dot, linewidth = 1.0)
    text!(ax, ridge * 1.08, 0.25; text = @sprintf("ridge %.1f", ridge), fontsize = 9, color = :gray40)

    for impl in ("ref", "generic", "tiled")
        sub = filter(r -> r.case == case_name && r.impl == impl, kernels_df)
        isempty(sub) && continue
        # Plot kernels >= 2.5% of step device time
        top = filter(r -> r.share_pct >= 2.5 && r.ai_dram > 0 && r.tflops > 0, sub)
        scatter!(
            ax, top.ai_dram, top.tflops;
            markersize = 7 .+ 0.55 .* top.share_pct, color = (IMP_COL[impl], 0.72),
            strokewidth = 1.0, strokecolor = IMP_COL[impl]
        )
        # Whole-step aggregate star/diamond marker
        sr = filter(r -> r.case == case_name && r.impl == impl, summary_df)
        if nrow(sr) == 1
            scatter!(
                ax, [sr.ai_dram[1]], [sr.tflops[1]];
                marker = :diamond, markersize = 13, color = IMP_COL[impl],
                strokecolor = :black, strokewidth = 1.2
            )
        end
    end
    # Annotate key kernels for tiled, generic, and ref
    for (impl, nm_sub, dx, dy) in (
        ("tiled", "k_momc_tiled", 1.10, 1.15),
        ("tiled", "k_vgs_sp", 1.05, 0.72),
        ("tiled", "k_interact", 0.65, 1.25),
        ("generic", "k_momc", 0.62, 1.22),
        ("ref", "WL conv_diff! (flux)", 0.55, 0.70),
        ("ref", "WL GaussSeidelRB! (L1)", 1.08, 0.72),
        ("ref", "BSBC fmmBC! (FMM)", 1.08, 1.15),
    )
        m = filter(r -> r.case == case_name && r.impl == impl && occursin(nm_sub, r.kernel), kernels_df)
        nrow(m) >= 1 || continue
        r0 = m[1, :]
        text!(ax, r0.ai_dram * dx, r0.tflops * dy; text = replace(r0.kernel, "k_" => ""), fontsize = 9, color = IMP_COL[impl])
    end
    ax.title = title_str
    ax.titlealign = :left
    ax.xscale = log10
    ax.yscale = log10
    ax.xlabel = "DRAM arithmetic intensity [FLOP/byte]"
    xlims!(ax, 0.03, 80.0)
    ylims!(ax, 0.08, 120.0)
    return ax
end

fig_roof = Figure(size = (1060, 440), fontsize = 12)
ax1 = Axis(fig_roof[1, 1]; ylabel = "Performance [TFLOP/s]")
ax2 = Axis(fig_roof[1, 2])
build_roofline_panel!(ax1, summary, kern_rows, bw.triad_tbs, "sphere", "Sphere Re=3700 · Free-slip BCs")
build_roofline_panel!(ax2, summary, kern_rows, bw.triad_tbs, "biot", "Sphere Re=3700 · Biot-Savart BCs")
entries = [
    [MarkerElement(color = IMP_COL[k], marker = :circle, markersize = 11) for k in ("ref", "generic", "tiled")]...,
    MarkerElement(color = :white, marker = :diamond, markersize = 11, strokecolor = :black, strokewidth = 1.2),
    LineElement(color = :black, linestyle = :solid, linewidth = 1.5),
    LineElement(color = :black, linestyle = :dash, linewidth = 1.2),
]
labels = [
    IMP_LAB["ref"], IMP_LAB["generic"], IMP_LAB["tiled"],
    "Step aggregate", @sprintf("HBM3 peak (%.2f TB/s)", maximum(summary.hw_dram_peak_TBps)),
    @sprintf("STREAM triad (%.2f TB/s)", bw.triad_tbs),
]
Legend(fig_roof[2, 1:2], entries, labels; orientation = :horizontal, nbanks = 2, framevisible = false)
save(joinpath(figdir, "gh200_roofline.svg"), fig_roof)

## Figure: Traffic per cell & achieved DRAM BW
fig_bw = Figure(size = (1060, 420), fontsize = 12)
ax_tr = Axis(fig_bw[1, 1]; ylabel = "DRAM traffic per cell [bytes/step]", title = "External DRAM traffic per step", titlealign = :left)
ax_bw = Axis(fig_bw[1, 2]; ylabel = "Achieved DRAM bandwidth [TB/s]", title = "Sustained step DRAM bandwidth", titlealign = :left)
ax_ai = Axis(fig_bw[1, 3]; ylabel = "Arithmetic intensity [FLOP/byte]", title = "Whole-step DRAM AI", titlealign = :left)

cases_order = ["sphere", "biot"]
impls_order = ["ref", "generic", "tiled"]
for (ax, col, extra_h) in (
    (ax_tr, :bytes_per_cell, nothing),
    (ax_bw, :dram_TBps, bw.triad_tbs),
    (ax_ai, :ai_dram, nothing),
)
    xs = Int[]; ys = Float64[]; dodges = Int[]; cols = Any[]
    for (ci, c) in enumerate(cases_order), (ii, imp) in enumerate(impls_order)
        r = filter(x -> x.case == c && x.impl == imp, summary)
        nrow(r) == 1 || continue
        push!(xs, ci); push!(ys, r[1, col]); push!(dodges, ii); push!(cols, IMP_COL[imp])
    end
    barplot!(ax, xs, ys; dodge = dodges, color = cols, gap = 0.25)
    for (x, d, y) in zip(xs, dodges, ys)
        ox = x + (d - 2) * 0.26
        text!(ax, ox, y; text = @sprintf("%.2f", y), align = (:center, :bottom), fontsize = 9)
    end
    ax.xticks = (1:2, ["Free-slip BCs", "Biot-Savart BCs"])
    extra_h !== nothing && hlines!(ax, [extra_h]; color = :black, linestyle = :dash, linewidth = 1.2)
    extra_h !== nothing && hlines!(ax, [maximum(summary.hw_dram_peak_TBps)]; color = :black, linestyle = :solid, linewidth = 1.2)
    ylims!(ax, 0, maximum(ys) * 1.18)
end
Legend(
    fig_bw[2, 1:3],
    [PolyElement(color = IMP_COL[k]) for k in impls_order],
    [IMP_LAB[k] for k in impls_order];
    orientation = :horizontal, framevisible = false
)
save(joinpath(figdir, "gh200_bw_traffic.svg"), fig_bw)
@info "Saved gh200_roofline.svg and gh200_bw_traffic.svg"
