# Instrumented time steps for WaterLily 1.12.0, BiotSavartBCs 1.2.0 and TurboLily a6895d2.
# Each function repeats the calls of the package's own step, in the same order, with an
# NVTX range around each solver phase. TurboLily also exposes switches that turn off single
# optimizations (ablations). Included by bench.jl.
using CUDA, NVTX, KernelAbstractions, StaticArrays
using WaterLily, BiotSavartBCs, TurboLily
using WaterLily: Flow, MultiLevelPoisson, @loop, @inside, inside, inside_u,
    project_source, ∂, mult, BDIM!, BC!, exitBC!, perBC!, CFL, L₁, L₁L∞, Vcycle!, smooth!, l1n_tol, update!,
    conv_diff!, accelerate!
using BiotSavartBCs: BiotSavartPoisson, BCTuple, fill_ω!, fmmBC!, body_ω!, _biotBC!, fix_resid!, pflowBC!
const TL = TurboLily

# ---------------------------------------------------------------- switches
# TurboLily ablations. Each `true` is the shipped behaviour.
const USE_GRAPHS = Ref(true)   # 2.3: replay each V-cycle / FMM / pflow sequence as a cached CUDA graph
const INCR_FMM = Ref(true)     # 1.3: FMM on changed boxes only after the first Biot update of a projection
const INCR_VORT = Ref(true)    # 1.2: recompute ω only in the body box (false implies full FMM)

# graphed! and graphed_seq! with USE_GRAPHS[] == false run the launches directly
@eval TL function graphed!(f::F, p::TPoisson, key) where {F}
    if !$(USE_GRAPHS)[]
        f()
        return nothing
    end
    k = (key, objectid(p.levels[1].r), key[4] ? UInt(0) : objectid(p.levels[1].x))
    if haskey(p.graphs, k)
        ex = p.graphs[k]
        if ex === nothing
            f()
        else
            CUDA.launch(ex); swap_levels!(p)
        end
    elseif k in p.seen
        ex = capture_graph(f, p)
        p.graphs[k] = ex
        ex === nothing ? f() : CUDA.launch(ex)
    else
        push!(p.seen, k); f()
    end
    return nothing
end

@eval TL function graphed_seq!(f::F, graphs, seen, key) where {F}
    if !$(USE_GRAPHS)[]
        f()
        return nothing
    end
    if haskey(graphs, key)
        ex = graphs[key]
        ex === nothing ? f() : CUDA.launch(ex)
    elseif key in seen
        ex = capture_stream_graph(f)
        graphs[key] = ex
        ex === nothing ? f() : CUDA.launch(ex)
    else
        if length(graphs) >= 64
            empty!(graphs); empty!(seen)
        end
        push!(seen, key); f()
    end
    return nothing
end

"2.2 ablation: clear the regular-cell flags, so every cell takes the general stencil."
function clear_reg!(pois)
    p = pois isa TL.TBiotPoisson ? pois.pois : pois
    for lv in p.levels
        fill!(lv.op.reg, 0x00)
    end
    fill!(p.regb, 0x00); fill!(p.regr, 0x00)
    return pois
end

# ---------------------------------------------------------------- step dispatch
"One time step with NVTX phase ranges (WaterLily.sim_step! semantics, no udf)."
function phase_step!(sim; remeasure = false)
    a, b = sim.flow, sim.pois
    if remeasure
        NVTX.@range "measure" WaterLily.measure!(a, sim.body; t = sum(a.Δt), ϵ = sim.ϵ)
        NVTX.@range "pois_update" update!(b)
    end
    return mom_step_ph!(a, b)
end

# ---------------------------------------------------------------- WaterLily 1.12.0
function mom_step_ph!(a::Flow, b)
    NVTX.@range "momentum" begin
        a.u⁰ .= a.u; fill!(a.u, 0)
    end
    t₁ = sum(a.Δt); t₀ = t₁ - a.Δt[end]
    NVTX.@range "momentum" begin
        conv_diff!(a.f, a.u⁰, a.σ, a.λ; ν = a.ν, perdir = a.perdir)
        accelerate!(a.f, t₀, a.g, a.uBC)
        BDIM!(a)
    end
    project_ph!(a, b, 1, t₁)
    NVTX.@range "momentum" begin
        conv_diff!(a.f, a.u, a.σ, a.λ; ν = a.ν, perdir = a.perdir)
        accelerate!(a.f, t₁, a.g, a.uBC)
        BDIM!(a, 2)
    end
    project_ph!(a, b, 2, t₁)
    NVTX.@range "cfl" push!(a.Δt, CFL(a))
    return nothing
end

function project_ph!(a::Flow, b::MultiLevelPoisson, w::Int, t)
    NVTX.@range "bc" begin
        BC!(a.u, a.uBC, a.exitBC, a.perdir, t)
        w == 1 && a.exitBC && exitBC!(a.u, a.u⁰, a.Δt[end])
    end
    dt = a.Δt[end] / w
    NVTX.@range "scale" b.x .*= dt
    NVTX.@range "src" begin
        @inside b.z[I] = project_source(I, a.u, a.V, b.L)
    end
    solver_ph!(b)
    NVTX.@range "correct" for i in 1:ndims(a.p)
        @loop a.u[I, i] -= b.L[I, i] * ∂(i, I, b.x) over I ∈ inside(b.x)
    end
    NVTX.@range "scale" b.x ./= dt
    NVTX.@range "bc" BC!(a.u, a.uBC, a.exitBC, a.perdir, t)
    return nothing
end

# WaterLily.residual! split into the residual pass and the global correction
function residual_ph!(p)
    NVTX.@range "mg_resid" begin
        perBC!(p.x, p.perdir)
        @inside p.r[I] = ifelse(p.iD[I] == 0, 0, p.z[I] - mult(I, p.L, p.D, p.x))
    end
    NVTX.@range "mg_resid_fix" begin
        s = sum(p.r) / count(!iszero, p.iD)
        abs(s) <= 2eps(eltype(s)) && return
        @inside p.r[I] = ifelse(p.iD[I] == 0, 0, p.r[I] - s)
    end
    return nothing
end

function solver_ph!(ml::MultiLevelPoisson{T}; tol = 2.0e-3, itmx = 32) where {T}
    p = ml.levels[1]
    r₁tol = l1n_tol(p, tol); r∞tol = tol
    residual_ph!(p)
    r₁, r∞ = NVTX.@range "mg_norm" L₁L∞(p)
    ω = T(1)
    nᵖ = 0
    while nᵖ < itmx
        NVTX.@range "mg_cycle" begin
            Vcycle!(ml; ω)
            smooth!(p; ω)
        end
        rnew, r∞ = NVTX.@range "mg_norm" L₁L∞(p)
        nᵖ += 1
        if rnew ≥ r₁
            ω = max(0.2, 0.9ω) |> T
        elseif rnew < r₁
            ω = min(1.0, 1.02ω) |> T
        end
        r₁ = rnew
        (r₁ < r₁tol && r∞ < r∞tol) && break
    end
    NVTX.@range "mg_cycle" perBC!(p.x, p.perdir)
    push!(ml.n, nᵖ)
    return nothing
end

# ---------------------------------------------------------------- BiotSavartBCs 1.2.0
# BiotSavartBCs.biotBC! (fmm = true) split into the FMM, the boundary update and the flux fix
function biotBC_ph!(b::BiotSavartPoisson, a, U, s; kw...)
    r = b.ml.levels[1].r; u = a.u; ω1 = b.ω[1]
    NVTX.@range "fmm$s" fmmBC!(b.ω, b.tar, b.ftar, a.perdir, b.sym; own = b.own, kw...)
    NVTX.@range "biot_bc$s" (@loop _biotBC!(r, u, U, ω1, Ii) over Ii ∈ b.tar[1])
    NVTX.@range "biot_fix" fix_resid!(r, u, b.tar[1])
    return nothing
end

function project_ph!(a::Flow{N}, b::BiotSavartPoisson, w::Int, t, tol = 2.0e-3, itmx = 32) where {N}
    b.fmm || error("phases.jl: only fmm=true is instrumented")
    dt = a.Δt[end] / w
    NVTX.@range "scale" a.p .*= dt
    U, top = BCTuple(a.uBC, t, N), b.ml.levels[1]
    NVTX.@range "bc" perBC!(a.u, a.perdir)
    NVTX.@range "vort1" begin
        fill_ω!(b.ω, a.u, a.perdir); body_ω!(b, a)
    end
    NVTX.@range "src" begin
        @inside top.r[I] = ifelse(top.iD[I] == 0, zero(eltype(top.r)), project_source(I, a.u, a.V, top.L) - mult(I, top.L, top.D, a.p))
    end
    biotBC_ph!(b, a, U, "1")
    r₁tol = l1n_tol(top, tol)
    r₁ = NVTX.@range "mg_norm" L₁(top)
    nᵖ, nᵇ = 0, 0
    while nᵖ < itmx
        rtol = max(r₁tol, 0.1r₁)
        while nᵖ < itmx
            NVTX.@range "mg_cycle" begin
                Vcycle!(b.ml); smooth!(top)
            end
            nᵖ += 1
            (NVTX.@range "mg_norm" L₁(top)) < rtol && break
        end
        NVTX.@range "vortN" body_ω!(b, a)
        biotBC_ph!(b, a, U, "N"; idx = b.idx[])
        r₁, r∞ = NVTX.@range "biot_norm" L₁L∞(top)
        nᵇ += 1
        r₁ < r₁tol && r∞ < tol && break
    end
    push!(b.ml.n, nᵖ)
    NVTX.@range "correct" (@loop a.u[Ii] -= a.μ₀[Ii] * ∂(last(Ii), Base.front(Ii), a.p) over Ii ∈ BiotSavartBCs.inside_u(a.u))
    NVTX.@range "pflow" begin
        pflowBC!(a.u); perBC!(a.u, a.perdir)
    end
    NVTX.@range "scale" a.p ./= dt
    return nothing
end

# ---------------------------------------------------------------- TurboLily a6895d2
const _OMEGA1_BUF = Dict{UInt, Any}()
get_ω1_buf(b, f) = get!(() -> similar(f), _OMEGA1_BUF, objectid(b))

function k_gather_uv1!(n, tar, uv1, ω1)
    k = TL.tid1(); k <= n || return
    li = @inbounds tar[k]
    @inbounds uv1[k] = ω1[li]
    return nothing
end

# full ω of u - Δt·L∇p on every level (INCR_VORT[] == false)
function full_vorticity!(b::TL.TBiotPoisson{T, S, V, D}, ω1, u, p, dt) where {T, S, V, D}
    g = b.g
    U = TL.UC(u, p, b.levels[1].op, dt)
    TL.fill_ω!(b, ω1, U)
    src = (ω1, b.ω...)
    for l in 3:length(g)
        TL.launch(TL.k_vrestrict!, TL.inside_lo(g[l]), TL.inside_hi(g[l]), src[l], g[l], src[l - 1], g[l - 1])
    end
    return nothing
end

function mom_step_ph!(a::TL.TFlow{D, T}, b::TL.TPoisson; tol = 2.0e-3, itmx = 32) where {D, T}
    a.u, a.u⁰ = a.u⁰, a.u
    t₁ = sum(a.Δt); t₀ = t₁ - a.Δt[end]
    fast = TL.use_tiled() && D == 3 && b.usevrb &&
           a.bc isa TL.ConstBC && a.acc === nothing && a.Vzero &&
           all(d -> a.grid.n[d] >= 5, 1:3) && itmx >= 1
    if fast && b.streak1 >= Int8(3)
        mom_halfstep_spec_ph!(a, b, 1, t₀, t₁; tol, itmx)
    else
        NVTX.@range "bc" TL.copy_exit!(a, a.u, a.u⁰)
        NVTX.@range "momentum" TL.mom_update!(a, a.u, a.u⁰, t₀, false)
        project_ph!(a, b, 1, t₁; tol, itmx)
    end
    if fast && b.streak2 >= Int8(3)
        mom_halfstep_spec_ph!(a, b, 2, t₁, t₁; cfl = true, tol, itmx)
        NVTX.@range "cfl" push!(a.Δt, TL.cfl!(a, b))
    else
        NVTX.@range "momentum" TL.mom_update!(a, a.f, a.u, t₁, true)
        NVTX.@range "bc" TL.copy_exit!(a, a.f, a.u)
        a.u, a.f = a.f, a.u
        project_ph!(a, b, 2, t₁; cfl = true, tol, itmx)
        NVTX.@range "cfl" push!(a.Δt, TL.cfl!(a, b))
    end
    return nothing
end

function mom_step_ph!(a::TL.TFlow{D, T}, b::TL.TBiotPoisson; tol = 2.0e-3, itmx = 32) where {D, T}
    a.u, a.u⁰ = a.u⁰, a.u
    NVTX.@range "bc" TL.copy_exit!(a, a.u, a.u⁰)
    t₁ = sum(a.Δt); t₀ = t₁ - a.Δt[end]
    NVTX.@range "momentum" TL.mom_update!(a, a.u, a.u⁰, t₀, false)
    project_ph!(a, b, 1, t₁; tol, itmx)
    NVTX.@range "momentum" TL.mom_update!(a, a.f, a.u, t₁, true)
    NVTX.@range "bc" TL.copy_exit!(a, a.f, a.u)
    a.u, a.f = a.f, a.u
    project_ph!(a, b, 2, t₁; cfl = true, tol, itmx)
    NVTX.@range "cfl" push!(a.Δt, TL.cfl!(a, b))
    return nothing
end

function solve_ph!(p::TL.TPoisson{T}, scale; tol = 2.0e-3, itmx = 32) where {T}
    top = p.levels[1]
    r₁tol = WaterLily.l1n_tol(p.ml.levels[1], tol) / scale; r∞tol = tol / scale
    @cuda TL.k_init_solve!(p.fixd, p.ωd, Float32(2eps(T) / scale))
    nᵖ = 0
    while nᵖ < itmx
        NVTX.@range "mg_cycle" TL.iteration!(p; fix = nᵖ == 0)
        NVTX.@range "mg_norm" TL.fetch!(p.red)
        rnew, r∞ = TL.getsum(p.red, TL.SLOT_R), TL.getmax(p.red, TL.SLOT_R); nᵖ += 1
        (rnew < r₁tol && r∞ < r∞tol) && break
    end
    NVTX.@range "mg_cycle" TL.perBC!(top.x, top.op.g, p.per)
    push!(p.n, nᵖ)
    return nothing
end

function project_ph!(a::TL.TFlow{D, T}, b::TL.TPoisson, w::Int, t; cfl = false, tol = 2.0e-3, itmx = 32) where {D, T}
    b.cfl_ready = false
    xf = a.per[1] ? nothing : TL.XBC(a.bc, T(t), a.exitBC)
    NVTX.@range "bc" begin
        xf === nothing && TL.BC!(a, a.u, t)
        w == 1 && a.exitBC && TL.exitBC!(a, a.u, a.u⁰, a.Δt[end], t)
    end
    dt = a.Δt[end] / T(w); g = a.grid; lv = b.levels[1]
    lo, hi = TL.inside_lo(g), TL.inside_hi(g)
    TL.checkcap(b.red, TL.nblocks(lo, hi))
    NVTX.@range "src" begin
        nb = if TL.use_tiled() && D == 3 && a.Vzero && (xf === nothing || all(d -> hi[d] - lo[d] >= 2, 1:3))
            TL.launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.u, lv.op, inv(dt), xf)
        else
            TL.launch(TL.k_resid_src!, lo, hi, b.red.ps, b.red.ps2, b.red.pm, lv.r, lv.x, a.u, a.V, lv.op, inv(dt), !a.Vzero, xf; cap = length(b.red.ps))
        end
        TL.finish2!(b.red, nb, b.red.s, b.red.m, TL.SLOT_RSUM, TL.SLOT_R0)
    end
    xf === nothing || (NVTX.@range "bc" TL.BC!(a, a.u, t; jfirst = 2))
    if (w == 1 ? b.streak1 : b.streak2) >= Int8(3) && D == 3 && b.usevrb && itmx >= 1
        c2 = b.levels[2]
        NVTX.@range "mg_cycle" begin
            @cuda TL.k_init_solve!(b.fixd, b.ωd, Float32(2eps(T) / dt))
            TL.graphed!(b, (true, false, false, true)) do
                TL.vrb_body!(b; fix = true, exclb = false)
            end
        end
        if TL.use_tiled()
            NVTX.@range "correct" begin
                nb1 = TL.launch(TL.k_incr_proj_tiled!, lo, hi, b.red.ps, b.red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                                b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, TL.Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                                dt, xf; cap = length(b.red.ps))
                TL.finish!(b.red, nb1, b.red.s, b.red.m, TL.SLOT_R)
            end
            if cfl
                NVTX.@range "bc" begin
                    TL.copy_exit!(a, a.f, a.u)
                    TL.BC!(a, a.f, t; jfirst = xf === nothing ? 1 : 2)
                end
                NVTX.@range "cfl" TL.cfl_tiled!(lo, hi, b.red, TL.SLOT_PROJ_CFL, a.f, g)
            end
        elseif cfl
            NVTX.@range "correct" begin
                nb1 = TL.launch(TL.k_incr_proj_cfl_1c!, lo, hi, b.red.ps, b.red.pm, b.red.ps2, lv.r, lv.z, lv.x, a.f, a.u,
                                b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, TL.Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                                dt, a.bc, T(t), a.exitBC, xf; cap = length(b.red.ps))
                TL.finish_sm2!(b.red, nb1, b.red.s, b.red.m, TL.SLOT_R, TL.SLOT_PROJ_CFL)
            end
        else
            NVTX.@range "correct" begin
                nb1 = TL.launch(TL.k_incr_proj_1c!, lo, hi, b.red.ps, b.red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                                b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, TL.Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                                dt, xf; cap = length(b.red.ps))
                TL.finish!(b.red, nb1, b.red.s, b.red.m, TL.SLOT_R)
            end
        end
        NVTX.@range "mg_norm" TL.fetch!(b.red)
        r₁tol = WaterLily.l1n_tol(b.ml.levels[1], tol) / dt; r∞tol = tol / dt
        rnew, r∞ = TL.getsum(b.red, TL.SLOT_R), TL.getmax(b.red, TL.SLOT_R)
        if rnew < r₁tol && r∞ < r∞tol
            push!(b.n, 1)
            w == 1 ? (b.streak1 = Int8(3)) : (b.streak2 = Int8(3))
            lv.x, lv.z = lv.z, lv.x
            a.p = lv.x; b.x = lv.x; a.σ = lv.z; b.z = lv.z
            NVTX.@range "mg_cycle" TL.perBC!(lv.x, lv.op.g, b.per)
            cfl && (b.cfl_ready = true)
            if TL.use_tiled() && cfl
                a.u, a.f = a.f, a.u
            else
                NVTX.@range "bc" begin
                    TL.copy_exit!(a, a.f, a.u)
                    a.u, a.f = a.f, a.u
                    TL.BC!(a, a.u, t; jfirst = xf === nothing ? 1 : 2)
                end
            end
            return nothing
        end
        w == 1 ? (b.streak1 = Int8(0)) : (b.streak2 = Int8(0))
        NVTX.@range "src" begin
            nb = if TL.use_tiled() && D == 3 && a.Vzero
                TL.launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.u, lv.op, inv(dt), nothing)
            else
                TL.launch(TL.k_resid_src!, lo, hi, b.red.ps, b.red.ps2, b.red.pm, lv.r, lv.x, a.u, a.V, lv.op, inv(dt), !a.Vzero, nothing; cap = length(b.red.ps))
            end
            TL.finish2!(b.red, nb, b.red.s, b.red.m, TL.SLOT_RSUM, TL.SLOT_R0)
        end
    end
    solve_ph!(b, dt; tol, itmx)
    s_cur = w == 1 ? b.streak1 : b.streak2
    s_next = (!isempty(b.n) && b.n[end] == 1) ? min(s_cur + Int8(1), Int8(3)) : Int8(0)
    w == 1 ? (b.streak1 = s_next) : (b.streak2 = s_next)
    if cfl
        NVTX.@range "correct" begin
            if TL.use_tiled() && TL.is_sm90() && D == 3
                TL.proj_cfl_tiled!(lo, hi, b.red, TL.SLOT_PROJ_CFL, a.f, a.u, b.x, lv.op, dt, a.bc, T(t), a.exitBC, xf)
            else
                TL.red_launch(TL.k_proj_cfl!, lo, hi, b.red, TL.SLOT_PROJ_CFL, a.f, a.u, b.x, lv.op, dt, a.bc, T(t), a.exitBC, xf)
            end
        end
        NVTX.@range "bc" TL.copy_exit!(a, a.f, a.u)
        a.u, a.f = a.f, a.u
    else
        NVTX.@range "correct" TL.launch(TL.k_proj!, lo, hi, a.u, b.x, lv.op, dt, xf)
    end
    NVTX.@range "bc" TL.BC!(a, a.u, t; jfirst = xf === nothing ? 1 : 2)
    return nothing
end

function mom_halfstep_spec_ph!(a::TL.TFlow{3, T}, b::TL.TPoisson, w::Int, t₀, t₁; cfl = false, tol = 2.0e-3, itmx = 32) where {T}
    dt_full = a.Δt[end]; dt = dt_full / T(w); idt = inv(dt)
    g = a.grid; lv = b.levels[1]; c2 = b.levels[2]
    lo, hi = TL.inside_lo(g), TL.inside_hi(g)
    xf = a.per[1] ? nothing : TL.XBC(a.bc, zero(T), a.exitBC)
    b.cfl_ready = false
    TL.checkcap(b.red, TL.nblocks(lo, hi))
    @cuda TL.k_set_flow_params!(b.sparams, Float32(dt), Float32(idt), Float32(dt_full), Float32(2eps(T) / dt))
    if w == 1
        NVTX.@range "bc" TL.copy_exit!(a, a.u, a.u⁰)
        NVTX.@range "momentum" TL.mom_update!(a, a.u, a.u⁰, zero(T), false, b.sparams)
        NVTX.@range "bc" begin
            xf === nothing && TL.BC!(a, a.u, zero(T))
            a.exitBC && TL.exitBC!(a, a.u, a.u⁰, b.sparams, zero(T))
        end
        NVTX.@range "src" begin
            nb = TL.launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.u, lv.op, b.sparams, xf)
            TL.finish2!(b.red, nb, b.red.s, b.red.m, TL.SLOT_RSUM, TL.SLOT_R0)
        end
        xf === nothing || (NVTX.@range "bc" TL.BC!(a, a.u, zero(T); jfirst = 2))
        NVTX.@range "mg_cycle" begin
            @cuda TL.k_init_solve!(b.fixd, b.ωd, b.sparams)
            TL.graphed!(b, (true, false, false, true)) do
                TL.vrb_body!(b; fix = true, exclb = false)
            end
        end
        NVTX.@range "correct" begin
            nb1 = TL.launch(TL.k_incr_proj_tiled!, lo, hi, b.red.ps, b.red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                            b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, TL.Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                            b.sparams, xf; cap = length(b.red.ps))
            TL.finish!(b.red, nb1, b.red.s, b.red.m, TL.SLOT_R)
        end
        NVTX.@range "mg_cycle" TL.perBC!(lv.z, lv.op.g, b.per)
        NVTX.@range "bc" begin
            TL.copy_exit!(a, a.f, a.u)
            TL.BC!(a, a.f, zero(T); jfirst = xf === nothing ? 1 : 2)
        end
    else
        NVTX.@range "momentum" TL.mom_update!(a, a.f, a.u, zero(T), true, b.sparams)
        NVTX.@range "bc" begin
            TL.copy_exit!(a, a.f, a.u)
            xf === nothing && TL.BC!(a, a.f, zero(T))
        end
        NVTX.@range "src" begin
            nb = TL.launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.f, lv.op, b.sparams, xf)
            TL.finish2!(b.red, nb, b.red.s, b.red.m, TL.SLOT_RSUM, TL.SLOT_R0)
        end
        xf === nothing || (NVTX.@range "bc" TL.BC!(a, a.f, zero(T); jfirst = 2))
        NVTX.@range "mg_cycle" begin
            @cuda TL.k_init_solve!(b.fixd, b.ωd, b.sparams)
            TL.graphed!(b, (true, false, false, true)) do
                TL.vrb_body!(b; fix = true, exclb = false)
            end
        end
        NVTX.@range "correct" begin
            nb1 = TL.launch(TL.k_incr_proj_tiled!, lo, hi, b.red.ps, b.red.pm, lv.r, lv.z, lv.x, a.u, a.f,
                            b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, TL.Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                            b.sparams, xf; cap = length(b.red.ps))
            TL.finish!(b.red, nb1, b.red.s, b.red.m, TL.SLOT_R)
        end
        NVTX.@range "mg_cycle" TL.perBC!(lv.z, lv.op.g, b.per)
        NVTX.@range "bc" begin
            TL.copy_exit!(a, a.u, a.f)
            TL.BC!(a, a.u, zero(T); jfirst = xf === nothing ? 1 : 2)
        end
        cfl && (NVTX.@range "cfl" TL.cfl_tiled!(lo, hi, b.red, TL.SLOT_PROJ_CFL, a.u, g))
    end
    NVTX.@range "mg_norm" TL.fetch!(b.red)
    r₁tol = WaterLily.l1n_tol(b.ml.levels[1], tol) / dt; r∞tol = tol / dt
    rnew, r∞ = TL.getsum(b.red, TL.SLOT_R), TL.getmax(b.red, TL.SLOT_R)
    if rnew < r₁tol && r∞ < r∞tol
        push!(b.n, 1)
        w == 1 ? (b.streak1 = Int8(3)) : (b.streak2 = Int8(3))
        lv.x, lv.z = lv.z, lv.x
        a.p = lv.x; b.x = lv.x; a.σ = lv.z; b.z = lv.z
        if w == 1
            a.u, a.f = a.f, a.u
        else
            cfl && (b.cfl_ready = true)
        end
        return nothing
    end
    w == 1 ? (b.streak1 = Int8(0)) : (b.streak2 = Int8(0))
    if w != 1
        a.u, a.f = a.f, a.u
    end
    NVTX.@range "src" begin
        nb = TL.launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.u, lv.op, idt, nothing)
        TL.finish2!(b.red, nb, b.red.s, b.red.m, TL.SLOT_RSUM, TL.SLOT_R0)
    end
    solve_ph!(b, dt; tol, itmx)
    if cfl
        NVTX.@range "correct" begin
            if TL.is_sm90()
                TL.proj_cfl_tiled!(lo, hi, b.red, TL.SLOT_PROJ_CFL, a.f, a.u, b.x, lv.op, dt, a.bc, zero(T), a.exitBC, xf)
            else
                TL.red_launch(TL.k_proj_cfl!, lo, hi, b.red, TL.SLOT_PROJ_CFL, a.f, a.u, b.x, lv.op, dt, a.bc, zero(T), a.exitBC, xf)
            end
        end
        NVTX.@range "bc" TL.copy_exit!(a, a.f, a.u)
        a.u, a.f = a.f, a.u
    else
        NVTX.@range "correct" TL.launch(TL.k_proj!, lo, hi, a.u, b.x, lv.op, dt, xf)
    end
    NVTX.@range "bc" TL.BC!(a, a.u, zero(T); jfirst = xf === nothing ? 1 : 2)
    return nothing
end

function biot_1c_spec_ph!(a::TL.TFlow{3, T}, b::TL.TBiotPoisson, w::Int, t, dt::T, idt::T, U, r₁tol, r∞tol, r∞0, cfl::Bool, ω1) where {T}
    p = b.pois; lv = p.levels[1]; c2 = p.levels[2]; g = lv.op.g; red = b.red
    tar1 = b.tar[1]; nt = length(tar1)
    lo, hi = TL.inside_lo(g), TL.inside_hi(g)

    @cuda TL.k_set_scale_val!(p.scd, Float32(r∞0))
    NVTX.@range "mg_cycle" TL.graphed!(p, (true, true, false, true)) do
        TL.vrb_body!(p; fix = false, exclb = true)
    end
    NVTX.@range "correct" begin
        nb1 = if TL.is_sm90()
            th, bl = TL.launch_dims(lo, hi, TL.kernel_threads(TL.k_incr_proj_biot!, Val(3), hi .- lo .+ 1))
            nbl = prod(bl)
            nbl <= length(red.ps) || throw(ArgumentError("k_incr_proj_biot! needs $nbl blocks, there is room for $(length(red.ps))"))
            @cuda threads = th blocks = bl maxregs = 48 TL.k_incr_proj_biot!(
                Int32.(lo), Int32.(hi), red.ps, red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                p.ϵb, p.ϵr, p.regb, p.regr, c2.x, c2.op.g, TL.Per(lv.c), lv.op, p.gb, p.ωd, p.scd, b.sparams)
            nbl
        else
            TL.launch(TL.k_incr_proj_biot!, lo, hi, red.ps, red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                      p.ϵb, p.ϵr, p.regb, p.regr, c2.x, c2.op.g, TL.Per(lv.c), lv.op, p.gb, p.ωd, p.scd, b.sparams; cap = length(red.ps))
        end
        TL.finish!(red, nb1, red.s, red.m, TL.SLOT_R)
    end
    if INCR_VORT[] && INCR_FMM[]
        NVTX.@range "vortN" TL.body_ω_proj!(b, a.f; skip_reg = true)
        NVTX.@range "fmmN" TL.fmm_update_uv1!(b)
    elseif INCR_VORT[]
        NVTX.@range "vortN" TL.body_ω_proj!(b, a.f; skip_reg = true)
        NVTX.@range "fmmN" begin
            TL.fmm!(b, ω1; update = false, graph = true)
            TL.launch1(k_gather_uv1!, nt, tar1, b.uv1, ω1)
        end
    else
        NVTX.@range "vortN" full_vorticity!(b, ω1, a.u, lv.z, dt)
        NVTX.@range "fmmN" begin
            TL.fmm!(b, ω1; update = false, graph = true)
            TL.launch1(k_gather_uv1!, nt, tar1, b.uv1, ω1)
        end
    end
    NVTX.@range "biot_bcN" begin
        TL.list_norms!(b, b.B, lv.r, TL.SLOT_B_BEFORE)
        nb = cld(nt, 256); TL.checkcap(red, nb)
        @cuda threads = 256 blocks = nb TL.k_biotbc2_uv1!(Int32(nt), red.ps, red.pm, tar1, b.tadj, a.u, a.f, b.uv1, lv.r, b.sparams, g, b.sparams)
        TL.finish!(red, nb, red.s, red.m, TL.SLOT_FLUX)
    end
    NVTX.@range "biot_fix" TL.launch1(TL.k_fixresid2_both!, nt, tar1, b.tadj, a.u, a.f, lv.r, red.s, Int32(TL.SLOT_FLUX), 1.0f0, b.sparams, g)
    NVTX.@range "biot_norm" TL.list_norms!(b, b.B, lv.r, TL.SLOT_B_AFTER)
    NVTX.@range "pflow" TL.graphed_biot!(b.pflow_graphs, b.pflow_seen, objectid(a.f)) do
        TL.pflowBC!(a.f, g)
    end
    cfl && (NVTX.@range "cfl" TL.cfl_tiled!(lo, hi, red, TL.SLOT_PROJ_CFL, a.f, g))
    NVTX.@range "biot_norm" TL.fetch!(red)

    r₁ = TL.getsum(red, TL.SLOT_R) - TL.getsum(red, TL.SLOT_B_BEFORE) + TL.getsum(red, TL.SLOT_B_AFTER)
    r∞ = max(TL.getmax(red, TL.SLOT_R), TL.getmax(red, TL.SLOT_B_AFTER))
    lv.x, lv.z = lv.z, lv.x
    a.p = lv.x; b.x = lv.x; p.x = lv.x
    a.σ = lv.z; b.z = lv.z; p.z = lv.z
    if r₁ < r₁tol && r∞ < r∞tol
        w == 1 ? (b.streak1 = Int8(3)) : (b.streak2 = Int8(3))
        if cfl
            b.cfl_val = TL.getmax(red, TL.SLOT_PROJ_CFL)
            b.cfl_ready = true
        end
        a.u, a.f = a.f, a.u
        return true, 1, 1, r₁, r∞
    end
    w == 1 ? (b.streak1 = Int8(0)) : (b.streak2 = Int8(0))
    NVTX.@range "src" begin
        if a.Vzero || (lv.op.Lreg == 1.0f0 && lv.op.Dreg == -6.0f0)
            TL.launch_z4(TL.k_resid_biot_tiled!, lo, hi, red.ps, red.ps2, red.pm, lv.r, lv.x, a.u, a.V, lv.op, idt, Val(!a.Vzero); cap = length(red.ps))
        else
            TL.launch(TL.k_resid_biot!, lo, hi, red.ps, red.ps2, red.pm, lv.r, lv.x, a.u, a.V, lv.op, idt, true; cap = length(red.ps))
        end
    end
    return false, 1, 1, r₁, r∞
end

function project_ph!(a::TL.TFlow{D, T}, b::TL.TBiotPoisson, w::Int, t; cfl = false, tol = 2.0e-3, itmx = 32) where {D, T}
    b.cfl_ready = false
    dt = a.Δt[end] / T(w); idt = inv(dt)
    U = T.(TL.bctuple(a.uBC, T(t), D))
    top = b.levels[1]; op = top.op; g = op.g; red = b.red
    tar1 = b.tar[1]; nt = length(tar1)
    r₁tol = WaterLily.l1n_tol(b.pois.ml.levels[1], tol) / dt; r∞tol = tol / dt
    lo, hi = TL.inside_lo(g), TL.inside_hi(g)
    TL.checkcap(red, TL.nblocks(lo, hi))
    tiled3 = TL.use_tiled() && D == 3
    can_spec = tiled3 && b.pois.usevrb && itmx >= 1 &&
               (w == 1 ? b.streak1 : b.streak2) >= Int8(3) && b.nnear[1] == 0 && !TL.body_touches_layer(b)
    full_mode = !INCR_FMM[] || !INCR_VORT[]
    ω1 = (can_spec && full_mode) ? get_ω1_buf(b, a.f) : a.f
    if tiled3
        @cuda TL.k_set_biot_params!(b.sparams, b.pois.scd, b.pois.ωd, Float32(dt), Float32(idt),
                                    Float32(U[1]), Float32(U[2]), Float32(U[3]), -1.0f0)
        NVTX.@range "vort1" begin
            TL.fill_ω!(b, ω1, a.u)
            TL.body_ω!(b, ω1, a.u, a.p, b.sparams; full = true, skip_reg = true)
        end
        NVTX.@range "fmm1" TL.fmm!(b, ω1; graph = !a.Vzero || true)
        NVTX.@range "biot_bc1" TL.launch1(TL.k_biotbc!, nt, tar1, b.tadj, a.u, ω1, top.r, b.sparams, g, false)
        NVTX.@range "src" begin
            nb = if a.Vzero
                TL.launch_z8(TL.k_resid_biot_zring_tiled!, lo, hi, red.ps, red.ps2, red.pm, top.r, a.p, a.u, a.V, op, b.sparams, Val(false); cap = length(red.ps))
            elseif op.Lreg == 1.0f0 && op.Dreg == -6.0f0
                TL.launch_z4(TL.k_resid_biot_tiled!, lo, hi, red.ps, red.ps2, red.pm, top.r, a.p, a.u, a.V, op, b.sparams, Val(true); cap = length(red.ps))
            else
                TL.launch(TL.k_resid_biot!, lo, hi, red.ps, red.ps2, red.pm, top.r, a.p, a.u, a.V, op, b.sparams, true; cap = length(red.ps))
            end
            TL.finish2!(red, nb, red.s, red.m, TL.SLOT_RSUM, TL.SLOT_BIOT_R0)
        end
        NVTX.@range "biot_fix" TL.launch1(TL.k_fixresid2!, nt, tar1, b.tadj, a.u, top.r, red.s, Int32(TL.SLOT_RSUM), b.sparams, b.sparams, g)
        NVTX.@range "biot_norm" begin
            TL.list_norms!(b, b.B, top.r, TL.SLOT_B_AFTER)
            TL.fetch!(red)
        end
    else
        fill!(b.pois.ωd, 1)
        NVTX.@range "vort1" begin
            TL.fill_ω!(b, a.f, a.u)
            TL.body_ω!(b, a.f, a.u, a.p, dt; full = true, skip_reg = true)
        end
        NVTX.@range "fmm1" TL.fmm!(b, a.f; graph = true)
        NVTX.@range "biot_bc1" TL.launch1(TL.k_biotbc!, nt, tar1, b.tadj, a.u, a.f, top.r, U, g, false)
        NVTX.@range "src" begin
            nb = TL.launch(TL.k_resid_biot!, lo, hi, red.ps, red.ps2, red.pm, top.r, a.p, a.u, a.V, op, idt, !a.Vzero; cap = length(red.ps))
            TL.finish2!(red, nb, red.s, red.m, TL.SLOT_RSUM, TL.SLOT_BIOT_R0)
        end
        NVTX.@range "biot_fix" TL.launch1(TL.k_fixresid2!, nt, tar1, b.tadj, a.u, top.r, red.s, Int32(TL.SLOT_RSUM), dt, idt, g)
        NVTX.@range "biot_norm" begin
            TL.list_norms!(b, b.B, top.r, TL.SLOT_B_AFTER)
            TL.fetch!(red)
        end
    end
    r₁ = TL.getsum(red, TL.SLOT_BIOT_R0) + TL.getsum(red, TL.SLOT_B_AFTER)
    r∞ = max(TL.getmax(red, TL.SLOT_BIOT_R0), TL.getmax(red, TL.SLOT_B_AFTER))
    nᵖ, nᵇ = 0, 0
    if can_spec
        converged, nᵖ, nᵇ, r₁, r∞ = biot_1c_spec_ph!(a, b, w, t, dt, idt, U, r₁tol, r∞tol, r∞, cfl, ω1)
        if converged
            push!(b.n, nᵖ)
            return nothing
        end
    end
    while nᵖ < itmx
        rtol = max(r₁tol, 0.1r₁)
        b.pois.usevrb && @cuda TL.k_set_scale_val!(b.pois.scd, Float32(r∞))
        while nᵖ < itmx
            NVTX.@range "mg_cycle" TL.iteration!(b.pois; exclb = true, adapt = false)
            NVTX.@range "mg_norm" TL.fetch!(red)
            r₁ = TL.getsum(red, TL.SLOT_R); nᵖ += 1
            r₁ < rtol && break
        end
        r₁mg, r∞in = TL.getsum(red, TL.SLOT_R), TL.getmax(red, TL.SLOT_R)
        dt_arg = tiled3 ? b.sparams : dt
        if INCR_VORT[] && INCR_FMM[]
            NVTX.@range "vortN" TL.body_ω!(b, a.f, a.u, a.p, dt_arg; skip_reg = true)
            NVTX.@range "fmmN" TL.fmm!(b, a.f; update = true, graph = true)
        elseif INCR_VORT[]
            NVTX.@range "vortN" TL.body_ω!(b, a.f, a.u, a.p, dt_arg; skip_reg = true)
            NVTX.@range "fmmN" TL.fmm!(b, a.f; update = false, graph = true)
        else
            NVTX.@range "vortN" full_vorticity!(b, a.f, a.u, a.p, dt)
            NVTX.@range "fmmN" TL.fmm!(b, a.f; update = false, graph = true)
        end
        NVTX.@range "biot_bcN" begin
            TL.list_norms!(b, b.B, top.r, TL.SLOT_B_BEFORE)
            nb = cld(nt, 256); TL.checkcap(red, nb)
            if tiled3
                @cuda threads = 256 blocks = nb TL.k_biotbc2!(Int32(nt), red.ps, red.pm, tar1, b.tadj, a.u, a.f, top.r, b.sparams, g, b.sparams)
            else
                @cuda threads = 256 blocks = nb TL.k_biotbc2!(Int32(nt), red.ps, red.pm, tar1, b.tadj, a.u, a.f, top.r, U, g, idt)
            end
            TL.finish!(red, nb, red.s, red.m, TL.SLOT_FLUX)
        end
        if tiled3
            NVTX.@range "biot_fix" TL.launch1(TL.k_fixresid2!, nt, tar1, b.tadj, a.u, top.r, red.s, Int32(TL.SLOT_FLUX), 1.0f0, b.sparams, g)
        else
            NVTX.@range "biot_fix" TL.launch1(TL.k_fixresid2!, nt, tar1, b.tadj, a.u, top.r, red.s, Int32(TL.SLOT_FLUX), 1.0f0, idt, g)
        end
        NVTX.@range "biot_norm" begin
            TL.list_norms!(b, b.B, top.r, TL.SLOT_B_AFTER)
            TL.fetch!(red)
        end
        r₁ = r₁mg - TL.getsum(red, TL.SLOT_B_BEFORE) + TL.getsum(red, TL.SLOT_B_AFTER)
        r∞ = max(r∞in, TL.getmax(red, TL.SLOT_B_AFTER)); nᵇ += 1
        (r₁ < r₁tol && r∞ < r∞tol) && break
    end
    if tiled3 && b.pois.usevrb
        s_cur = w == 1 ? b.streak1 : b.streak2
        s_next = (nᵖ == 1) ? min(s_cur + Int8(1), Int8(3)) : Int8(0)
        w == 1 ? (b.streak1 = s_next) : (b.streak2 = s_next)
    end
    push!(b.n, nᵖ)
    if cfl
        NVTX.@range "correct" begin
            if tiled3 && TL.is_sm90()
                TL.proj_cfl_tiled!(lo, hi, red, TL.SLOT_PROJ_CFL, a.f, a.u, a.p, op, dt, nothing, T(t), false, nothing)
            else
                TL.red_launch(TL.k_proj_cfl!, lo, hi, red, TL.SLOT_PROJ_CFL, a.f, a.u, a.p, op, dt, nothing, T(t), false, nothing)
            end
        end
        a.u, a.f = a.f, a.u
    else
        NVTX.@range "correct" TL.launch(TL.k_proj!, lo, hi, a.u, a.p, op, dt, nothing)
    end
    NVTX.@range "pflow" TL.graphed_biot!(b.pflow_graphs, b.pflow_seen, objectid(a.u)) do
        TL.pflowBC!(a.u, g)
    end
    return nothing
end
