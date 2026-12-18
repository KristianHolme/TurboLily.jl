# Thin NVTX instrumentation for WaterLily / BiotSavartBCs (needed because KernelAbstractions
# names every kernel `gpu___kern_`) and CUPTI kernel-name phase attribution for unmodified
# `TurboLily.sim_step!`.
using WaterLily, BiotSavartBCs, TurboLily, CUDA, NVTX, DataFrames
using WaterLily: Flow, MultiLevelPoisson, @loop, @inside, inside,
    mom_predict!, mom_correct!, project_source, ∂, mult, BC!, exitBC!, perBC!,
    CFL, L₁, L₁L∞, smooth!, Vcycle!, l1n_tol
using BiotSavartBCs: BiotSavartPoisson, BCTuple, fill_ω!, fmmBC!, body_ω!,
    _biotBC!, fix_resid!, pflowBC!

const TL = TurboLily

function clear_reg!(p::TL.TPoisson)
    fill!(p.regb, 0); fill!(p.regr, 0)
    for l in p.levels
        fill!(l.op.reg, 0)
    end
    return p
end
clear_reg!(b::TL.TBiotPoisson) = (clear_reg!(b.pois); b)

# ---------------------------------------------------------------- WaterLily / BiotSavartBCs NVTX wrapper
function phase_step!(sim::WaterLily.Simulation; remeasure::Bool = false)
    remeasure && (NVTX.@range "measure" WaterLily.measure!(sim))
    return mom_step_ph!(sim.flow, sim.pois)
end

function phase_step!(sim::WaterLily.Simulation{<:Any, <:Any, <:TL.TFlow}; remeasure::Bool = false)
    return sim_step!(sim; remeasure)
end

function mom_step_ph!(a::Flow, b)
    NVTX.@range "momentum" begin
        copyto!(a.u⁰, a.u); fill!(a.u, 0)
        t₁ = sum(a.Δt); t₀ = t₁ - a.Δt[end]
        mom_predict!(a, t₀, t₁)
    end
    project_ph!(a, b, 1, t₁)
    NVTX.@range "momentum" mom_correct!(a, t₁)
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
    NVTX.@range "src" (@inside b.z[I] = project_source(I, a.u, a.V, b.L))
    solver_ph!(b)
    NVTX.@range "correct" for i in 1:ndims(a.p)
        @loop a.u[I, i] -= b.L[I, i] * ∂(i, I, b.x) over I ∈ inside(b.x)
    end
    NVTX.@range "scale" b.x ./= dt
    NVTX.@range "bc" BC!(a.u, a.uBC, a.exitBC, a.perdir, t)
    return nothing
end

function residual_ph!(p)
    NVTX.@range "mg_resid" begin
        perBC!(p.x, p.perdir)
        @inside p.r[I] = ifelse(p.iD[I] == 0, zero(eltype(p.r)), p.z[I] - mult(I, p.L, p.D, p.x))
    end
    NVTX.@range "mg_resid_fix" begin
        s = sum(p.r) / count(!iszero, p.iD)
        abs(s) <= 2eps(eltype(s)) && return nothing
        @inside p.r[I] = ifelse(p.iD[I] == 0, zero(eltype(p.r)), p.r[I] - s)
    end
    return nothing
end

function solver_ph!(ml::MultiLevelPoisson{T}; tol = 2.0e-3, itmx = 32) where {T}
    p = ml.levels[1]
    r₁tol = l1n_tol(p, tol); r∞tol = tol
    residual_ph!(p)
    r₁, r∞ = NVTX.@range "mg_norm" L₁L∞(p)
    ω = T(1); nᵖ = 0
    while nᵖ < itmx
        NVTX.@range "mg_cycle" begin
            Vcycle!(ml; ω); smooth!(p; ω)
        end
        rnew, r∞ = NVTX.@range "mg_norm" L₁L∞(p)
        nᵖ += 1
        ω = rnew ≥ r₁ ? T(max(0.2, 0.9ω)) : T(min(1.0, 1.02ω))
        r₁ = rnew
        (r₁ < r₁tol && r∞ < r∞tol) && break
    end
    NVTX.@range "mg_cycle" perBC!(p.x, p.perdir)
    push!(ml.n, nᵖ)
    return nothing
end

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
    NVTX.@range "vort1" (fill_ω!(b.ω, a.u, a.perdir); body_ω!(b, a))
    NVTX.@range "src" (@inside top.r[I] = ifelse(top.iD[I] == 0, zero(eltype(top.r)), project_source(I, a.u, a.V, top.L) - mult(I, top.L, top.D, a.p)))
    biotBC_ph!(b, a, U, "1")
    r₁tol = l1n_tol(top, tol)
    r₁ = NVTX.@range "mg_norm" L₁(top)
    nᵖ = 0
    while nᵖ < itmx
        rtol = max(r₁tol, 0.1r₁)
        while nᵖ < itmx
            NVTX.@range "mg_cycle" (Vcycle!(b.ml); smooth!(top))
            nᵖ += 1
            (NVTX.@range "mg_norm" L₁(top)) < rtol && break
        end
        NVTX.@range "vortN" body_ω!(b, a)
        biotBC_ph!(b, a, U, "N"; idx = b.idx[])
        r₁, r∞ = NVTX.@range "biot_norm" L₁L∞(top)
        (r₁ < r₁tol && r∞ < tol) && break
    end
    push!(b.ml.n, nᵖ)
    NVTX.@range "correct" (@loop a.u[Ii] -= a.μ₀[Ii] * ∂(last(Ii), Base.front(Ii), a.p) over Ii ∈ BiotSavartBCs.inside_u(a.u))
    NVTX.@range "pflow" (pflowBC!(a.u); perBC!(a.u, a.perdir))
    NVTX.@range "scale" a.p ./= dt
    return nothing
end

# ---------------------------------------------------------------- CUPTI trace attribution
mutable struct TurboPhaseState
    after_src::Bool
    last_phase::String
    last_red_phase::String
end
TurboPhaseState() = TurboPhaseState(false, "other", "mg_norm")

function _kbase(nm::AbstractString)
    s = replace(nm, r"\(.*$" => "")
    m = match(r"(k_[A-Za-z0-9_]+)", s)
    return m === nothing ? s : rstrip(m.captures[1], '_')
end

const _DIRECT_PHASE = Dict(
    "k_measure" => "measure", "k_measure_near" => "measure", "k_near" => "measure",
    "k_deepflag" => "measure", "k_mstat_init" => "measure",
    "k_diag" => "pois_update", "k_diag_coarse" => "pois_update", "k_diag_delta" => "pois_update",
    "k_rid" => "pois_update", "k_regflag" => "pois_update", "k_pack_reg" => "pois_update",
    "k_restrictL" => "pois_update", "k_mark_irreg2" => "pois_update", "k_tbox" => "pois_update",
    "k_mom" => "momentum", "k_momc" => "momentum", "k_momc_tiled" => "momentum",
    "k_momslabs" => "momentum", "k_band" => "momentum", "k_shell" => "momentum",
    "k_bdim_list" => "momentum", "k_bdim_plain" => "momentum", "k_add_nsd" => "momentum",
    "k_copyexit" => "bc", "k_bc" => "bc", "k_exitfix" => "bc", "k_exitsum" => "bc", "k_exitupd" => "bc",
    "k_pflow_t" => "pflow", "k_pflow_n" => "pflow",
    "k_resid_src" => "src", "k_resid_src_tiled" => "src", "k_resid_src_shell_tiled" => "src",
    "k_resid_biot" => "src", "k_resid_biot_tiled" => "src", "k_resid_biot_zring_tiled" => "src",
    "k_set_flow_params" => "src", "k_set_biot_params" => "src",
    "k_finish_2s" => "src", "k_finish2_2s" => "src",
    "k_init_solve" => "mg_cycle", "k_mkfix" => "mg_cycle", "k_fix_r" => "mg_cycle",
    "k_pre_rb16_sp" => "mg_cycle", "k_pre_rb32" => "mg_cycle",
    "k_restrict_rb" => "mg_cycle", "k_restrict_rb_sp" => "mg_cycle",
    "k_restrict_rb_sp_tiled" => "mg_cycle", "k_restrict_rb_coarse_tiled" => "mg_cycle",
    "k_vgs_s" => "mg_cycle", "k_vgs_s_tiled" => "mg_cycle",
    "k_vgs_sp" => "mg_cycle", "k_vgs_sp_tiled" => "mg_cycle",
    "k_vgs_sp2x_tiled" => "mg_cycle", "k_vgs_sp4x_tiled" => "mg_cycle",
    "k_gs" => "mg_cycle", "k_gs2" => "mg_cycle", "k_jacobi" => "mg_cycle", "k_jacobi_fix" => "mg_cycle",
    "k_bottom" => "mg_cycle", "k_vblk_coarse" => "mg_cycle", "k_vblk_coarse_tiled" => "mg_cycle",
    "k_vprol_red" => "mg_cycle", "k_vprol_red_tiled" => "mg_cycle", "k_vprol_add" => "mg_cycle",
    "k_prol_incr" => "mg_cycle", "k_prol_dz_sp" => "mg_cycle",
    "k_prol_dz_sp_tiled" => "mg_cycle", "k_prol_dz_sp2x_tiled" => "mg_cycle",
    "k_restrict" => "mg_cycle", "k_residual" => "mg_cycle", "k_incr_dz_sp2" => "mg_cycle",
    "k_incr" => "mg_norm",
    "k_proj" => "correct", "k_proj_cfl" => "correct", "k_proj_cfl_tiled" => "correct",
    "k_incr_proj_1c" => "correct", "k_incr_proj_cfl_1c" => "correct",
    "k_incr_proj_tiled" => "correct", "k_incr_proj_biot" => "correct",
    "k_finish_sm2" => "correct", "k_finish2_sm2" => "correct",
    "k_cfl" => "cfl", "k_cfl_tiled" => "cfl",
    "k_biotbc" => "biot_bc1", "k_biotbc2" => "biot_bcN", "k_biotbc2_uv1" => "biot_bcN",
    "k_fixresid2" => "biot_fix", "k_fixresid2_both" => "biot_fix",
    "k_listnorms" => "biot_norm",
)

function classify_turbo_kernel!(st::TurboPhaseState, nm::AbstractString, kind::Symbol)
    kind != :kernel && return (kind == :dtoh && st.last_phase in ("cfl", "biot_norm")) ? st.last_phase :
                              kind == :dtoh ? "mg_norm" : st.last_phase
    k = _kbase(nm)
    ph = get(_DIRECT_PHASE, k, "")
    if isempty(ph)
        if k == "k_perbc"
            ph = occursin("CuDeviceArray<Float32, 4", nm) ? "bc" : "mg_cycle"
        elseif k == "k_vrestrict"
            ph = occursin("Float32, 4, 1", nm) ? (st.after_src ? "vortN" : "vort1") : "mg_cycle"
        elseif k in ("k_omega", "k_curl_slabs", "k_curl_layer", "k_curl_restrict", "k_curl_restrict_u_tiled", "k_curl_restrict_uc_tiled")
            is_n = k == "k_curl_restrict_uc_tiled" || (k == "k_curl_restrict" && occursin("UC<", nm)) || st.after_src
            ph = is_n ? "vortN" : "vort1"
        elseif k in ("k_settar", "k_project", "k_interact", "k_interact_all_faces", "k_interact_images")
            is_n = (k == "k_interact" && occursin("k_interact_(Tuple<", nm)) || st.after_src
            ph = is_n ? "fmmN" : "fmm1"
        elseif k in ("k_finish", "k_finish2")
            ph = st.last_red_phase
        elseif k in ("k_set_scale", "k_set_scale_val")
            ph = st.last_phase == "src" ? "src" : "mg_cycle"
        else
            ph = "unmatched"
        end
    end
    k in ("k_mom", "k_momc", "k_momc_tiled", "k_measure") && (st.after_src = false)
    k in ("k_resid_src", "k_resid_src_tiled", "k_resid_src_shell_tiled",
          "k_resid_biot", "k_resid_biot_tiled", "k_resid_biot_zring_tiled", "k_biotbc") && (st.after_src = true)
    if k in ("k_incr_proj_1c", "k_incr_proj_cfl_1c", "k_incr_proj_tiled", "k_incr_proj_biot", "k_proj_cfl", "k_proj_cfl_tiled")
        st.last_red_phase = "correct"
    elseif k in ("k_cfl", "k_cfl_tiled")
        st.last_red_phase = "cfl"
    elseif k in ("k_biotbc2", "k_biotbc2_uv1")
        st.last_red_phase = "biot_bcN"
    elseif k == "k_listnorms"
        st.last_red_phase = "biot_norm"
    elseif k in ("k_incr", "k_incr_dz_sp2", "k_vgs_s", "k_vgs_s_tiled", "k_vgs_sp", "k_vgs_sp_tiled",
                 "k_vgs_sp2x_tiled", "k_vgs_sp4x_tiled", "k_gs", "k_gs2", "k_jacobi", "k_jacobi_fix",
                 "k_prol_incr", "k_prol_dz_sp", "k_prol_dz_sp_tiled", "k_prol_dz_sp2x_tiled")
        st.last_red_phase = "mg_norm"
    end
    ph != "unmatched" && (st.last_phase = ph)
    return ph
end
