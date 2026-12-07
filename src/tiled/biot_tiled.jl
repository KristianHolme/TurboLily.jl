# Tiled (sm_80, sm_90+) Biot-Savart fast path:
# - Precomputed translation-invariant kernel tables + unified SMEM target-quad FMM (`k_interact_all_faces!`)
# - Speculative 1-cycle fused update+projection (`k_incr_proj_biot!`)

struct FaceTileDesc
    ω_ptr::CuPtr{Float32}
    own_ptr::CuPtr{Float32}
    Wa_ptr::CuPtr{Float32}
    Wb_ptr::CuPtr{Float32}
    sa_st::Int32; sb_st::Int32; si_st::Int32
    ca::Int32; cb::Int32
    base_i::Int32
    na_hi::Int32; nb_hi::Int32; ext_a::Int32
    s_i_lo::Int32; dn_cnt::Int32
    smin_a::Int32; smax_a::Int32
    smin_b::Int32; smax_b::Int32
    own_base::Int32
    bx::Int32
    is_top::Int32
end

struct BiotFacePlan
    descs::CuVector{FaceTileDesc}
    blk_face::CuVector{Int32}
    blk_xy::CuVector{Int32}
    total_blocks::Int
    Wa_keep::Vector{CuArray{Float32,4}}
    Wb_keep::Vector{CuArray{Float32,4}}
    sym_tar::Vector{CuVector{Int32}}
end

function build_face_plan(g::NTuple{NL,Grid{3}}, off, tar, ω, own, images::NTuple{K,Int32}) where {NL,K}
    NL >= 2 || return nothing
    for l in 1:NL-1
        all(d -> iseven(g[l].n[d]), 1:3) || return nothing
    end
    scale = 1.0 / (4.0 * π)
    c = closeR(Val(3))
    descs_h = FaceTileDesc[]
    blk_face_h = Int32[]
    blk_xy_h = Int32[]
    Wa_keep = CuArray{Float32,4}[]
    Wb_keep = CuArray{Float32,4}[]
    sym_tar = CuVector{Int32}[]

    for l in 1:NL-1
        gl = g[l]
        n = Int.(gl.n)
        top = (l == 1)
        ωp = top ? CuPtr{Float32}(0) : pointer(ω[l - 1])
        ownp = pointer(own[l])
        tar_h = Array(tar[l])
        own_base = Int32(1)
        for i in 1:3
            a = i == 1 ? 2 : 1
            b = i == 3 ? 2 : 3
            ext_a = n[a] - 2
            ext_b = n[b] - 2
            bx = cld(ext_a ÷ 2, 16)
            by = cld(ext_b ÷ 2, 8)
            sgn = i == 2 ? -1.0 : 1.0
            smin_a = top ? 3 : 2
            smax_a = top ? n[a] - 2 : 2 * ((n[a] + 1) ÷ 2) - 1
            smin_b = top ? 3 : 2
            smax_b = top ? n[b] - 2 : 2 * ((n[b] + 1) ÷ 2) - 1
            sa_st = gl.s[a]; sb_st = gl.s[b]; si_st = gl.s[i]
            ca = Int32(a - 1) * gl.nc; cb = Int32(b - 1) * gl.nc; ci = Int32(i - 1) * gl.nc
            na_hi = gl.n[a] - i32; nb_hi = gl.n[b] - i32
            for side in ((-i in off ? () : (-1,))..., (i in off ? () : (1,))...)
                Ti = side == -1 ? 1 : n[i]
                xi = side == -1 ? 1.5 : Float64(n[i]) - 0.5
                base_i = i32 + Int32(Ti - 1) * si_st + ci
                Int(own_base) <= length(tar_h) && tar_h[Int(own_base)] == base_i + sa_st + sb_st || return nothing
                dTi = fld(Ti + 2, 2)
                s_i_lo = top ? max(2 * max(dTi - 2, 2) - 2, 3) : 2 * max(dTi - 2, 2) - 2
                s_i_hi = top ? min(2 * min(dTi + 2, (n[i] + 1) ÷ 2) - 1, n[i] - 2) : 2 * min(dTi + 2, (n[i] + 1) ÷ 2) - 1
                dn_cnt = s_i_hi - s_i_lo + 1
                if dn_cnt > 0 && bx > 0 && by > 0
                    Wa_h = zeros(Float32, 4, 10, 10, dn_cnt)
                    Wb_h = zeros(Float32, 4, 10, 10, dn_cnt)
                    for dn in 1:dn_cnt
                        si = s_i_lo + dn - 1
                        ri = xi - si
                        in_hole_i = !top && (si >= max(Ti - 2, 2)) && (si <= min(Ti + 2, n[i] - 1))
                        for ub in 1:10, ua in 1:10
                            ua0 = ua - 1; ub0 = ub - 1
                            for pb in 0:1, pa in 0:1
                                pp = 1 + pa + 2 * pb
                                ra = Float64(4 + pa - ua0)
                                rb = Float64(4 + pb - ub0)
                                if !(in_hole_i && abs(ra) <= 2.0 && abs(rb) <= 2.0)
                                    invr3 = (ra * ra + rb * rb + ri * ri)^(-1.5)
                                    Wa_h[pp, ua, ub, dn] = Float32(sgn * scale * rb * invr3)
                                    Wb_h[pp, ua, ub, dn] = Float32(-sgn * scale * ra * invr3)
                                end
                            end
                        end
                    end
                    Wa_d = CuArray(Wa_h); Wb_d = CuArray(Wb_h)
                    push!(Wa_keep, Wa_d); push!(Wb_keep, Wb_d)
                    push!(descs_h, FaceTileDesc(
                        ωp, ownp, pointer(Wa_d), pointer(Wb_d),
                        sa_st, sb_st, si_st, ca, cb, base_i,
                        na_hi, nb_hi, Int32(ext_a),
                        Int32(s_i_lo), Int32(dn_cnt),
                        Int32(smin_a), Int32(smax_a), Int32(smin_b), Int32(smax_b),
                        own_base, Int32(bx), top ? i32 : Int32(0)))
                    fi = Int32(length(descs_h))
                    for b_y in 0:by-1, b_x in 0:bx-1
                        push!(blk_face_h, fi)
                        push!(blk_xy_h, Int32((b_y << 16) | b_x))
                    end
                end
                own_base += Int32(ext_a * ext_b)
            end
        end
        Int(own_base) - 1 == length(tar_h) || error("BiotFacePlan target count mismatch on level $l")
        if K == 0
            push!(sym_tar, CuVector{Int32}(undef, 0))
        else
            idxs = Int32[]
            for j in eachindex(tar_h)
                li = tar_h[j]
                i = (li - i32) ÷ gl.nc + i32
                l0 = li - (i - i32) * gl.nc
                T = coords(gl, l0)
                has_img = false
                for m in 1:(1 << K) - 1
                    Tm = T
                    for b in 1:K
                        ((m >> (b - 1)) & 1 == 1) && (Tm = first(reflect(Tm, images[b], i, gl)))
                    end
                    olo = outer_lo(Tm, gl, c, false, top)
                    ohi = outer_hi(Tm, gl, c, false, top)
                    if (olo[1] <= ohi[1]) & (olo[2] <= ohi[2]) & (olo[3] <= ohi[3])
                        has_img = true
                        break
                    end
                end
                has_img && push!(idxs, Int32(j))
            end
            push!(sym_tar, CuVector{Int32}(idxs))
        end
    end
    isempty(blk_face_h) && return nothing
    return BiotFacePlan(CuArray(descs_h), CuArray(blk_face_h), CuArray(blk_xy_h),
                        length(blk_face_h), Wa_keep, Wb_keep, sym_tar)
end
build_face_plan(g, off, tar, ω, own, images) = nothing

@inline function write_face_target_ptr!(ωp::Core.LLVMPtr{Float32,1}, ownp::Core.LLVMPtr{Float32,1},
                                        base_i::Int32, sa_st::Int32, sb_st::Int32, own_base::Int32,
                                        ext_a::Int32, ta::Int32, tb::Int32, na_hi::Int32, nb_hi::Int32, v::Float32)
    if (ta <= na_hi) & (tb <= nb_hi)
        li = base_i + (ta - i32) * sa_st + (tb - i32) * sb_st
        j = own_base + (ta - Int32(2)) + (tb - Int32(2)) * ext_a
        unsafe_store!(ωp, v, li)
        unsafe_store!(ownp, v, j)
    end
    return nothing
end

# Unified single-launch FMM over all faces of all levels 1:(nl-1).
# Each (16, 8) block owns one 32×16 target patch (2×2 quad/thread) and stages a 40×24 source tile in SMEM.
function k_interact_all_faces!(ω1, descs, blk_face, blk_xy, ::Val{PDL}) where PDL
    bid = blockIdx().x
    fi = @inbounds blk_face[bid]
    xy = @inbounds blk_xy[bid]
    d = @inbounds descs[fi]

    bx = (xy & Int32(0xffff)) + i32
    by = (xy >> Int32(16)) + i32

    ωp = d.is_top == i32 ? pointer(ω1) : reinterpret(Core.LLVMPtr{Float32,1}, UInt(d.ω_ptr))
    ownp = reinterpret(Core.LLVMPtr{Float32,1}, UInt(d.own_ptr))
    Wap = reinterpret(Core.LLVMPtr{Float32,1}, UInt(d.Wa_ptr))
    Wbp = reinterpret(Core.LLVMPtr{Float32,1}, UInt(d.Wb_ptr))

    wa_s = CuStaticSharedArray(Float32, (40, 24))
    wb_s = CuStaticSharedArray(Float32, (40, 24))
    Wa_s = CuStaticSharedArray(Float32, 400)
    Wb_s = CuStaticSharedArray(Float32, 400)

    tx = threadIdx().x; ty = threadIdx().y
    tlin = (tx - i32) + Int32(16) * (ty - i32)
    qa0 = (bx - i32) * Int32(16) + i32
    qb0 = (by - i32) * Int32(8) + i32
    sa0 = Int32(2) * qa0 - Int32(4)
    sb0 = Int32(2) * qb0 - Int32(4)
    ox = Int32(2) * (tx - i32)
    oy = Int32(2) * (ty - i32)

    sa_st = d.sa_st; sb_st = d.sb_st; si_st = d.si_st
    ca = d.ca; cb = d.cb
    smin_a = d.smin_a; smax_a = d.smax_a
    smin_b = d.smin_b; smax_b = d.smax_b

    v00 = 0f0; v10 = 0f0; v01 = 0f0; v11 = 0f0
    for dn in i32:d.dn_cnt
        si = d.s_i_lo + dn - i32
        ls_i = i32 + (si - i32) * si_st
        idx = tlin
        while idx < Int32(960)
            ly = idx ÷ Int32(40)
            lx = idx - ly * Int32(40)
            sa = sa0 + lx
            sb = sb0 + ly
            if (sa >= smin_a) & (sa <= smax_a) & (sb >= smin_b) & (sb <= smax_b)
                ls = ls_i + (sa - i32) * sa_st + (sb - i32) * sb_st
                @inbounds wa_s[lx + i32, ly + i32] = unsafe_load(ωp, ls + ca)
                @inbounds wb_s[lx + i32, ly + i32] = unsafe_load(ωp, ls + cb)
            else
                @inbounds wa_s[lx + i32, ly + i32] = 0f0
                @inbounds wb_s[lx + i32, ly + i32] = 0f0
            end
            idx += Int32(128)
        end
        wbase = (dn - i32) * Int32(400)
        idx = tlin + i32
        while idx <= Int32(400)
            @inbounds Wa_s[idx] = unsafe_load(Wap, wbase + idx)
            @inbounds Wb_s[idx] = unsafe_load(Wbp, wbase + idx)
            idx += Int32(128)
        end
        sync_threads()

        for ub in i32:Int32(10)
            b_row = Int32(40) * (ub - i32)
            @unroll for ua in i32:Int32(10)
                wa = @inbounds wa_s[ox + ua, oy + ub]
                wb = @inbounds wb_s[ox + ua, oy + ub]
                base = b_row + Int32(4) * (ua - i32)
                v00 = fma(wa, @inbounds(Wa_s[base + i32]),      fma(wb, @inbounds(Wb_s[base + i32]),      v00))
                v10 = fma(wa, @inbounds(Wa_s[base + Int32(2)]), fma(wb, @inbounds(Wb_s[base + Int32(2)]), v10))
                v01 = fma(wa, @inbounds(Wa_s[base + Int32(3)]), fma(wb, @inbounds(Wb_s[base + Int32(3)]), v01))
                v11 = fma(wa, @inbounds(Wa_s[base + Int32(4)]), fma(wb, @inbounds(Wb_s[base + Int32(4)]), v11))
            end
        end
        sync_threads()
    end

    qa = qa0 + tx - i32; qb = qb0 + ty - i32
    ta0 = Int32(2) * qa; tb0 = Int32(2) * qb
    na_hi = d.na_hi; nb_hi = d.nb_hi; ext_a = d.ext_a
    base_i = d.base_i; own_base = d.own_base
    write_face_target_ptr!(ωp, ownp, base_i, sa_st, sb_st, own_base, ext_a, ta0,       tb0,       na_hi, nb_hi, v00)
    write_face_target_ptr!(ωp, ownp, base_i, sa_st, sb_st, own_base, ext_a, ta0 + i32, tb0,       na_hi, nb_hi, v10)
    write_face_target_ptr!(ωp, ownp, base_i, sa_st, sb_st, own_base, ext_a, ta0,       tb0 + i32, na_hi, nb_hi, v01)
    write_face_target_ptr!(ωp, ownp, base_i, sa_st, sb_st, own_base, ext_a, ta0 + i32, tb0 + i32, na_hi, nb_hi, v11)
    PDL && pdl_launch_dependents()
    return nothing
end

# Symmetry image interaction sum (`m = 1 .. 2^K - 1` only) added onto m = 0 after `k_interact_all_faces!`.
function k_interact_images!(n, tar, idx, own, ω, g::Grid{3}, top::Bool, P::Int32, imgs::NTuple{K,Int32}, ::Val{PDL}) where {K,PDL}
    t = tid1() - i32
    k = (t >> trailing_zeros(P)) + i32; p = t & (P - i32)
    valid = k <= n
    kk = valid ? k : n
    PDL && pdl_wait()
    j = @inbounds idx[kk]
    li = @inbounds tar[j]
    i = Base.udiv_int(li - i32, g.nc) + i32
    l = li - (i - i32) * g.nc
    T = coords(g, l)
    val = 0f0
    if valid
        m = i32; mend = Int32((1 << K) - 1)
        while m <= mend
            Tm = T; sgn = 1f0
            @unroll for b in i32:Int32(K)
                if (m >> (b - i32)) & i32 == i32
                    Tm, sb = reflect(Tm, @inbounds(imgs[b]), Int32(i), g)
                    sgn *= sb
                end
            end
            val += sgn * target_sum(Tm, i, ω, g, top, false, p, P)
            m += i32
        end
    end
    off = P ÷ Int32(2)
    while off > 0
        val += shfl_down_sync(0xffffffff, val, off)
        off >>= 1
    end
    if valid && p == 0
        v = val * bs_scale(Val(3))
        @inbounds ω[li] += v
        @inbounds own[j] += v
    end
    PDL && pdl_launch_dependents()
    return nothing
end

function fmm_tiled!(b::TBiotPoisson{T,S,V,D}, ω1; update=false, graph::Bool=true) where {T,S,V,D}
    ωs = (ω1, b.ω...)
    nl = length(ωs)
    fplan = b.fplan
    lanes = max(32768, 1024 * nsm())
    pdl = is_sm90()
    key = (:tiled, objectid(ω1), update, update ? Tuple(nbucket(x) for x in b.nnear) : ())
    run_fmm() = begin
        first_k = true
        if !update && fplan !== nothing
            @cuda threads=(16, 8) blocks=fplan.total_blocks k_interact_all_faces!(
                ω1, fplan.descs, fplan.blk_face, fplan.blk_xy, Val(pdl))
            first_k = false
            if !isempty(b.images)
                for l in 1:nl-1
                    n_img = length(fplan.sym_tar[l])
                    n_img == 0 && continue
                    P_img = clamp(prevpow(2, max(1, lanes ÷ n_img)), min(2^length(b.images), 32), 32)
                    if pdl
                        @cuda threads=256 blocks=cld(n_img * P_img, 256) dependent=true k_interact_images!(
                            Int32(n_img), b.tar[l], fplan.sym_tar[l], b.own[l], ωs[l], b.g[l],
                            l == 1, Int32(P_img), b.images, Val(true))
                    else
                        @cuda threads=256 blocks=cld(n_img * P_img, 256) k_interact_images!(
                            Int32(n_img), b.tar[l], fplan.sym_tar[l], b.own[l], ωs[l], b.g[l],
                            l == 1, Int32(P_img), b.images, Val(false))
                    end
                end
            end
            n = length(b.tar[nl])
            if n > 0
                P = clamp(prevpow(2, max(1, lanes ÷ n)), min(2^length(b.images), 32), 32)
                if pdl
                    @cuda threads=256 blocks=cld(n * P, 256) dependent=true k_interact!(
                        Int32(n), b.tar[nl], nothing, b.own[nl], ωs[nl], b.g[nl],
                        false, true, Int32(P), b.images, Val(true))
                else
                    @cuda threads=256 blocks=cld(n * P, 256) k_interact!(
                        Int32(n), b.tar[nl], nothing, b.own[nl], ωs[nl], b.g[nl],
                        false, true, Int32(P), b.images, Val(false))
                end
            end
        else
            for l in 1:nl
                if update && length(b.tar[l]) > 0
                    launch1(k_settar!, length(b.tar[l]), b.tar[l], ωs[l], b.own[l], Val(pdl); pdl=pdl && !first_k)
                    first_k = false
                end
                n = update ? b.nnear[l] : length(b.tar[l])
                n == 0 && continue
                nbkt = update ? nbucket(n) : n
                P = clamp(prevpow(2, max(1, lanes ÷ nbkt)), min(2^length(b.images), 32), 32)
                n_arg = update ? (b.bst, Int32(6 + l)) : Int32(n)
                if pdl && !first_k
                    @cuda threads=256 blocks=cld(nbkt * P, 256) dependent=true k_interact!(
                        n_arg, b.tar[l], update ? b.near[l] : nothing, b.own[l], ωs[l], b.g[l],
                        l == 1, l == nl, Int32(P), b.images, Val(true))
                else
                    @cuda threads=256 blocks=cld(nbkt * P, 256) k_interact!(
                        n_arg, b.tar[l], update ? b.near[l] : nothing, b.own[l], ωs[l], b.g[l],
                        l == 1, l == nl, Int32(P), b.images, Val(pdl))
                end
                first_k = false
            end
        end
        for l in nl-1:-1:1
            length(b.tar[l]) == 0 && continue
            launch1(k_project!, length(b.tar[l]), b.tar[l], ωs[l], b.g[l], ωs[l+1], b.g[l+1], Val(pdl); pdl=pdl && !first_k)
            first_k = false
        end
    end
    graph ? graphed_biot!(run_fmm, b.fmm_graphs, b.fmm_seen, key) : run_fmm()
end

# ---------------------------------------------------------------- 1-cycle fused Biot projection

function body_touches_layer(b::TBiotPoisson{T,S,V,D}) where {T,S,V,D}
    lo, hi = b.boxes[1]
    lo[1] > hi[1] && return false
    g1 = b.g[1]; w = layer_width(Val(D))
    return any(d -> lo[d] <= w || hi[d] >= Int(g1.n[d]) - w + 1, 1:D)
end

# Low-register curl_restrict for stored velocity CuArray (1-z-plane with interior fast path).
function k_curl_restrict_u_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, ω2, g2::Grid{3}, u, g::Grid{3}, irreg2)
    I2, ok = cellidx(lo, hi); ok || return
    l2 = lin(g2, I2)
    irreg2 !== nothing && @inbounds(irreg2[l2]) == UInt8(0) && return nothing
    J0x = Int32(2) * I2[1] - Int32(2)
    J0y = Int32(2) * I2[2] - Int32(2)
    J0z = Int32(2) * I2[3] - Int32(2)
    U = UA(u, g.nc)
    if (J0x >= Int32(3)) & (J0x <= g.n[1] - Int32(3)) &
       (J0y >= Int32(3)) & (J0y <= g.n[2] - Int32(3)) &
       (J0z >= Int32(3)) & (J0z <= g.n[3] - Int32(3))
        l0 = lin(g, (J0x, J0y, J0z))
        s1, s2, s3 = i32, g.s[2], g.s[3]
        d12, d13 = dsum2(l0, s1, s2, s3, i32, U)
        d21, d23 = dsum2(l0, s2, s1, s3, Int32(2), U)
        d31, d32 = dsum2(l0, s3, s1, s2, Int32(3), U)
        @inbounds ω2[l2] = d32 - d23
        @inbounds ω2[l2 + g2.nc] = d13 - d31
        @inbounds ω2[l2 + Int32(2) * g2.nc] = d21 - d12
        return nothing
    end
    w1 = 0f0; w2 = 0f0; w3 = 0f0
    idx = Int32(0)
    while idx < Int32(8)
        jx = J0x + (idx & i32)
        jy = J0y + ((idx >> i32) & i32)
        jz = J0z + (idx >> Int32(2))
        if (jx >= Int32(3)) & (jx <= g.n[1] - Int32(2)) &
           (jy >= Int32(3)) & (jy <= g.n[2] - Int32(2)) &
           (jz >= Int32(3)) & (jz <= g.n[3] - Int32(2))
            lf = lin(g, (jx, jy, jz))
            w1 += curl_c(i32, lf, U, g)
            w2 += curl_c(Int32(2), lf, U, g)
            w3 += curl_c(Int32(3), lf, U, g)
        end
        idx += i32
    end
    @inbounds ω2[l2] = w1
    @inbounds ω2[l2 + g2.nc] = w2
    @inbounds ω2[l2 + Int32(2) * g2.nc] = w3
    return nothing
end

# Low-register zero-spill dsum2_uc: evaluates S(db,dc) along one compile-time axis at a time (`0 B` local).
@inline uc_s(lp::Int32, ca::Int32, sa::Int32, u, p, op::Op{3}, dtv::Float32) = begin
    @inline uce(l) = begin
        L = isreg(op, l) ? op.Lreg : @inbounds(op.L[l + ca])
        @inbounds return u[l + ca] - dtv * L * (p[l] - p[l - sa])
    end
    return uce(lp) + 2f0 * uce(lp + sa) + uce(lp + Int32(2) * sa)
end

@inline function axis_dsum2(l0::Int32, ca::Int32, sa::Int32, sb::Int32, sc::Int32, u, p, op::Op{3}, dtv::Float32)
    dab = 0f0; dac = 0f0
    t = Int32(0)
    while t < Int32(12)
        db = t < Int32(4) ? (t & i32) : t < Int32(6) ? Int32(2) : t < Int32(8) ? -i32 : (t & i32)
        dc = t < Int32(4) ? (t >> i32) : t < Int32(8) ? (t & i32) : t < Int32(10) ? Int32(2) : -i32
        wb = t < Int32(4) ? ((t & i32) == Int32(0) ? -1f0 : 1f0) : (t < Int32(6) ? 1f0 : (t < Int32(8) ? -1f0 : 0f0))
        wc = t < Int32(4) ? ((t >> i32) == Int32(0) ? -1f0 : 1f0) : (t < Int32(8) ? 0f0 : (t < Int32(10) ? 1f0 : -1f0))
        sv = uc_s(l0 + db * sb + dc * sc, ca, sa, u, p, op, dtv)
        dab += wb * sv; dac += wc * sv
        t += i32
    end
    return 0.25f0 * dab, 0.25f0 * dac
end

# Low-register curl_restrict for unprojected UC(u, p, op, dt): interior fast path via axis_dsum2 (`0 B` local), boundary fallback via 8-cell loop.
function k_curl_restrict_uc_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, ω2, g2::Grid{3},
                                     u, p, op::Op{3}, dt, irreg2)
    I2, ok = cellidx(lo, hi); ok || return
    l2 = lin(g2, I2)
    irreg2 !== nothing && @inbounds(irreg2[l2]) == UInt8(0) && return nothing
    g = op.g
    J0x = Int32(2) * I2[1] - Int32(2)
    J0y = Int32(2) * I2[2] - Int32(2)
    J0z = Int32(2) * I2[3] - Int32(2)
    dtv = rd_dt(dt)
    if (J0x >= Int32(3)) & (J0x <= g.n[1] - Int32(3)) &
       (J0y >= Int32(3)) & (J0y <= g.n[2] - Int32(3)) &
       (J0z >= Int32(3)) & (J0z <= g.n[3] - Int32(3))
        l0 = lin(g, (J0x, J0y, J0z))
        s1 = i32; s2 = g.s[2]; s3 = g.s[3]; nc = g.nc
        d12, d13 = axis_dsum2(l0, Int32(0), s1, s2, s3, u, p, op, dtv)
        d21, d23 = axis_dsum2(l0, nc, s2, s1, s3, u, p, op, dtv)
        d31, d32 = axis_dsum2(l0, Int32(2) * nc, s3, s1, s2, u, p, op, dtv)
        @inbounds ω2[l2] = d32 - d23
        @inbounds ω2[l2 + g2.nc] = d13 - d31
        @inbounds ω2[l2 + Int32(2) * g2.nc] = d21 - d12
        return nothing
    end
    U = UC(u, p, op, dtv)
    w1 = 0f0; w2 = 0f0; w3 = 0f0
    idx = Int32(0)
    while idx < Int32(8)
        jx = J0x + (idx & i32)
        jy = J0y + ((idx >> i32) & i32)
        jz = J0z + (idx >> Int32(2))
        if (jx >= Int32(3)) & (jx <= g.n[1] - Int32(2)) &
           (jy >= Int32(3)) & (jy <= g.n[2] - Int32(2)) &
           (jz >= Int32(3)) & (jz <= g.n[3] - Int32(2))
            lf = lin(g, (jx, jy, jz))
            w1 += curl_c(i32, lf, U, g)
            w2 += curl_c(Int32(2), lf, U, g)
            w3 += curl_c(Int32(3), lf, U, g)
        end
        idx += i32
    end
    @inbounds ω2[l2] = w1
    @inbounds ω2[l2 + g2.nc] = w2
    @inbounds ω2[l2 + Int32(2) * g2.nc] = w3
    return nothing
end

function body_ω_proj!(b::TBiotPoisson{T,S,V,3}, u_proj; skip_reg=true) where {T,S,V}
    g = b.g
    lo, hi = clip(b.boxes[2]..., inside_lo(g[2]), inside_hi(g[2]))
    if all(d -> lo[d] <= hi[d], 1:3)
        ir = skip_reg ? b.irreg2 : nothing
        launch(k_curl_restrict_u_tiled!, lo, hi, b.ω[1], g[2], u_proj, g[1], ir)
    end
    for l in 3:length(g)
        lo, hi = clip(b.boxes[l]..., inside_lo(g[l]), inside_hi(g[l]))
        all(d -> lo[d] <= hi[d], 1:3) && launch(k_vrestrict!, lo, hi, b.ω[l-1], g[l], b.ω[l-2], g[l-1])
    end
end

# Biot-Savart level-1 outer update + projection (xout=z, xin=x, uout=f, uin=u).
function k_incr_proj_biot!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, ps, pm, r, xout, xin, uout, uin,
                           ϵb, ϵr, regb, regr, cx, gc::Grid{3}, c::Per, op::Op{3}, gb::Grid{3},
                           ωd, scd, dt)
    I, ok = cellidx(lo, hi)
    ω = @inbounds ωd[1]; isc = @inbounds scd[2]; dtv = rd_dt(dt)
    a_sum = 0f0; m_max = 0f0
    if ok
        i, j, k = I
        g = op.g; per = op.per; nc = g.nc
        iv = i >> 1; q = i & i32
        c2 = nc; c3 = Int32(2) * nc
        edge = (i == Int32(2)) | (i == g.n[1] - i32) | (j == Int32(2)) | (j == g.n[2] - i32) |
               (k == Int32(2)) | (k == g.n[3] - i32)
        lb = split_lin(gb, iv, j, k)
        black = iseven(i + j + k)
        ec = Float32(black ? @inbounds(ϵb[lb]) : @inbounds(ϵr[lb]))
        reg_byte = black ? @inbounds(regb[lb]) : @inbounds(regr[lb])
        pe = split_pre_bf(black ? ϵr : ϵb, op, gb, I, iv, q, ec)
        l = lin(g, I)
        Ic = down(I, c); lc = lin(gc, Ic); cc = @inbounds cx[lc]
        dm, dp = aprol_terms(cx, gc, c, per, I, Ic, lc, cc)
        rl = @inbounds r[l]
        xc = @inbounds xin[l]
        x1m = @inbounds xin[l - i32]
        x2m = @inbounds xin[l - g.s[2]]
        x3m = @inbounds xin[l - g.s[3]]
        u1 = @inbounds uin[l]
        u2 = @inbounds uin[l + c2]
        u3 = @inbounds uin[l + c3]

        o = withflag(op, reg_byte)
        if isreg(o, l)
            az = op.Lreg * (aprol_regsum(dm, dp) + isc * (pre_odsum(pe) - 6f0 * ec))
            L1 = op.Lreg; L2 = op.Lreg; L3 = op.Lreg
        else
            az = aprol_irreg(o, I, l, c, dm, dp) + isc * mult_f(o, I, l, pe)
            L1 = @inbounds op.L[l]
            L2 = @inbounds op.L[l + c2]
            L3 = @inbounds op.L[l + c3]
        end
        v = rl - ω * az
        av = abs(v); a_sum = av
        dm1 = (c[1] & isodd(i)) ? 0f0 : dm[1]
        dm2 = (c[2] & isodd(j)) ? 0f0 : dm[2]
        dm3 = (c[3] & isodd(k)) ? 0f0 : dm[3]
        dx1 = (xc - x1m) - ω * (dm1 + isc * (pe.m[1] - ec))
        dx2 = (xc - x2m) - ω * (dm2 + isc * (pe.m[2] - ec))
        dx3 = (xc - x3m) - ω * (dm3 + isc * (pe.m[3] - ec))
        @inbounds xout[l] = xc + ω * (cc + isc * ec)
        @inbounds uout[l] = u1 - dtv * L1 * dx1
        @inbounds uout[l + c2] = u2 - dtv * L2 * dx2
        @inbounds uout[l + c3] = u3 - dtv * L3 * dx3
        if !edge
            m_max = av
        else
            @inbounds r[l] = v
            @unroll for d in i32:Int32(3)
                if I[d] == g.n[d] - i32
                    idx = l + g.s[d] + (d - i32) * nc
                    @inbounds uout[idx] = uin[idx]
                end
            end
        end
    end
    block_partial!(ps, pm, a_sum, m_max)
    return nothing
end

function k_project_uv1!(n, tar, uv1, own1, g::Grid{3}, b, gc::Grid{3}, ::Val{PDL}) where PDL
    k = tid1(); k <= n || return
    PDL && pdl_wait()
    li = @inbounds tar[k]
    i = Base.udiv_int(li - i32, g.nc) + i32
    l = li - (i - i32) * g.nc
    I = coords(g, l)
    Id = ((I[1] + Int32(2)) >> i32, (I[2] + Int32(2)) >> i32, (I[3] + Int32(2)) >> i32)
    lc = lin(gc, Id) + (i - i32) * gc.nc
    j = i % Int32(3) + i32; kk = (i + i32) % Int32(3) + i32
    dj = pstep(I, j, gc) * sel(gc.s, j); dk = pstep(I, kk, gc) * sel(gc.s, kk)
    @inbounds v = 0.015625f0 * (9f0 * b[lc] + 3f0 * b[lc + dj] + 3f0 * b[lc + dk] + b[lc + dj + dk])
    @inbounds uv1[k] = own1[k] + v
    PDL && pdl_launch_dependents()
    return nothing
end

function k_biotbc2_uv1!(n, ps, pm, tar, tadj, u, f, uv1, r, U, g::Grid, scale)
    k = tid1()
    d = 0f0
    if k <= n
        li = @inbounds tar[k]
        i, lu, la, lower = face_adj(li, @inbounds(tadj[k]), g)
        un = rd_U(U, i) + @inbounds(uv1[k])
        d = (un - @inbounds(u[lu])) * (lower ? -1f0 : 1f0)
        CUDA.@atomic r[la] += d * rd_idt(scale)
        @inbounds u[lu] = un
        @inbounds f[lu] = un
    end
    block_partial!(ps, pm, d, 0f0)
    return nothing
end

function k_fixresid2_both!(n, tar, tadj, u, f, r, sums, slot::Int32, fscale, rscale, g::Grid)
    k = tid1(); k <= n || return
    fix = Float32(@inbounds(sums[slot])) * fscale / Float32(n)
    li = @inbounds tar[k]
    i, lu, la, lower = face_adj(li, @inbounds(tadj[k]), g)
    δ = fix * (lower ? 1f0 : -1f0)
    @inbounds u[lu] += δ
    @inbounds f[lu] += δ
    CUDA.@atomic r[la] -= fix * rd_idt(rscale)
    return nothing
end

function fmm_update_uv1_raw!(b::TBiotPoisson)
    ωs = b.ω
    nl = length(ωs) + 1
    lanes = max(32768, 1024 * nsm())
    pdl = is_sm90()
    first_k = true
    for l in 2:nl
        ωl = ωs[l - 1]
        if length(b.tar[l]) > 0
            launch1(k_settar!, length(b.tar[l]), b.tar[l], ωl, b.own[l], Val(pdl); pdl=pdl && !first_k)
            first_k = false
        end
        n = b.nnear[l]
        n == 0 && continue
        nbkt = nbucket(n)
        P = clamp(prevpow(2, max(1, lanes ÷ nbkt)), min(2^length(b.images), 32), 32)
        if pdl && !first_k
            @cuda threads=256 blocks=cld(nbkt * P, 256) dependent=true k_interact!(
                (b.bst, Int32(6 + l)), b.tar[l], b.near[l], b.own[l], ωl, b.g[l],
                false, l == nl, Int32(P), b.images, Val(true))
        else
            @cuda threads=256 blocks=cld(nbkt * P, 256) k_interact!(
                (b.bst, Int32(6 + l)), b.tar[l], b.near[l], b.own[l], ωl, b.g[l],
                false, l == nl, Int32(P), b.images, Val(pdl))
        end
        first_k = false
    end
    for l in nl-1:-1:2
        length(b.tar[l]) == 0 && continue
        launch1(k_project!, length(b.tar[l]), b.tar[l], ωs[l - 1], b.g[l], ωs[l], b.g[l+1], Val(pdl); pdl=pdl && !first_k)
        first_k = false
    end
    launch1(k_project_uv1!, length(b.tar[1]), b.tar[1], b.uv1, b.own[1], b.g[1], ωs[1], b.g[2], Val(pdl); pdl=pdl && !first_k)
end
function fmm_update_uv1!(b::TBiotPoisson)
    key = (:uv1, Tuple(nbucket(x) for x in b.nnear))
    graphed_biot!(b.fmm_graphs, b.fmm_seen, key) do
        fmm_update_uv1_raw!(b)
    end
end

function biot_1c_spec!(a::TFlow{3,T}, b::TBiotPoisson, w::Int, t, dt::T, idt::T, U, r₁tol, r∞tol, r∞0, cfl::Bool) where T
    p = b.pois; lv = p.levels[1]; c2 = p.levels[2]; g = lv.op.g; red = b.red
    tar1 = b.tar[1]; nt = length(tar1)
    lo, hi = inside_lo(g), inside_hi(g)

    @cuda k_set_scale_val!(p.scd, Float32(r∞0))
    spec_key = (:spec1c_all, cfl, objectid(a.u), objectid(a.f), objectid(lv.x), objectid(lv.z), objectid(lv.r),
                Tuple(b.boxes[2:end]), Tuple(nbucket(x) for x in b.nnear))
    graphed_biot!(b.spec_graphs, b.spec_seen, spec_key) do
        vrb_body!(p; fix=false, exclb=true)
        nb1 = if is_sm90()
            th, bl = launch_dims(lo, hi, kernel_threads(k_incr_proj_biot!, Val(3), hi .- lo .+ 1))
            nbl = prod(bl)
            nbl <= length(red.ps) || throw(ArgumentError("k_incr_proj_biot! needs $nbl blocks, there is room for $(length(red.ps))"))
            @cuda threads=th blocks=bl maxregs=48 k_incr_proj_biot!(
                Int32.(lo), Int32.(hi), red.ps, red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                p.ϵb, p.ϵr, p.regb, p.regr, c2.x, c2.op.g, Per(lv.c), lv.op, p.gb, p.ωd, p.scd, b.sparams)
            nbl
        else
            launch(k_incr_proj_biot!, lo, hi, red.ps, red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                   p.ϵb, p.ϵr, p.regb, p.regr, c2.x, c2.op.g, Per(lv.c), lv.op, p.gb, p.ωd, p.scd, b.sparams; cap=length(red.ps))
        end
        finish!(red, nb1, red.s, red.m, SLOT_R)
        # `lv.z` holds new p, `a.f` holds projected velocity u - dt*L∇p, and !body_touches_layer(b).
        body_ω_proj!(b, a.f; skip_reg=true)
        fmm_update_uv1_raw!(b)
        list_norms!(b, b.B, lv.r, SLOT_B_BEFORE)
        nb = cld(nt, 256); checkcap(red, nb)
        @cuda threads=256 blocks=nb k_biotbc2_uv1!(Int32(nt), red.ps, red.pm, tar1, b.tadj, a.u, a.f, b.uv1, lv.r, b.sparams, g, b.sparams)
        finish!(red, nb, red.s, red.m, SLOT_FLUX)
        launch1(k_fixresid2_both!, nt, tar1, b.tadj, a.u, a.f, lv.r, red.s, Int32(SLOT_FLUX), 1f0, b.sparams, g)
        list_norms!(b, b.B, lv.r, SLOT_B_AFTER)
        pflowBC!(a.f, g)
        cfl && cfl_tiled!(lo, hi, red, SLOT_PROJ_CFL, a.f, g)
    end
    fetch!(red)

    r₁ = getsum(red, SLOT_R) - getsum(red, SLOT_B_BEFORE) + getsum(red, SLOT_B_AFTER)
    r∞ = max(getmax(red, SLOT_R), getmax(red, SLOT_B_AFTER))
    lv.x, lv.z = lv.z, lv.x
    a.p = lv.x; b.x = lv.x; p.x = lv.x
    a.σ = lv.z; b.z = lv.z; p.z = lv.z
    @log ", 1, $(r∞*dt), $(r₁*dt), 1\n"
    if r₁ < r₁tol && r∞ < r∞tol
        w == 1 ? (b.streak1 = Int8(3)) : (b.streak2 = Int8(3))
        if cfl
            b.cfl_val = getmax(red, SLOT_PROJ_CFL)
            b.cfl_ready = true
        end
        a.u, a.f = a.f, a.u
        return true, 1, 1, r₁, r∞
    end
    w == 1 ? (b.streak1 = Int8(0)) : (b.streak2 = Int8(0))
    if a.Vzero || (lv.op.Lreg == 1f0 && lv.op.Dreg == -6f0)
        launch_z4(k_resid_biot_tiled!, lo, hi, red.ps, red.ps2, red.pm, lv.r, lv.x, a.u, a.V, lv.op, idt, Val(!a.Vzero); cap=length(red.ps))
    else
        launch(k_resid_biot!, lo, hi, red.ps, red.ps2, red.pm, lv.r, lv.x, a.u, a.V, lv.op, idt, true; cap=length(red.ps))
    end
    return false, 1, 1, r₁, r∞
end

for k in (:k_curl_restrict_u_tiled!, :k_curl_restrict_uc_tiled!, :k_incr_proj_biot!)
    @eval kernel_threads(::typeof($k), ::Val{3}, ext) = ext[1]*ext[2] >= BIG_PLANE ? (32, 8, 1) : threads_for(Val(3))
    @eval shrinkable(::typeof($k)) = true
end
