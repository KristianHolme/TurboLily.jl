# Tiled (sm_80, sm_90+) multigrid, residual, projection, and CFL kernels.

@inline function split_pre_bf(arr, op::Op{3}, gb::Grid{3}, I::NTuple{3,Int32}, iv, q, c_val=0f0)
    g = op.g; n1 = g.n[1]; nx_half = gb.n[1]
    i, j, k = I
    xm_iv = (op.per[1] & (i == Int32(2))) ? nx_half : max(i32, q == Int32(0) ? iv - i32 : iv)
    xp_iv = (op.per[1] & (i == n1 - i32)) ? i32 : min(nx_half, q == Int32(0) ? iv : iv + i32)
    ym_j = (op.per[2] & (j == Int32(2))) ? g.n[2] - i32 : j - i32
    yp_j = (op.per[2] & (j == g.n[2] - i32)) ? Int32(2) : j + i32
    zm_k = (op.per[3] & (k == Int32(2))) ? g.n[3] - i32 : k - i32
    zp_k = (op.per[3] & (k == g.n[3] - i32)) ? Int32(2) : k + i32
    xm = ifelse(!op.per[1] & (i == Int32(2)), 0f0, Float32(@inbounds arr[split_lin(gb, xm_iv, j, k)]))
    xp = ifelse(!op.per[1] & (i == n1 - i32), 0f0, Float32(@inbounds arr[split_lin(gb, xp_iv, j, k)]))
    ym = ifelse(!op.per[2] & (j == Int32(2)), 0f0, Float32(@inbounds arr[split_lin(gb, iv, ym_j, k)]))
    yp = ifelse(!op.per[2] & (j == g.n[2] - i32), 0f0, Float32(@inbounds arr[split_lin(gb, iv, yp_j, k)]))
    zm = ifelse(!op.per[3] & (k == Int32(2)), 0f0, Float32(@inbounds arr[split_lin(gb, iv, j, zm_k)]))
    zp = ifelse(!op.per[3] & (k == g.n[3] - i32), 0f0, Float32(@inbounds arr[split_lin(gb, iv, j, zp_k)]))
    return Pre(I, c_val, (xm, ym, zm), (xp, yp, zp))
end

function launch_z4(k::K, lo::NTuple{3,<:Integer}, hi::NTuple{3,<:Integer}, args...; cap=typemax(Int)) where K
    ext = hi .- lo .+ 1
    any(ext .<= 0) && return 0
    bl = (cld(ext[1], 32), cld(ext[2], 8), cld(ext[3], 4))
    nb = prod(bl)
    nb <= cap || throw(ArgumentError("$k needs $nb blocks, there is room for $cap"))
    @cuda threads=(32, 8, 1) blocks=bl k(Int32.(lo), Int32.(hi), args...)
    return nb
end

function launch_z8(k::K, lo::NTuple{3,<:Integer}, hi::NTuple{3,<:Integer}, args...; cap=typemax(Int)) where K
    ext = hi .- lo .+ 1
    any(ext .<= 0) && return 0
    bl = (cld(ext[1], 32), cld(ext[2], 8), cld(ext[3], 8))
    nb = prod(bl)
    nb <= cap || throw(ArgumentError("$k needs $nb blocks, there is room for $cap"))
    @cuda threads=(32, 8, 1) blocks=bl k(Int32.(lo), Int32.(hi), args...)
    return nb
end

# Vectorized Float16x2 (32-bit LDG/STG + warp-shared cx, c[1] == true, n1-2 == 2*gb.n[1]) level-1 prolongation.
function k_prol_dz_sp2x_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32},
                                ϵb2, ϵb, ϵr2, rb2, rr2, regb2, regr2,
                                cx, gc::Grid{3}, c::Per, r, op::Op{3}, gb::Grid{3}, scd, ::Val{PDL}) where PDL
    t = tid3()
    iv2 = lo[1] + t[1] - i32; j = lo[2] + t[2] - i32; k = lo[3] + t[3] - i32
    (j <= hi[2]) & (k <= hi[3]) || return nothing
    nx2 = hi[1]
    ok = iv2 <= nx2
    mask = vote_ballot_sync(0xffffffff, ok)
    ok || return nothing
    PDL && pdl_wait()

    sc = @inbounds scd[1]; isc = @inbounds scd[2]
    g = op.g; per = op.per; n2 = g.n[2]; n3 = g.n[3]
    nx_half = gb.n[1]
    qb = (j + k) & i32; qr = i32 - qb

    s2_v = gb.s[2] >> i32; s3_v = gb.s[3] >> i32
    lb2 = i32 + (iv2 - i32) + (j - i32) * s2_v + (k - i32) * s3_v

    ym_j = (per[2] & (j == Int32(2))) ? n2 - i32 : j - i32
    yp_j = (per[2] & (j == n2 - i32)) ? Int32(2) : j + i32
    zm_k = (per[3] & (k == Int32(2))) ? n3 - i32 : k - i32
    zp_k = (per[3] & (k == n3 - i32)) ? Int32(2) : k + i32

    fgb_p = @inbounds regb2[lb2]
    fgr_p = @inbounds regr2[lb2]
    eb_p  = @inbounds ϵb2[lb2]
    ym_p  = @inbounds ϵb2[i32 + (iv2 - i32) + (ym_j - i32) * s2_v + (k - i32) * s3_v]
    yp_p  = @inbounds ϵb2[i32 + (iv2 - i32) + (yp_j - i32) * s2_v + (k - i32) * s3_v]
    zm_p  = @inbounds ϵb2[i32 + (iv2 - i32) + (j - i32) * s2_v + (zm_k - i32) * s3_v]
    zp_p  = @inbounds ϵb2[i32 + (iv2 - i32) + (j - i32) * s2_v + (zp_k - i32) * s3_v]

    # Fine r loads: 4 consecutive floats [4*iv2 - 2 .. 4*iv2 + 1]
    i_ev0 = Int32(4) * iv2 - Int32(2)
    l_f0 = lin(g, (i_ev0, j, k))
    r0 = @inbounds r[l_f0]
    r1 = @inbounds r[l_f0 + i32]
    r2 = @inbounds r[l_f0 + Int32(2)]
    r3 = @inbounds r[l_f0 + Int32(3)]

    # Coarse cx loads for ic0 = 2*iv2 and ic1 = 2*iv2 + 1 (since c[1] == true)
    jc = c[2] ? (j + Int32(2)) >> i32 : j
    kc = c[3] ? (k + Int32(2)) >> i32 : k
    ic0 = Int32(2) * iv2; ic1 = ic0 + i32
    lc0 = lin(gc, (ic0, jc, kc)); lc1 = lc0 + i32
    cc0 = @inbounds cx[lc0]; cc1 = @inbounds cx[lc1]

    d2m0, d2p0 = coarse_d1(cx, gc, (ic0, jc, kc), lc0, j, 2, c[2], per, cc0)
    d2m1, d2p1 = coarse_d1(cx, gc, (ic1, jc, kc), lc1, j, 2, c[2], per, cc1)
    d3m0, d3p0 = coarse_d1(cx, gc, (ic0, jc, kc), lc0, k, 3, c[3], per, cc0)
    d3m1, d3p1 = coarse_d1(cx, gc, (ic1, jc, kc), lc1, k, 3, c[3], per, cc1)

    # Shuffle cx across warp lanes for left neighbor of ic0 and right neighbor of ic1
    cx_up = shfl_up_sync(mask, cc1, Int32(1))
    cx_dn = shfl_down_sync(mask, cc0, Int32(1))
    cx_m = if (threadIdx().x == i32) | (iv2 == i32)
        @inbounds cx[nbm(gc, (ic0, jc, kc), lc0, 1, per)]
    else
        cx_up
    end
    cx_p = if (threadIdx().x == Int32(32)) | (iv2 == nx2)
        @inbounds cx[nbp(gc, (ic1, jc, kc), lc1, 1, per)]
    else
        cx_dn
    end
    dx_ev0 = cx_m - cc0
    dx_od0 = cc1 - cc0
    dx_ev1 = cc0 - cc1
    dx_od1 = cx_p - cc1

    # Red cell ϵb neighbors via shuffle (using qr)
    eb0_f = Float32(eb_p[1]); eb1_f = Float32(eb_p[2])
    nb_up = shfl_up_sync(mask, eb1_f, Int32(1))
    nb_dn = shfl_down_sync(mask, eb0_f, Int32(1))
    iv0 = Int32(2) * iv2 - i32; iv1 = Int32(2) * iv2

    xm_r0 = if (!per[1] & (qr == Int32(0)) & (iv2 == i32))
        0f0
    elseif qr == Int32(0)
        if iv2 == i32
            Float32(@inbounds ϵb[split_lin(gb, nx_half, j, k)])
        elseif threadIdx().x == i32
            Float32(@inbounds ϵb[split_lin(gb, iv0 - i32, j, k)])
        else
            nb_up
        end
    else
        eb0_f
    end
    xp_r1 = if (!per[1] & (qr == i32) & (iv2 == nx2))
        0f0
    elseif qr == i32
        if iv2 == nx2
            Float32(@inbounds ϵb[split_lin(gb, i32, j, k)])
        elseif (threadIdx().x == Int32(32)) | (iv2 == nx2)
            Float32(@inbounds ϵb[split_lin(gb, iv1 + i32, j, k)])
        else
            nb_dn
        end
    else
        eb1_f
    end
    xp_r0 = qr == Int32(0) ? eb0_f : eb1_f
    xm_r1 = qr == Int32(0) ? eb0_f : eb1_f

    zy_lo = !per[2] & (j == Int32(2)); zy_hi = !per[2] & (j == n2 - i32)
    zz_lo = !per[3] & (k == Int32(2)); zz_hi = !per[3] & (k == n3 - i32)
    ym0 = ifelse(zy_lo, 0f0, Float32(ym_p[1])); ym1 = ifelse(zy_lo, 0f0, Float32(ym_p[2]))
    yp0 = ifelse(zy_hi, 0f0, Float32(yp_p[1])); yp1 = ifelse(zy_hi, 0f0, Float32(yp_p[2]))
    zm0 = ifelse(zz_lo, 0f0, Float32(zm_p[1])); zm1 = ifelse(zz_lo, 0f0, Float32(zm_p[2]))
    zp0 = ifelse(zz_hi, 0f0, Float32(zp_p[1])); zp1 = ifelse(zz_hi, 0f0, Float32(zp_p[2]))

    rb_0_in = qb == Int32(0) ? r0 : r1; rr_0_in = qb == Int32(0) ? r1 : r0
    rb_1_in = qb == Int32(0) ? r2 : r3; rr_1_in = qb == Int32(0) ? r3 : r2

    fb0 = fgb_p[1]; fb1 = fgb_p[2]; fr0 = fgr_p[1]; fr1 = fgr_p[2]
    allreg = ((fb0 & fb1 & fr0 & fr1) & 0x01) != 0x00

    dx_b0 = qb == Int32(0) ? dx_ev0 : dx_od0; dx_r0 = qr == Int32(0) ? dx_ev0 : dx_od0
    dx_b1 = qb == Int32(0) ? dx_ev1 : dx_od1; dx_r1 = qr == Int32(0) ? dx_ev1 : dx_od1

    if allreg
        ap_b0 = op.Lreg * (dx_b0 + d2m0 + d2p0 + d3m0 + d3p0)
        ap_b1 = op.Lreg * (dx_b1 + d2m1 + d2p1 + d3m1 + d3p1)
        ap_r0 = op.Lreg * (dx_r0 + d2m0 + d2p0 + d3m0 + d3p0)
        ap_r1 = op.Lreg * (dx_r1 + d2m1 + d2p1 + d3m1 + d3p1)
        vb0 = rb_0_in - ap_b0; vb1 = rb_1_in - ap_b1
        rt0 = rr_0_in - ap_r0; rt1 = rr_1_in - ap_r1
        er0 = (rt0 - isc * (op.Lreg * (xm_r0 + xp_r0 + ym0 + yp0 + zm0 + zp0))) * op.iDreg
        er1 = (rt1 - isc * (op.Lreg * (xm_r1 + xp_r1 + ym1 + yp1 + zm1 + zp1))) * op.iDreg
    else
        ib0 = i_ev0 + qb; ib1 = i_ev0 + Int32(2) + qb
        ir0 = i_ev0 + qr; ir1 = i_ev0 + Int32(2) + qr
        Ib0 = (ib0, j, k); Ib1 = (ib1, j, k); Ir0 = (ir0, j, k); Ir1 = (ir1, j, k)
        lbf0 = lin(g, Ib0); lbf1 = lin(g, Ib1); lrf0 = lin(g, Ir0); lrf1 = lin(g, Ir1)
        ob0 = withflag(op, fb0); ob1 = withflag(op, fb1)
        orr0 = withflag(op, fr0); orr1 = withflag(op, fr1)
        dm_b0 = (dx_b0, d2m0, d3m0); dp_b0 = (0f0, d2p0, d3p0)
        dm_b1 = (dx_b1, d2m1, d3m1); dp_b1 = (0f0, d2p1, d3p1)
        dm_r0 = (dx_r0, d2m0, d3m0); dp_r0 = (0f0, d2p0, d3p0)
        dm_r1 = (dx_r1, d2m1, d3m1); dp_r1 = (0f0, d2p1, d3p1)
        ap_b0 = isreg(ob0, lbf0) ? op.Lreg * aprol_regsum(dm_b0, dp_b0) : aprol_irreg(ob0, Ib0, lbf0, c, dm_b0, dp_b0)
        ap_b1 = isreg(ob1, lbf1) ? op.Lreg * aprol_regsum(dm_b1, dp_b1) : aprol_irreg(ob1, Ib1, lbf1, c, dm_b1, dp_b1)
        ap_r0 = isreg(orr0, lrf0) ? op.Lreg * aprol_regsum(dm_r0, dp_r0) : aprol_irreg(orr0, Ir0, lrf0, c, dm_r0, dp_r0)
        ap_r1 = isreg(orr1, lrf1) ? op.Lreg * aprol_regsum(dm_r1, dp_r1) : aprol_irreg(orr1, Ir1, lrf1, c, dm_r1, dp_r1)
        vb0 = rb_0_in - ap_b0; vb1 = rb_1_in - ap_b1
        rt0 = rr_0_in - ap_r0; rt1 = rr_1_in - ap_r1
        pe0 = Pre(Ir0, 0f0, (xm_r0, ym0, zm0), (xp_r0, yp0, zp0))
        pe1 = Pre(Ir1, 0f0, (xm_r1, ym1, zm1), (xp_r1, yp1, zp1))
        reg0 = isreg(orr0, lrf0); reg1 = isreg(orr1, lrf1)
        od0 = reg0 ? op.Lreg * pre_odsum(pe0) : offdiag_f(orr0, Ir0, lrf0, pe0)
        od1 = reg1 ? op.Lreg * pre_odsum(pe1) : offdiag_f(orr1, Ir1, lrf1, pe1)
        iD0 = reg0 ? op.iDreg : @inbounds(op.iD[lrf0])
        iD1 = reg1 ? op.iDreg : @inbounds(op.iD[lrf1])
        er0 = (rt0 - isc * od0) * iD0
        er1 = (rt1 - isc * od1) * iD1
    end
    @inbounds rb2[lb2] = (pack16(vb0, sc), pack16(vb1, sc))
    @inbounds rr2[lb2] = (pack16(rt0, sc), pack16(rt1, sc))
    @inbounds ϵr2[lb2] = (pack16(er0, sc), pack16(er1, sc))
    PDL && pdl_launch_dependents()
    return nothing
end

@inline function launch_prol_dz_sp_tiled!(ϵb, ϵr, rb, rr, regb, regr, cx, gc::Grid{3}, c::Per, r, op::Op{3}, gb::Grid{3}, scd, pdl::Bool=false)
    slo, shi = split_range(op.g, gb)
    if c[1] && iseven(gb.n[1]) && (Int(op.g.n[1]) - 2 == 2 * Int(gb.n[1]))
        shi2 = (shi[1] >> 1, shi[2], shi[3])
        launch(k_prol_dz_sp2x_tiled!, slo, shi2,
               reinterpret(NTuple{2,Float16}, ϵb), ϵb,
               reinterpret(NTuple{2,Float16}, ϵr),
               reinterpret(NTuple{2,Float16}, rb), reinterpret(NTuple{2,Float16}, rr),
               reinterpret(NTuple{2,UInt8}, regb), reinterpret(NTuple{2,UInt8}, regr),
               cx, gc, c, r, op, gb, scd, Val(pdl); pdl=pdl)
    else
        launch(k_prol_dz_sp_tiled!, slo, shi, ϵb, ϵr, rb, rr, regb, regr, cx, gc, c, r, op, gb, scd, Val(pdl); pdl=pdl)
    end
    return nothing
end

# Single-wave upfront-load level-1 prolongation + first red GS sweep (deduplicates `cx` per pair when `c[1]`).
function k_prol_dz_sp_tiled!(lo, hi, ϵb, ϵr, rb, rr, regb, regr, cx, gc::Grid{3}, c::Per,
                               r, op::Op{3}, gb::Grid{3}, scd, ::Val{PDL}) where PDL
    Iv, ok = cellidx(lo, hi); ok || return
    PDL && pdl_wait()
    sc = @inbounds scd[1]; isc = @inbounds scd[2]
    g = op.g; n1 = g.n[1]; iv = Iv[1]; j = Iv[2]; k = Iv[3]
    lb = split_lin(gb, Iv)
    qb = (j + k) & i32; qr = i32 - qb
    ib = Int32(2) * iv + qb; ir = Int32(2) * iv + qr
    okb = ib <= n1 - i32; okr = ir <= n1 - i32
    Ib = (ib, j, k); Ir = (ir, j, k)
    Ib_c = (min(ib, n1 - i32), j, k); Ir_c = (min(ir, n1 - i32), j, k)
    lb_f = lin(g, Ib_c); lr_f = lin(g, Ir_c)

    fb = @inbounds regb[lb]
    fr = @inbounds regr[lb]
    if c[1]
        Ic_p = (iv + i32, c[2] ? (j + Int32(2)) ÷ Int32(2) : j, c[3] ? (k + Int32(2)) ÷ Int32(2) : k)
        lc_p = lin(gc, Ic_p)
        cc_p = @inbounds cx[lc_p]
        d2m_p, d2p_p = coarse_d1(cx, gc, Ic_p, lc_p, j, 2, c[2], op.per, cc_p)
        d3m_p, d3p_p = coarse_d1(cx, gc, Ic_p, lc_p, k, 3, c[3], op.per, cc_p)
        dx_ev = (Int32(2) * iv <= n1 - i32) ? (@inbounds(cx[nbm(gc, Ic_p, lc_p, 1, op.per)]) - cc_p) : 0f0
        dx_od = (Int32(2) * iv + i32 <= n1 - i32) ? (@inbounds(cx[nbp(gc, Ic_p, lc_p, 1, op.per)]) - cc_p) : 0f0
    else
        Icb = down(Ib_c, c); lcb = lin(gc, Icb)
        dm_b0, dp_b0 = aprol_terms(cx, gc, c, op.per, Ib_c, Icb, lcb, @inbounds(cx[lcb]))
        Icr = down(Ir_c, c); lcr = lin(gc, Icr)
        dm_r0, dp_r0 = aprol_terms(cx, gc, c, op.per, Ir_c, Icr, lcr, @inbounds(cx[lcr]))
    end
    r_b = okb ? @inbounds(r[lb_f]) : 0f0
    r_r = okr ? @inbounds(r[lr_f]) : 0f0
    pe = split_pre_bf(ϵb, op, gb, Ir_c, iv, qr)

    if okb
        dm_b = c[1] ? (qb == Int32(0) ? dx_ev : dx_od, d2m_p, d3m_p) : dm_b0
        dp_b = c[1] ? (0f0, d2p_p, d3p_p) : dp_b0
        ob = withflag(op, fb)
        ap_b = isreg(ob, lb_f) ? op.Lreg * aprol_regsum(dm_b, dp_b) : aprol_irreg(ob, Ib, lb_f, c, dm_b, dp_b)
        @inbounds rb[lb] = pack16(r_b - ap_b, sc)
    end
    if okr
        dm_r = c[1] ? (qr == Int32(0) ? dx_ev : dx_od, d2m_p, d3m_p) : dm_r0
        dp_r = c[1] ? (0f0, d2p_p, d3p_p) : dp_r0
        orr = withflag(op, fr)
        reg = isreg(orr, lr_f)
        ap_r = reg ? op.Lreg * aprol_regsum(dm_r, dp_r) : aprol_irreg(orr, Ir, lr_f, c, dm_r, dp_r)
        rt = r_r - ap_r
        od = reg ? op.Lreg * pre_odsum(pe) : offdiag_f(orr, Ir, lr_f, pe)
        iD = reg ? op.iDreg : @inbounds(op.iD[lr_f])
        @inbounds rr[lb] = pack16(rt, sc)
        @inbounds ϵr[lb] = pack16((rt - isc * od) * iD, sc)
    end
    PDL && pdl_launch_dependents()
    return nothing
end

# Single-wave upfront-load RBGS half sweep on split Float16 buffers.
function k_vgs_sp_tiled!(lo, hi, outc, inc, rc, regc, op::Op{3}, gb::Grid{3}, k0::Int32, ::Val{PDL}) where PDL
    Iv, ok = cellidx(lo, hi); ok || return
    g = op.g; iv = Iv[1]
    q = (Iv[2] + Iv[3] + k0 - i32) & i32
    i = Int32(2) * iv + q
    i <= g.n[1] - i32 || return
    PDL && pdl_wait()
    I = (i, Iv[2], Iv[3]); l = lin(g, I)
    lb = split_lin(gb, Iv)
    rval = Float32(@inbounds rc[lb])
    flag = @inbounds regc[lb]
    pe = split_pre_bf(inc, op, gb, I, iv, q)
    o = withflag(op, flag)
    od = isreg(o, l) ? op.Lreg * pre_odsum(pe) : offdiag_f(o, I, l, pe)
    @inbounds outc[lb] = pack16((rval - od) * getiD(o, l), 1f0)
    PDL && pdl_launch_dependents()
    return nothing
end

# Vectorized Float16x2 (32-bit LDG/STG) RBGS half sweep on split buffers (`iseven(gb.n[1]) && n1-2 == 2*gb.n[1]`).
function k_vgs_sp2x_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, outc2, inc2, inc, rc2, regc2, op::Op{3}, gb::Grid{3}, k0::Int32, ::Val{PDL}) where PDL
    t = tid3()
    iv2 = lo[1] + t[1] - i32; j = lo[2] + t[2] - i32; k = lo[3] + t[3] - i32
    (j <= hi[2]) & (k <= hi[3]) || return nothing
    nx2 = hi[1]
    ok = iv2 <= nx2
    mask = vote_ballot_sync(0xffffffff, ok)
    ok || return nothing
    PDL && pdl_wait()

    nx_half = gb.n[1]
    g = op.g; per = op.per; n2 = g.n[2]; n3 = g.n[3]
    q = (j + k + k0 - i32) & i32

    s2_v = gb.s[2] >> i32; s3_v = gb.s[3] >> i32
    lb2 = i32 + (iv2 - i32) + (j - i32) * s2_v + (k - i32) * s3_v

    ym_j = (per[2] & (j == Int32(2))) ? n2 - i32 : j - i32
    yp_j = (per[2] & (j == n2 - i32)) ? Int32(2) : j + i32
    zm_k = (per[3] & (k == Int32(2))) ? n3 - i32 : k - i32
    zp_k = (per[3] & (k == n3 - i32)) ? Int32(2) : k + i32

    r_p   = @inbounds rc2[lb2]
    fg_p  = @inbounds regc2[lb2]
    c_p   = @inbounds inc2[lb2]
    ym_p  = @inbounds inc2[i32 + (iv2 - i32) + (ym_j - i32) * s2_v + (k - i32) * s3_v]
    yp_p  = @inbounds inc2[i32 + (iv2 - i32) + (yp_j - i32) * s2_v + (k - i32) * s3_v]
    zm_p  = @inbounds inc2[i32 + (iv2 - i32) + (j - i32) * s2_v + (zm_k - i32) * s3_v]
    zp_p  = @inbounds inc2[i32 + (iv2 - i32) + (j - i32) * s2_v + (zp_k - i32) * s3_v]

    iv0 = Int32(2) * iv2 - i32
    iv1 = Int32(2) * iv2

    c0_f = Float32(c_p[1]); c1_f = Float32(c_p[2])
    nb_up = shfl_up_sync(mask, c1_f, Int32(1))
    nb_dn = shfl_down_sync(mask, c0_f, Int32(1))

    xm_0 = if (!per[1] & (q == Int32(0)) & (iv2 == i32))
        0f0
    elseif q == Int32(0)
        if iv2 == i32
            Float32(@inbounds inc[split_lin(gb, nx_half, j, k)])
        elseif threadIdx().x == i32
            Float32(@inbounds inc[split_lin(gb, iv0 - i32, j, k)])
        else
            nb_up
        end
    else
        c0_f
    end

    xp_1 = if (!per[1] & (q == i32) & (iv2 == nx2))
        0f0
    elseif q == i32
        if iv2 == nx2
            Float32(@inbounds inc[split_lin(gb, i32, j, k)])
        elseif (threadIdx().x == Int32(32)) | (iv2 == nx2)
            Float32(@inbounds inc[split_lin(gb, iv1 + i32, j, k)])
        else
            nb_dn
        end
    else
        c1_f
    end

    zy_lo = !per[2] & (j == Int32(2))
    zy_hi = !per[2] & (j == n2 - i32)
    zz_lo = !per[3] & (k == Int32(2))
    zz_hi = !per[3] & (k == n3 - i32)

    ym0 = ifelse(zy_lo, 0f0, Float32(ym_p[1])); ym1 = ifelse(zy_lo, 0f0, Float32(ym_p[2]))
    yp0 = ifelse(zy_hi, 0f0, Float32(yp_p[1])); yp1 = ifelse(zy_hi, 0f0, Float32(yp_p[2]))
    zm0 = ifelse(zz_lo, 0f0, Float32(zm_p[1])); zm1 = ifelse(zz_lo, 0f0, Float32(zm_p[2]))
    zp0 = ifelse(zz_hi, 0f0, Float32(zp_p[1])); zp1 = ifelse(zz_hi, 0f0, Float32(zp_p[2]))

    xp_0 = q == Int32(0) ? c0_f : c1_f
    xm_1 = q == Int32(0) ? c0_f : c1_f

    f0 = fg_p[1]; f1 = fg_p[2]
    if ((f0 & f1) & 0x01) != 0x00
        v0 = (Float32(r_p[1]) - op.Lreg * (xm_0 + xp_0 + ym0 + yp0 + zm0 + zp0)) * op.iDreg
        v1 = (Float32(r_p[2]) - op.Lreg * (xm_1 + xp_1 + ym1 + yp1 + zm1 + zp1)) * op.iDreg
    else
        i0 = Int32(2) * iv0 + q; i1 = Int32(2) * iv1 + q
        I0 = (i0, j, k); I1 = (i1, j, k)
        l0 = lin(g, I0); l1 = lin(g, I1)
        o0 = withflag(op, f0); o1 = withflag(op, f1)
        pe0 = Pre(I0, 0f0, (xm_0, ym0, zm0), (xp_0, yp0, zp0))
        pe1 = Pre(I1, 0f0, (xm_1, ym1, zm1), (xp_1, yp1, zp1))
        od0 = isreg(o0, l0) ? op.Lreg * pre_odsum(pe0) : offdiag_f(o0, I0, l0, pe0)
        od1 = isreg(o1, l1) ? op.Lreg * pre_odsum(pe1) : offdiag_f(o1, I1, l1, pe1)
        v0 = (Float32(r_p[1]) - od0) * getiD(o0, l0)
        v1 = (Float32(r_p[2]) - od1) * getiD(o1, l1)
    end
    @inbounds outc2[lb2] = (pack16(v0, 1f0), pack16(v1, 1f0))
    PDL && pdl_launch_dependents()
    return nothing
end

# Vectorized Float16x4 (64-bit LDG/STG + warp-shuffle) RBGS half sweep on split buffers (`gb.n[1] & 3 == 0`).
function k_vgs_sp4x_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, outc4, inc4, inc, rc4, regc4, op::Op{3}, gb::Grid{3}, k0::Int32, ::Val{PDL}) where PDL
    t = tid3()
    iv4 = lo[1] + t[1] - i32; j = lo[2] + t[2] - i32; k = lo[3] + t[3] - i32
    (j <= hi[2]) & (k <= hi[3]) || return nothing
    nx4 = hi[1]
    ok = iv4 <= nx4
    mask = vote_ballot_sync(0xffffffff, ok)
    ok || return nothing
    PDL && pdl_wait()

    nx_half = gb.n[1]
    g = op.g; per = op.per; n2 = g.n[2]; n3 = g.n[3]
    q = (j + k + k0 - i32) & i32

    s2_v = gb.s[2] >> Int32(2); s3_v = gb.s[3] >> Int32(2)
    lb4 = i32 + (iv4 - i32) + (j - i32) * s2_v + (k - i32) * s3_v

    ym_j = (per[2] & (j == Int32(2))) ? n2 - i32 : j - i32
    yp_j = (per[2] & (j == n2 - i32)) ? Int32(2) : j + i32
    zm_k = (per[3] & (k == Int32(2))) ? n3 - i32 : k - i32
    zp_k = (per[3] & (k == n3 - i32)) ? Int32(2) : k + i32

    r_p   = @inbounds rc4[lb4]
    fg_p  = @inbounds regc4[lb4]
    c_p   = @inbounds inc4[lb4]
    ym_p  = @inbounds inc4[i32 + (iv4 - i32) + (ym_j - i32) * s2_v + (k - i32) * s3_v]
    yp_p  = @inbounds inc4[i32 + (iv4 - i32) + (yp_j - i32) * s2_v + (k - i32) * s3_v]
    zm_p  = @inbounds inc4[i32 + (iv4 - i32) + (j - i32) * s2_v + (zm_k - i32) * s3_v]
    zp_p  = @inbounds inc4[i32 + (iv4 - i32) + (j - i32) * s2_v + (zp_k - i32) * s3_v]

    iv0 = Int32(4) * (iv4 - i32) + i32
    iv3 = Int32(4) * iv4

    c0_f = Float32(c_p[1]); c1_f = Float32(c_p[2]); c2_f = Float32(c_p[3]); c3_f = Float32(c_p[4])
    nb_up = shfl_up_sync(mask, c3_f, Int32(1))
    nb_dn = shfl_down_sync(mask, c0_f, Int32(1))

    xm_0 = if (!per[1] & (q == Int32(0)) & (iv4 == i32))
        0f0
    elseif q == Int32(0)
        if iv4 == i32
            Float32(@inbounds inc[split_lin(gb, nx_half, j, k)])
        elseif threadIdx().x == i32
            Float32(@inbounds inc[split_lin(gb, iv0 - i32, j, k)])
        else
            nb_up
        end
    else
        c0_f
    end
    xp_3 = if (!per[1] & (q == i32) & (iv4 == nx4))
        0f0
    elseif q == i32
        if iv4 == nx4
            Float32(@inbounds inc[split_lin(gb, i32, j, k)])
        elseif (threadIdx().x == Int32(32)) | (iv4 == nx4)
            Float32(@inbounds inc[split_lin(gb, iv3 + i32, j, k)])
        else
            nb_dn
        end
    else
        c3_f
    end

    zy_lo = !per[2] & (j == Int32(2)); zy_hi = !per[2] & (j == n2 - i32)
    zz_lo = !per[3] & (k == Int32(2)); zz_hi = !per[3] & (k == n3 - i32)
    ym0 = ifelse(zy_lo, 0f0, Float32(ym_p[1])); ym1 = ifelse(zy_lo, 0f0, Float32(ym_p[2]))
    ym2 = ifelse(zy_lo, 0f0, Float32(ym_p[3])); ym3 = ifelse(zy_lo, 0f0, Float32(ym_p[4]))
    yp0 = ifelse(zy_hi, 0f0, Float32(yp_p[1])); yp1 = ifelse(zy_hi, 0f0, Float32(yp_p[2]))
    yp2 = ifelse(zy_hi, 0f0, Float32(yp_p[3])); yp3 = ifelse(zy_hi, 0f0, Float32(yp_p[4]))
    zm0 = ifelse(zz_lo, 0f0, Float32(zm_p[1])); zm1 = ifelse(zz_lo, 0f0, Float32(zm_p[2]))
    zm2 = ifelse(zz_lo, 0f0, Float32(zm_p[3])); zm3 = ifelse(zz_lo, 0f0, Float32(zm_p[4]))
    zp0 = ifelse(zz_hi, 0f0, Float32(zp_p[1])); zp1 = ifelse(zz_hi, 0f0, Float32(zp_p[2]))
    zp2 = ifelse(zz_hi, 0f0, Float32(zp_p[3])); zp3 = ifelse(zz_hi, 0f0, Float32(zp_p[4]))

    xp_0 = q == Int32(0) ? c0_f : c1_f
    xm_1 = q == Int32(0) ? c0_f : c1_f
    xp_1 = q == Int32(0) ? c1_f : c2_f
    xm_2 = q == Int32(0) ? c1_f : c2_f
    xp_2 = q == Int32(0) ? c2_f : c3_f
    xm_3 = q == Int32(0) ? c2_f : c3_f

    f0 = fg_p[1]; f1 = fg_p[2]; f2 = fg_p[3]; f3 = fg_p[4]
    if ((f0 & f1 & f2 & f3) & 0x01) != 0x00
        v0 = (Float32(r_p[1]) - op.Lreg * (xm_0 + xp_0 + ym0 + yp0 + zm0 + zp0)) * op.iDreg
        v1 = (Float32(r_p[2]) - op.Lreg * (xm_1 + xp_1 + ym1 + yp1 + zm1 + zp1)) * op.iDreg
        v2 = (Float32(r_p[3]) - op.Lreg * (xm_2 + xp_2 + ym2 + yp2 + zm2 + zp2)) * op.iDreg
        v3 = (Float32(r_p[4]) - op.Lreg * (xm_3 + xp_3 + ym3 + yp3 + zm3 + zp3)) * op.iDreg
    else
        I0 = (Int32(2) * iv0 + q, j, k); l0 = lin(g, I0); o0 = withflag(op, f0)
        pe0 = Pre(I0, 0f0, (xm_0, ym0, zm0), (xp_0, yp0, zp0))
        v0 = (Float32(r_p[1]) - (isreg(o0, l0) ? op.Lreg * pre_odsum(pe0) : offdiag_f(o0, I0, l0, pe0))) * getiD(o0, l0)
        I1 = (Int32(2) * (iv0 + i32) + q, j, k); l1 = lin(g, I1); o1 = withflag(op, f1)
        pe1 = Pre(I1, 0f0, (xm_1, ym1, zm1), (xp_1, yp1, zp1))
        v1 = (Float32(r_p[2]) - (isreg(o1, l1) ? op.Lreg * pre_odsum(pe1) : offdiag_f(o1, I1, l1, pe1))) * getiD(o1, l1)
        I2 = (Int32(2) * (iv0 + Int32(2)) + q, j, k); l2 = lin(g, I2); o2 = withflag(op, f2)
        pe2 = Pre(I2, 0f0, (xm_2, ym2, zm2), (xp_2, yp2, zp2))
        v2 = (Float32(r_p[3]) - (isreg(o2, l2) ? op.Lreg * pre_odsum(pe2) : offdiag_f(o2, I2, l2, pe2))) * getiD(o2, l2)
        I3 = (Int32(2) * iv3 + q, j, k); l3 = lin(g, I3); o3 = withflag(op, f3)
        pe3 = Pre(I3, 0f0, (xm_3, ym3, zm3), (xp_3, yp3, zp3))
        v3 = (Float32(r_p[4]) - (isreg(o3, l3) ? op.Lreg * pre_odsum(pe3) : offdiag_f(o3, I3, l3, pe3))) * getiD(o3, l3)
    end
    @inbounds outc4[lb4] = (pack16(v0, 1f0), pack16(v1, 1f0), pack16(v2, 1f0), pack16(v3, 1f0))
    PDL && pdl_launch_dependents()
    return nothing
end

@inline function launch_vgs_sp_tiled!(outc, inc, rc, regc, op::Op{3}, gb::Grid{3}, k0::Int32, pdl::Bool=false)
    slo, shi = split_range(op.g, gb)
    if gb.n[1] >= 128 && (gb.n[1] & 3 == 0) && (Int(op.g.n[1]) - 2 == 2 * Int(gb.n[1])) && (op.per[1] || is_sm90())
        shi4 = (shi[1] >> 2, shi[2], shi[3])
        launch(k_vgs_sp4x_tiled!, slo, shi4,
               reinterpret(NTuple{4,Float16}, outc), reinterpret(NTuple{4,Float16}, inc),
               inc, reinterpret(NTuple{4,Float16}, rc), reinterpret(NTuple{4,UInt8}, regc),
               op, gb, k0, Val(pdl); pdl=pdl)
    elseif iseven(gb.n[1]) && (Int(op.g.n[1]) - 2 == 2 * Int(gb.n[1]))
        shi2 = (shi[1] >> 1, shi[2], shi[3])
        launch(k_vgs_sp2x_tiled!, slo, shi2,
               reinterpret(NTuple{2,Float16}, outc), reinterpret(NTuple{2,Float16}, inc),
               inc, reinterpret(NTuple{2,Float16}, rc), reinterpret(NTuple{2,UInt8}, regc),
               op, gb, k0, Val(pdl); pdl=pdl)
    else
        launch(k_vgs_sp_tiled!, slo, shi, outc, inc, rc, regc, op, gb, k0, Val(pdl); pdl=pdl)
    end
    return nothing
end

# 16-load shared-internal-black coarse restriction (branch-free neighbour loads).
function k_restrict_rb_sp_tiled!(lo, hi, rc, cx, gc::Grid{3}, ϵb, regr, op::Op{3}, gb::Grid{3}, scd)
    Ic, ok = cellidx(lo, hi); ok || return
    isc = @inbounds scd[2]
    gf = op.g; per = op.per; nx_half = gb.n[1]; n2, n3 = gf.n[2], gf.n[3]
    ic, jc, kc = Ic
    iv = ic - i32
    j0 = Int32(2) * jc - Int32(2); j1 = j0 + i32
    k0 = Int32(2) * kc - Int32(2); k1 = k0 + i32

    prev_iv = (per[1] & (iv == i32)) ? nx_half : max(i32, iv - i32)
    next_iv = (per[1] & (iv == nx_half)) ? i32 : min(nx_half, iv + i32)
    ym_j0 = (per[2] & (j0 == Int32(2))) ? n2 - i32 : j0 - i32
    yp_j1 = (per[2] & (j1 == n2 - i32)) ? Int32(2) : j1 + i32
    zm_k0 = (per[3] & (k0 == Int32(2))) ? n3 - i32 : k0 - i32
    zp_k1 = (per[3] & (k1 == n3 - i32)) ? Int32(2) : k1 + i32

    zx_lo = !per[1] & (iv == i32)
    zx_hi = !per[1] & (iv == nx_half)
    zy_lo = !per[2] & (j0 == Int32(2))
    zy_hi = !per[2] & (j1 == n2 - i32)
    zz_lo = !per[3] & (k0 == Int32(2))
    zz_hi = !per[3] & (k1 == n3 - i32)

    lb00 = split_lin(gb, iv, j0, k0); lb10 = split_lin(gb, iv, j1, k0)
    lb01 = split_lin(gb, iv, j0, k1); lb11 = split_lin(gb, iv, j1, k1)
    b00 = Float32(@inbounds ϵb[lb00]); b10 = Float32(@inbounds ϵb[lb10])
    b01 = Float32(@inbounds ϵb[lb01]); b11 = Float32(@inbounds ϵb[lb11])
    f00 = @inbounds regr[lb00]; f10 = @inbounds regr[lb10]
    f01 = @inbounds regr[lb01]; f11 = @inbounds regr[lb11]

    ex_00  = ifelse(zx_hi, 0f0, Float32(@inbounds ϵb[split_lin(gb, next_iv, j0, k0)]))
    eym_00 = ifelse(zy_lo, 0f0, Float32(@inbounds ϵb[split_lin(gb, iv, ym_j0, k0)]))
    ezm_00 = ifelse(zz_lo, 0f0, Float32(@inbounds ϵb[split_lin(gb, iv, j0, zm_k0)]))

    ex_10  = ifelse(zx_lo, 0f0, Float32(@inbounds ϵb[split_lin(gb, prev_iv, j1, k0)]))
    eyp_10 = ifelse(zy_hi, 0f0, Float32(@inbounds ϵb[split_lin(gb, iv, yp_j1, k0)]))
    ezm_10 = ifelse(zz_lo, 0f0, Float32(@inbounds ϵb[split_lin(gb, iv, j1, zm_k0)]))

    ex_01  = ifelse(zx_lo, 0f0, Float32(@inbounds ϵb[split_lin(gb, prev_iv, j0, k1)]))
    eym_01 = ifelse(zy_lo, 0f0, Float32(@inbounds ϵb[split_lin(gb, iv, ym_j0, k1)]))
    ezp_01 = ifelse(zz_hi, 0f0, Float32(@inbounds ϵb[split_lin(gb, iv, j0, zp_k1)]))

    ex_11  = ifelse(zx_hi, 0f0, Float32(@inbounds ϵb[split_lin(gb, next_iv, j1, k1)]))
    eyp_11 = ifelse(zy_hi, 0f0, Float32(@inbounds ϵb[split_lin(gb, iv, yp_j1, k1)]))
    ezp_11 = ifelse(zz_hi, 0f0, Float32(@inbounds ϵb[split_lin(gb, iv, j1, zp_k1)]))

    allreg = ((f00 & f10 & f01 & f11) & 0x01) != 0x00
    s = 0f0
    if allreg
        s = -op.Lreg * (3f0 * (b00 + b10 + b01 + b11) +
                         (ex_00 + eym_00 + ezm_00 + ex_10 + eyp_10 + ezm_10 +
                          ex_01 + eym_01 + ezp_01 + ex_11 + eyp_11 + ezp_11))
    else
        i0 = Int32(2) * iv; i1 = i0 + i32
        J00 = (i1, j0, k0); o00 = withflag(op, f00)
        s -= offdiag_f(o00, J00, lin(gf, J00), Pre(J00, 0f0, (b00, eym_00, ezm_00), (ex_00, b10, b01)))
        J10 = (i0, j1, k0); o10 = withflag(op, f10)
        s -= offdiag_f(o10, J10, lin(gf, J10), Pre(J10, 0f0, (ex_10, b00, ezm_10), (b10, eyp_10, b11)))
        J01 = (i0, j0, k1); o01 = withflag(op, f01)
        s -= offdiag_f(o01, J01, lin(gf, J01), Pre(J01, 0f0, (ex_01, eym_01, b00), (b01, b11, ezp_01)))
        J11 = (i1, j1, k1); o11 = withflag(op, f11)
        s -= offdiag_f(o11, J11, lin(gf, J11), Pre(J11, 0f0, (b11, b01, b10), (ex_11, eyp_11, ezp_11)))
    end
    lc = lin(gc, Ic)
    @inbounds rc[lc] = s * isc
    @inbounds cx[lc] = 0f0
    return nothing
end

function launch_restrict_rb_sp_tiled!(p::TPoisson{T,S,V,D}, ϵb) where {T,S,V,D}
    top, c2 = p.levels[1], p.levels[2]
    g1, g2 = top.op.g, c2.op.g
    full3 = D == 3 && all(top.c) &&
            (g1.n[1] - 2 == 2 * (g2.n[1] - 2)) &&
            (g1.n[2] - 2 == 2 * (g2.n[2] - 2)) &&
            (g1.n[3] - 2 == 2 * (g2.n[3] - 2))
    if full3
        launch(k_restrict_rb_sp_tiled!, inside_lo(g2), inside_hi(g2),
               c2.r, c2.x, g2, ϵb, p.regr, top.op, p.gb, p.scd)
    else
        launch(k_restrict_rb_sp!, inside_lo(g2), inside_hi(g2),
               c2.r, c2.x, g2, ϵb, p.regr, top.op, p.gb, Per(top.c), p.scd)
    end
    return nothing
end

# Level-1 outer update + projection on tiled path (branch-free split_pre_bf).
function k_incr_proj_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, ps, pm, r, xout, xin, uout, uin,
                             ϵb, ϵr, regb, regr, cx, gc::Grid{3}, c::Per, op::Op{3}, gb::Grid{3},
                             ωd, scd, dt, xf)
    I, ok = cellidx(lo, hi)
    ω = @inbounds ωd[1]; isc = @inbounds scd[2]; dtv = rd_dt(dt)
    a_sum = 0f0; m_max = 0f0
    if ok
        i, j, k = I
        g = op.g; per = op.per; nc = g.nc
        iv = i >> 1; q = i & i32
        c2 = nc; c3 = Int32(2) * nc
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
        x1m = @inbounds xin[nbm(g, I, l, 1, per)]
        x2m = @inbounds xin[nbm(g, I, l, 2, per)]
        x3m = @inbounds xin[nbm(g, I, l, 3, per)]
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
        av = abs(v)
        a_sum = av
        m_max = av
        dm1 = (c[1] & isodd(i)) ? 0f0 : dm[1]
        dm2 = (c[2] & isodd(j)) ? 0f0 : dm[2]
        dm3 = (c[3] & isodd(k)) ? 0f0 : dm[3]
        dx1 = (xc - x1m) - ω * (dm1 + isc * (pe.m[1] - ec))
        dx2 = (xc - x2m) - ω * (dm2 + isc * (pe.m[2] - ec))
        dx3 = (xc - x3m) - ω * (dm3 + isc * (pe.m[3] - ec))
        v1 = u1 - dtv * L1 * dx1
        v2 = u2 - dtv * L2 * dx2
        v3 = u3 - dtv * L3 * dx3
        @inbounds xout[l] = xc + ω * (cc + isc * ec)
        @inbounds uout[l] = v1
        @inbounds uout[l + c2] = v2
        @inbounds uout[l + c3] = v3
        xfaces!(xf, uout, I, l, g, (v1, v2, v3))
    end
    block_partial!(ps, pm, a_sum, m_max)
    return nothing
end

# Standalone CFL reduction (4 z-planes per thread) over a velocity field whose boundary faces are populated.
function k_cfl_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, ps, pm, u, g::Grid{3})
    i = lo[1] + (blockIdx().x - i32) * blockDim().x + threadIdx().x - i32
    j = lo[2] + (blockIdx().y - i32) * blockDim().y + threadIdx().y - i32
    k0 = lo[3] + (blockIdx().z - i32) * Int32(4)
    m = 0f0
    if (i <= hi[1]) & (j <= hi[2])
        l0 = lin(g, (i, j, k0))
        nc = g.nc; c2 = nc; c3 = Int32(2) * nc; sy = g.s[2]; sz = g.s[3]
        @unroll for dz in Int32(0):Int32(3)
            k = k0 + dz
            if k <= hi[3]
                l = l0 + dz * sz
                @inbounds begin
                    u1m = u[l];      u1p = u[l + i32]
                    u2m = u[l + c2]; u2p = u[l + sy + c2]
                    u3m = u[l + c3]; u3p = u[l + sz + c3]
                end
                mv = (max(0f0, u1p) + max(0f0, -u1m)) +
                     (max(0f0, u2p) + max(0f0, -u2m)) +
                     (max(0f0, u3p) + max(0f0, -u3m))
                m = max(m, mv)
            end
        end
    end
    block_partial!(ps, pm, 0f0, m)
    return nothing
end

function cfl_tiled!(lo, hi, red::RedBuf, slot::Int, u, g::Grid{3})
    nb = launch_z4(k_cfl_tiled!, lo, hi, red.ps, red.pm, u, g; cap=length(red.ps))
    nb > 0 && finish!(red, nb, red.s, red.m, slot)
    return nothing
end

# Z-ring + x-warp-shuffle projection + CFL (4 z-planes per thread, sm_90+ fast path).
function k_proj_cfl_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, ps, pm,
                            unew, uold, x, op::Op{3}, dt::T, bc::B, t::T, exit::Bool, xf, ::Val{PO}) where {T,B,PO}
    tx = threadIdx().x; ty = threadIdx().y
    i = lo[1] + (blockIdx().x - i32) * blockDim().x + tx - i32
    j = lo[2] + (blockIdx().y - i32) * blockDim().y + ty - i32
    k0 = lo[3] + (blockIdx().z - i32) * Int32(4)
    ok_xy = (i <= hi[1]) & (j <= hi[2])

    g = op.g; per = op.per; nc = g.nc; c2 = nc; c3 = Int32(2) * nc
    sy = g.s[2]; sz = g.s[3]
    l = i32; x_m = 0f0; x_c = 0f0; reg_c = 0x00; v3_c = 0f0
    if ok_xy & (k0 <= hi[3])
        l = lin(g, (i, j, k0))
        @inbounds begin
            x_m = x[l - sz]; x_c = x[l]; reg_c = op.reg[l]
            L3c = (reg_c & 0x01) != 0x00 ? op.Lreg : op.L[l + c3]
            v3_c = uold[l + c3] - dt * L3c * (x_c - x_m)
        end
    end

    m = 0f0
    dz = Int32(0)
    while dz < Int32(4)
        k = k0 + dz
        ok_cell = ok_xy & (k <= hi[3])
        v1_c = 0f0; v2_c = 0f0
        if ok_cell
            r_c = (reg_c & 0x01) != 0x00
            @inbounds begin
                xm_x = x[l - i32]; ym_x = x[l - sy]
                u1_c = uold[l]; u2_c = uold[l + c2]
                L1c = r_c ? op.Lreg : op.L[l]
                L2c = r_c ? op.Lreg : op.L[l + c2]
            end
            v1_c = u1_c - dt * L1c * (x_c - xm_x)
            v2_c = u2_c - dt * L2c * (x_c - ym_x)
        end
        v1_dn = shfl_down_sync(0xffffffff, v1_c, Int32(1))
        if ok_cell
            I = (i, j, k)
            gstore!(unew, l, v1_c, Val(PO))
            gstore!(unew, l + c2, v2_c, Val(PO))
            gstore!(unew, l + c3, v3_c, Val(PO))
            xfaces!(xf, unew, I, l, g, (v1_c, v2_c, v3_c))

            x_p = 0f0; v3_p = 0f0; reg_p = 0x00
            if k < hi[3]
                @inbounds begin
                    x_p = x[l + sz]; reg_p = op.reg[l + sz]; u3_p = uold[l + sz + c3]
                    L3p = (reg_p & 0x01) != 0x00 ? op.Lreg : op.L[l + sz + c3]
                    v3_p = u3_p - dt * L3p * (x_p - x_c)
                end
            end

            lw1 = (bc !== nothing && (i == Int32(2)) & !per[1]) ? bc(i32, loc(i32, I, T), t) : v1_c
            up1 = if (i < hi[1]) & (tx < Int32(32))
                v1_dn
            elseif (i < hi[1]) | ((bc !== nothing) & per[1])
                lu1 = upnb(g, per, I, l, 1, bc !== nothing)
                projv(uold, x, op, lu1, i32, isreg(op, lu1), dt)
            elseif bc === nothing
                vup = @inbounds uold[l + i32]
                gstore!(unew, l + i32, vup, Val(PO))
                vup
            elseif exit
                @inbounds uold[l + i32]
            else
                bc(i32, loc(i32, setj(I, 1, g.n[1]), T), t)
            end

            lw2 = (bc !== nothing && (j == Int32(2)) & !per[2]) ? bc(Int32(2), loc(Int32(2), I, T), t) : v2_c
            up2 = if j < hi[2]
                lyp = l + sy
                r2p = isreg(op, lyp)
                @inbounds L2p = r2p ? op.Lreg : op.L[lyp + c2]
                @inbounds uold[lyp + c2] - dt * L2p * (x[lyp] - x_c)
            elseif (bc !== nothing) & per[2]
                lu2 = l - (g.n[2] - Int32(3)) * sy
                projv(uold, x, op, lu2, Int32(2), isreg(op, lu2), dt)
            elseif bc === nothing
                vup = @inbounds uold[l + sy + c2]
                gstore!(unew, l + sy + c2, vup, Val(PO))
                vup
            else
                bc(Int32(2), loc(Int32(2), setj(I, 2, g.n[2]), T), t)
            end

            lw3 = (bc !== nothing && (k == Int32(2)) & !per[3]) ? bc(Int32(3), loc(Int32(3), I, T), t) : v3_c
            up3 = if k < hi[3]
                v3_p
            elseif (bc !== nothing) & per[3]
                lu3 = l - (g.n[3] - Int32(3)) * sz
                projv(uold, x, op, lu3, Int32(3), isreg(op, lu3), dt)
            elseif bc === nothing
                vup = @inbounds uold[l + sz + c3]
                gstore!(unew, l + sz + c3, vup, Val(PO))
                vup
            else
                bc(Int32(3), loc(Int32(3), setj(I, 3, g.n[3]), T), t)
            end

            mv = (max(0f0, up1) + max(0f0, -lw1)) +
                 (max(0f0, up2) + max(0f0, -lw2)) +
                 (max(0f0, up3) + max(0f0, -lw3))
            m = max(m, mv)
            x_m = x_c; x_c = x_p; reg_c = reg_p; v3_c = v3_p
            l += sz
        end
        dz += i32
    end
    block_partial!(ps, pm, 0f0, m)
    return nothing
end

function proj_cfl_tiled!(lo, hi, red::RedBuf, slot::Int, unew, uold, x, op::Op{3}, dt, bc, t, exit, xf)
    ext = hi .- lo .+ 1
    any(ext .<= 0) && return nothing
    nb = cld(ext[1], 32) * cld(ext[2], 8) * cld(ext[3], 4)
    checkcap(red, nb)
    launch_z4(k_proj_cfl_tiled!, lo, hi, red.ps, red.pm, unew, uold, x, op, dt, bc, t, exit, xf, Val(is_sm90() ? :na : :def); cap=length(red.ps))
    finish!(red, nb, red.s, red.m, slot)
    return nothing
end

# Pure-interior single-wave residual kernel with Vzero (4 z-planes per thread).
function k_resid_src_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, ps, ps2, pm, r, x, u,
                              op::Op{3}, idt, ::Val{PO}, ::Val{PX}) where {PO,PX}
    i = lo[1] + (blockIdx().x - i32) * blockDim().x + threadIdx().x - i32
    j = lo[2] + (blockIdx().y - i32) * blockDim().y + threadIdx().y - i32
    k0 = lo[3] + (blockIdx().z - i32) * Int32(4)
    k1 = min(k0 + Int32(3), hi[3])
    s_sum = 0f0; a_sum = 0f0; m_max = 0f0
    if (i <= hi[1]) & (j <= hi[2])
        g = op.g; nc = g.nc; sy = g.s[2]; sz = g.s[3]
        c2 = nc; c3 = Int32(2) * nc
        idtv = rd_idt(idt)
        k = k0
        while k <= k1
            I = (i, j, k)
            l = lin(g, I)
            px = PX === :def ? Pre(AV(x), op, I, l) :
                 Pre(I, gload(x, l, Val(PX)),
                     (gload(x, nbm(g, I, l, 1, op.per), Val(PX)), gload(x, nbm(g, I, l, 2, op.per), Val(PX)), gload(x, nbm(g, I, l, 3, op.per), Val(PX))),
                     (gload(x, nbp(g, I, l, 1, op.per), Val(PX)), gload(x, nbp(g, I, l, 2, op.per), Val(PX)), gload(x, nbp(g, I, l, 3, op.per), Val(PX))))
            @inbounds begin
                u1m = u[l];      u1p = u[l + i32]
                u2m = u[l + c2]; u2p = u[l + sy + c2]
                u3m = u[l + c3]; u3p = u[l + sz + c3]
                flag = op.reg[l]
            end
            du = ((u1p - u1m) + (u2p - u2m)) + (u3p - u3m)
            v = resid_val(withflag(op, flag), I, l, px, du, 0f0, false, idtv)
            gstore!(r, l, v, Val(PO))
            av = abs(v)
            s_sum += v; a_sum += av; m_max = max(m_max, av)
            k += i32
        end
    end
    block_partial2!(ps, ps2, pm, s_sum, a_sum, m_max)
    return nothing
end

# 6-face compact `strip`-per-thread boundary-shell residual kernel for non-periodic x (`xf !== nothing`).
function k_resid_src_shell_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, off::Int32, strip::Int32,
                                    bx1::Int32, n1::Int32, bx2::Int32, n2::Int32, bx3::Int32, n3::Int32,
                                    ps, ps2, pm, r, x, u, op::Op{3}, idt, xf)
    bid = blockIdx().x - i32
    tx = threadIdx().x - i32
    tv0 = (threadIdx().y - i32) * strip
    v_blk = Int32(8) * strip
    n12 = Int32(2) * n1
    n22 = Int32(2) * n2
    kf = Int32(0)
    if bid < n12
        f = bid < n1 ? i32 : Int32(2)
        lb = bid - (f == Int32(2) ? n1 : Int32(0))
        bv = Base.udiv_int(lb, bx1); bu = lb - bv * bx1
        i = f == i32 ? lo[1] : hi[1]
        j = lo[2] + bu * Int32(32) + tx
        k0 = lo[3] + bv * v_blk + tv0
        ok_u = j <= hi[2]
        k1 = min(k0 + strip - i32, hi[3])
    elseif bid < n12 + n22
        bid2 = bid - n12
        f = bid2 < n2 ? Int32(3) : Int32(4)
        lb = bid2 - (f == Int32(4) ? n2 : Int32(0))
        bv = Base.udiv_int(lb, bx2); bu = lb - bv * bx2
        i = lo[1] + i32 + bu * Int32(32) + tx
        j = f == Int32(3) ? lo[2] : hi[2]
        k0 = lo[3] + bv * v_blk + tv0
        ok_u = i <= hi[1] - i32
        k1 = min(k0 + strip - i32, hi[3])
    else
        bid3 = bid - n12 - n22
        f = bid3 < n3 ? Int32(5) : Int32(6)
        lb = bid3 - (f == Int32(6) ? n3 : Int32(0))
        bv = Base.udiv_int(lb, bx3); bu = lb - bv * bx3
        i = lo[1] + i32 + bu * Int32(32) + tx
        j = lo[2] + i32 + bv * v_blk + tv0
        kf = f == Int32(5) ? lo[3] : hi[3]
        ok_u = i <= hi[1] - i32
        k0 = j; k1 = min(j + strip - i32, hi[2] - i32)
    end
    s_sum = 0f0; a_sum = 0f0; m_max = 0f0
    if ok_u
        g = op.g; per = op.per; nc = g.nc; sy = g.s[2]; sz = g.s[3]
        c2 = nc; c3 = Int32(2) * nc
        idtv = rd_idt(idt)
        m_pos = k0
        while m_pos <= k1
            I = f >= Int32(5) ? (i, m_pos, kf) : (i, j, m_pos)
            l = lin(g, I)
            px = Pre(AV(x), op, I, l)
            if f <= Int32(2)
                ua = uall(u, l, g)
                du = (uhi(xf, u, I, l, i32, g, per) - ulo(xf, u, I, l, i32, g, per)) +
                     (uhi(xf, u, I, l, Int32(2), g, per) - ulo(xf, u, I, l, Int32(2), g, per)) +
                     (uhi(xf, u, I, l, Int32(3), g, per) - ulo(xf, u, I, l, Int32(3), g, per))
                v = resid_val(op, I, l, px, du, 0f0, false, idtv)
                @inbounds r[l] = v
                xfaces!(xf, u, I, l, g, ua)
            elseif f <= Int32(4)
                @inbounds du1 = u[l + i32] - u[l]
                du = du1 +
                     (uhi(xf, u, I, l, Int32(2), g, per) - ulo(xf, u, I, l, Int32(2), g, per)) +
                     (uhi(xf, u, I, l, Int32(3), g, per) - ulo(xf, u, I, l, Int32(3), g, per))
                v = resid_val(op, I, l, px, du, 0f0, false, idtv)
                @inbounds r[l] = v
            else
                @inbounds du12 = (u[l + i32] - u[l]) + (u[l + sy + c2] - u[l + c2])
                du = du12 + (uhi(xf, u, I, l, Int32(3), g, per) - ulo(xf, u, I, l, Int32(3), g, per))
                v = resid_val(op, I, l, px, du, 0f0, false, idtv)
                @inbounds r[l] = v
            end
            av = abs(v)
            s_sum += v; a_sum += av; m_max = max(m_max, av)
            m_pos += i32
        end
    end
    block_partial2_off!(ps, ps2, pm, off, s_sum, a_sum, m_max)
    return nothing
end

function launch_resid_src_tiled!(b::TPoisson, lo::NTuple{3,Int}, hi::NTuple{3,Int}, r, x, u, op::Op{3}, idt, xf)
    red = b.red
    sm80 = is_sm80()
    po = Val(sm80 ? :na : :def); px = Val(sm80 ? :l2 : :def)
    if xf === nothing
        return launch_z4(k_resid_src_tiled!, lo, hi, red.ps, red.ps2, red.pm, r, x, u, op, idt, po, px; cap=length(red.ps))
    end
    nx, ny, nz = hi .- lo .+ 1
    if nx < 3 || ny < 3 || nz < 3
        return launch(k_resid_src!, lo, hi, red.ps, red.ps2, red.pm, r, x, u, u, op, idt, false, xf; cap=length(red.ps))
    end
    nb1 = launch_z4(k_resid_src_tiled!, lo .+ 1, hi .- 1, red.ps, red.ps2, red.pm, r, x, u, op, idt, po, px; cap=length(red.ps))
    nx2 = nx - 2; ny2 = ny - 2
    strip = (nx * ny >= BIG_PLANE) ? 4 : 1
    v_blk = 8 * strip
    bx1 = cld(ny, 32);  by1 = cld(nz, v_blk);  n1 = bx1 * by1
    bx2 = cld(nx2, 32); by2 = cld(nz, v_blk);  n2 = bx2 * by2
    bx3 = cld(nx2, 32); by3 = cld(ny2, v_blk); n3 = bx3 * by3
    nb2 = 2 * (n1 + n2 + n3)
    checkcap(red, nb1 + nb2)
    @cuda threads=(32, 8) blocks=nb2 k_resid_src_shell_tiled!(
        Int32.(lo), Int32.(hi), Int32(nb1), Int32(strip),
        Int32(bx1), Int32(n1), Int32(bx2), Int32(n2), Int32(bx3), Int32(n3),
        red.ps, red.ps2, red.pm, r, x, u, op, idt, xf)
    return nb1 + nb2
end

# Single-wave residual kernel for Biot-Savart BCs with Vzero and regular-interior moving-body fast path (4 z-planes per thread).
function k_resid_biot_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, ps, ps2, pm, r, x, u, V,
                              op::Op{3}, idt, ::Val{HV}) where HV
    i = lo[1] + (blockIdx().x - i32) * blockDim().x + threadIdx().x - i32
    j = lo[2] + (blockIdx().y - i32) * blockDim().y + threadIdx().y - i32
    k0 = lo[3] + (blockIdx().z - i32) * Int32(4)
    k1 = min(k0 + Int32(3), hi[3])
    s_sum = 0f0; a_in = 0f0; m_in = 0f0
    if (i <= hi[1]) & (j <= hi[2])
        g = op.g; nc = g.nc; sy = g.s[2]; sz = g.s[3]
        c2 = nc; c3 = Int32(2) * nc
        idtv = rd_idt(idt)
        edge_xy = (i == Int32(2)) | (i == g.n[1] - i32) | (j == Int32(2)) | (j == g.n[2] - i32)
        k = k0
        while k <= k1
            I = (i, j, k)
            l = lin(g, I)
            px = Pre(AV(x), op, I, l)
            @inbounds begin
                u1m = u[l];      u1p = u[l + i32]
                u2m = u[l + c2]; u2p = u[l + sy + c2]
                u3m = u[l + c3]; u3p = u[l + sz + c3]
                flag = op.reg[l]
            end
            du = ((u1p - u1m) + (u2p - u2m)) + (u3p - u3m)
            dv = 0f0
            useV = HV && ((flag & 0x01) == 0x00)
            if useV
                @inbounds dv = ((V[l + i32] - V[l]) + (V[l + sy + c2] - V[l + c2])) + (V[l + sz + c3] - V[l + c3])
            end
            v = resid_val(withflag(op, flag), I, l, px, du, dv, useV, idtv)
            @inbounds r[l] = v
            s_sum += v
            if !(edge_xy | (k == Int32(2)) | (k == g.n[3] - i32))
                av = abs(v); a_in += av; m_in = max(m_in, av)
            end
            k += i32
        end
    end
    block_partial2!(ps, ps2, pm, s_sum, a_in, m_in)
    return nothing
end


# Z-ring residual kernel for static/uniform Biot-Savart BCs (`Vzero == true`, 8 z-planes per thread).
function k_resid_biot_zring_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, ps, ps2, pm, r, x, u, V,
                                    op::Op{3}, idt, ::Val{HV}) where HV
    i = lo[1] + (blockIdx().x - i32) * blockDim().x + threadIdx().x - i32
    j = lo[2] + (blockIdx().y - i32) * blockDim().y + threadIdx().y - i32
    k0 = lo[3] + (blockIdx().z - i32) * Int32(8)
    k1 = min(k0 + Int32(7), hi[3])
    s_sum = 0f0; a_in = 0f0; m_in = 0f0
    if (i <= hi[1]) & (j <= hi[2])
        g = op.g; per = op.per; nc = g.nc; sy = g.s[2]; sz = g.s[3]
        c2 = nc; c3 = Int32(2) * nc
        idtv = rd_idt(idt)
        edge_xy = (i == Int32(2)) | (i == g.n[1] - i32) | (j == Int32(2)) | (j == g.n[2] - i32)
        l = lin(g, (i, j, k0))
        x_m = @inbounds x[nbm(g, (i, j, k0), l, 3, per)]
        x_c = @inbounds x[l]
        u3m = @inbounds u[l + c3]
        v3m = HV ? @inbounds(V[l + c3]) : 0f0
        dxm = (per[1] & (i == Int32(2))) ? g.n[1] - Int32(3) : -i32
        dxp = (per[1] & (i == g.n[1] - i32)) ? -(g.n[1] - Int32(3)) : i32
        dym = (per[2] & (j == Int32(2))) ? (g.n[2] - Int32(3)) * sy : -sy
        dyp = (per[2] & (j == g.n[2] - i32)) ? -(g.n[2] - Int32(3)) * sy : sy

        k = k0
        while k <= k1
            I = (i, j, k)
            x_p = @inbounds x[nbp(g, I, l, 3, per)]
            @inbounds begin
                xm = x[l + dxm]; xp = x[l + dxp]
                ym = x[l + dym]; yp = x[l + dyp]
            end
            px = Pre(I, x_c, (xm, ym, x_m), (xp, yp, x_p))
            @inbounds begin
                u1m = u[l];      u1p = u[l + i32]
                u2m = u[l + c2]; u2p = u[l + sy + c2]
                u3p = u[l + sz + c3]
                flag = op.reg[l]
            end
            du = ((u1p - u1m) + (u2p - u2m)) + (u3p - u3m)
            dv = 0f0
            useV = HV && ((flag & 0x01) == 0x00)
            v3p = HV ? @inbounds(V[l + sz + c3]) : 0f0
            if useV
                @inbounds dv = ((V[l + i32] - V[l]) + (V[l + sy + c2] - V[l + c2])) + (v3p - v3m)
            end
            v = resid_val(withflag(op, flag), I, l, px, du, dv, useV, idtv)
            @inbounds r[l] = v
            s_sum += v
            if !(edge_xy | (k == Int32(2)) | (k == g.n[3] - i32))
                av = abs(v); a_in += av; m_in = max(m_in, av)
            end
            x_m = x_c; x_c = x_p; u3m = u3p; v3m = v3p
            l += sz
            k += i32
        end
    end
    block_partial2!(ps, ps2, pm, s_sum, a_in, m_in)
    return nothing
end


# Coarse-level 16-load shared-internal-black Float32 restriction for full 2x2x2 coarsening (`ϵ` ghosts are 0).
function k_restrict_rb_coarse_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, rc, cx, gc::Grid{3}, ϵ, op::Op{3})
    Ic, ok = cellidx(lo, hi); ok || return nothing
    gf = op.g; per = op.per; n1, n2, n3 = gf.n
    ic, jc, kc = Ic
    i0 = Int32(2) * ic - Int32(2); i1 = i0 + i32
    j0 = Int32(2) * jc - Int32(2); j1 = j0 + i32
    k0 = Int32(2) * kc - Int32(2); k1 = k0 + i32

    l00 = lin(gf, (i0, j0, k0))   # black
    l10 = lin(gf, (i1, j1, k0))   # black
    l01 = lin(gf, (i1, j0, k1))   # black
    l11 = lin(gf, (i0, j1, k1))   # black

    J00 = (i1, j0, k0); lJ00 = l00 + i32         # red
    J10 = (i0, j1, k0); lJ10 = l10 - i32         # red
    J01 = (i0, j0, k1); lJ01 = l01 - i32         # red
    J11 = (i1, j1, k1); lJ11 = l11 + i32         # red

    b00 = @inbounds ϵ[l00]; b10 = @inbounds ϵ[l10]
    b01 = @inbounds ϵ[l01]; b11 = @inbounds ϵ[l11]
    f00 = @inbounds op.reg[lJ00]; f10 = @inbounds op.reg[lJ10]
    f01 = @inbounds op.reg[lJ01]; f11 = @inbounds op.reg[lJ11]

    xm_w = (per[1] & (i0 == Int32(2))) ? (n1 - Int32(3)) : -i32
    xp_w = (per[1] & (i1 == n1 - i32)) ? -(n1 - Int32(3)) : i32
    ym_w = (per[2] & (j0 == Int32(2))) ? (n2 - Int32(3)) * gf.s[2] : -gf.s[2]
    yp_w = (per[2] & (j1 == n2 - i32)) ? -(n2 - Int32(3)) * gf.s[2] : gf.s[2]
    zm_w = (per[3] & (k0 == Int32(2))) ? (n3 - Int32(3)) * gf.s[3] : -gf.s[3]
    zp_w = (per[3] & (k1 == n3 - i32)) ? -(n3 - Int32(3)) * gf.s[3] : gf.s[3]

    ex_00  = @inbounds ϵ[lJ00 + xp_w]; eym_00 = @inbounds ϵ[lJ00 + ym_w]; ezm_00 = @inbounds ϵ[lJ00 + zm_w]
    ex_10  = @inbounds ϵ[lJ10 + xm_w]; eyp_10 = @inbounds ϵ[lJ10 + yp_w]; ezm_10 = @inbounds ϵ[lJ10 + zm_w]
    ex_01  = @inbounds ϵ[lJ01 + xm_w]; eym_01 = @inbounds ϵ[lJ01 + ym_w]; ezp_01 = @inbounds ϵ[lJ01 + zp_w]
    ex_11  = @inbounds ϵ[lJ11 + xp_w]; eyp_11 = @inbounds ϵ[lJ11 + yp_w]; ezp_11 = @inbounds ϵ[lJ11 + zp_w]

    allreg = ((f00 & f10 & f01 & f11) & 0x01) != 0x00
    s = 0f0
    if allreg
        s = -op.Lreg * (3f0 * (b00 + b10 + b01 + b11) +
                         (ex_00 + eym_00 + ezm_00 + ex_10 + eyp_10 + ezm_10 +
                          ex_01 + eym_01 + ezp_01 + ex_11 + eyp_11 + ezp_11))
    else
        o00 = withflag(op, f00)
        s -= offdiag_f(o00, J00, lJ00, Pre(J00, 0f0, (b00, eym_00, ezm_00), (ex_00, b10, b01)))
        o10 = withflag(op, f10)
        s -= offdiag_f(o10, J10, lJ10, Pre(J10, 0f0, (ex_10, b00, ezm_10), (b10, eyp_10, b11)))
        o01 = withflag(op, f01)
        s -= offdiag_f(o01, J01, lJ01, Pre(J01, 0f0, (ex_01, eym_01, b00), (b01, b11, ezp_01)))
        o11 = withflag(op, f11)
        s -= offdiag_f(o11, J11, lJ11, Pre(J11, 0f0, (b11, b01, b10), (ex_11, eyp_11, ezp_11)))
    end
    lc = lin(gc, Ic)
    @inbounds rc[lc] = s
    @inbounds cx[lc] = 0f0
    return nothing
end

# Upfront-load, bitwise-parity Float32 coarse RBGS half sweep (x-paired).
function k_vgs_s_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, zb, rb, op::Op{3}, k0::Int32, ::Val{PDL}) where PDL
    Iv, ok = cellidx(lo, hi); ok || return nothing
    g = op.g
    p = (Iv[2] + Iv[3] + k0) & i32
    i = Int32(2) * Iv[1] - i32 - p
    i <= g.n[1] - i32 || return nothing
    PDL && pdl_wait()
    I = (i, Iv[2], Iv[3]); l = lin(g, I)
    flag = @inbounds op.reg[l]
    rval = @inbounds rb[l]
    xm = @inbounds zb[nbm(g, I, l, 1, op.per)]
    xp = @inbounds zb[nbp(g, I, l, 1, op.per)]
    ym = @inbounds zb[nbm(g, I, l, 2, op.per)]
    yp = @inbounds zb[nbp(g, I, l, 2, op.per)]
    zm = @inbounds zb[nbm(g, I, l, 3, op.per)]
    zp = @inbounds zb[nbp(g, I, l, 3, op.per)]
    if (flag & 0x01) != 0x00
        @inbounds zb[l] = (rval - op.Lreg * (xm + xp + ym + yp + zm + zp)) * op.iDreg
    else
        pe = Pre(I, 0f0, (xm, ym, zm), (xp, yp, zp))
        o = withflag(op, flag)
        @inbounds zb[l] = (rval - offdiag_f(o, I, l, pe)) * @inbounds(op.iD[l])
    end
    PDL && pdl_launch_dependents()
    return nothing
end

# Paired divergence-free coarse prolongation + first red GS sweep (shares `ϵb` and `cx` per x-pair).
function k_vprol_red_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, zb, ϵb, cx, gc::Grid{3}, c::Per, rb, op::Op{3}, ::Val{PDL}) where PDL
    Iv, ok = cellidx(lo, hi); ok || return nothing
    PDL && pdl_wait()
    g, per = op.g, op.per
    n1 = g.n[1]; iv = Iv[1]; j = Iv[2]; k = Iv[3]
    i_ev = Int32(2) * iv - Int32(2); i_od = i_ev + i32
    ok_ev = i_ev <= n1 - i32; ok_od = i_od <= n1 - i32

    r_is_od = iseven(j + k)
    i_b = r_is_od ? i_ev : i_od
    i_r = r_is_od ? i_od : i_ev
    ok_b = r_is_od ? ok_ev : ok_od
    ok_r = r_is_od ? ok_od : ok_ev

    I_b = (min(i_b, n1 - i32), j, k); l_b = lin(g, I_b)
    I_r = (min(i_r, n1 - i32), j, k); l_r = lin(g, I_r)

    eb_b  = ok_b ? @inbounds(ϵb[l_b]) : 0f0
    eb_ox = ok_r ? @inbounds(ϵb[r_is_od ? nbp(g, I_r, l_r, 1, per) : nbm(g, I_r, l_r, 1, per)]) : 0f0
    em2 = ok_r ? @inbounds(ϵb[nbm(g, I_r, l_r, 2, per)]) : 0f0
    ep2 = ok_r ? @inbounds(ϵb[nbp(g, I_r, l_r, 2, per)]) : 0f0
    em3 = ok_r ? @inbounds(ϵb[nbm(g, I_r, l_r, 3, per)]) : 0f0
    ep3 = ok_r ? @inbounds(ϵb[nbp(g, I_r, l_r, 3, per)]) : 0f0

    r_r  = ok_r ? @inbounds(rb[l_r]) : 0f0
    fg_r = ok_r ? @inbounds(op.reg[l_r]) : 0x00

    if c[1]
        Ic = (iv, c[2] ? (j + Int32(2)) >> i32 : j, c[3] ? (k + Int32(2)) >> i32 : k)
        lc = lin(gc, Ic)
        cc = @inbounds cx[lc]
        cm1_raw = r_is_od ? cc : @inbounds(cx[nbm(gc, Ic, lc, 1, per)])
        cp1_raw = r_is_od ? @inbounds(cx[nbp(gc, Ic, lc, 1, per)]) : cc
        cm2, cp2 = cnb_pair(cx, gc, Ic, lc, j, 2, c[2], per, cc)
        cm3, cp3 = cnb_pair(cx, gc, Ic, lc, k, 3, c[3], per, cc)
        cc_b = cc
    else
        Icb = down(I_b, c); lcb = lin(gc, Icb)
        cc_b = ok_b ? @inbounds(cx[lcb]) : 0f0
        Icr = down(I_r, c); lcr = lin(gc, Icr)
        cc_r = ok_r ? @inbounds(cx[lcr]) : 0f0
        cm1_raw, cp1_raw = ok_r ? cnb_pair(cx, gc, Icr, lcr, i_r, 1, c[1], per, cc_r) : (0f0, 0f0)
        cm2, cp2 = ok_r ? cnb_pair(cx, gc, Icr, lcr, j, 2, c[2], per, cc_r) : (0f0, 0f0)
        cm3, cp3 = ok_r ? cnb_pair(cx, gc, Icr, lcr, k, 3, c[3], per, cc_r) : (0f0, 0f0)
    end

    if ok_b
        @inbounds zb[l_b] = eb_b + cc_b
    end
    if ok_r
        em1 = r_is_od ? eb_b : eb_ox
        ep1 = r_is_od ? eb_ox : eb_b
        xm1 = em1 + cm1_raw; xp1 = ep1 + cp1_raw
        xm2 = em2 + cm2;     xp2 = ep2 + cp2
        xm3 = em3 + cm3;     xp3 = ep3 + cp3
        if (fg_r & 0x01) != 0x00
            @inbounds zb[l_r] = (r_r - op.Lreg * ((xm1 + xp1) + (xm2 + xp2) + (xm3 + xp3))) * op.iDreg
        else
            pe = Pre(I_r, 0f0, (xm1, xm2, xm3), (xp1, xp2, xp3))
            o = withflag(op, fg_r)
            @inbounds zb[l_r] = (r_r - offdiag_f(o, I_r, l_r, pe)) * @inbounds(op.iD[l_r])
        end
    end
    PDL && pdl_launch_dependents()
    return nothing
end

# Paired divergence-free coarse final black sweep + red copy (reuses `zb[l_r]` in register).
function k_vblk_coarse_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, xb, zb, rb, op::Op{3}, ::Val{PDL}) where PDL
    Iv, ok = cellidx(lo, hi); ok || return nothing
    PDL && pdl_wait()
    g, per = op.g, op.per
    n1 = g.n[1]; iv = Iv[1]; j = Iv[2]; k = Iv[3]
    i_ev = Int32(2) * iv - Int32(2); i_od = i_ev + i32
    ok_ev = i_ev <= n1 - i32; ok_od = i_od <= n1 - i32

    b_is_ev = iseven(j + k)
    i_b = b_is_ev ? i_ev : i_od
    i_r = b_is_ev ? i_od : i_ev
    ok_b = b_is_ev ? ok_ev : ok_od
    ok_r = b_is_ev ? ok_od : ok_ev

    I_b = (min(i_b, n1 - i32), j, k); l_b = lin(g, I_b)
    I_r = (min(i_r, n1 - i32), j, k); l_r = lin(g, I_r)

    zr   = ok_r ? @inbounds(zb[l_r]) : 0f0
    zox  = ok_b ? @inbounds(zb[b_is_ev ? nbm(g, I_b, l_b, 1, per) : nbp(g, I_b, l_b, 1, per)]) : 0f0
    zm2  = ok_b ? @inbounds(zb[nbm(g, I_b, l_b, 2, per)]) : 0f0
    zp2  = ok_b ? @inbounds(zb[nbp(g, I_b, l_b, 2, per)]) : 0f0
    zm3  = ok_b ? @inbounds(zb[nbm(g, I_b, l_b, 3, per)]) : 0f0
    zp3  = ok_b ? @inbounds(zb[nbp(g, I_b, l_b, 3, per)]) : 0f0
    rb_v = ok_b ? @inbounds(rb[l_b]) : 0f0
    fg_b = ok_b ? @inbounds(op.reg[l_b]) : 0x00

    if ok_r
        @inbounds xb[l_r] = zr
    end
    if ok_b
        xm = b_is_ev ? zox : zr
        xp = b_is_ev ? zr  : zox
        if (fg_b & 0x01) != 0x00
            @inbounds xb[l_b] = (rb_v - op.Lreg * (xm + xp + zm2 + zp2 + zm3 + zp3)) * op.iDreg
        else
            pe = Pre(I_b, 0f0, (xm, zm2, zm3), (xp, zp2, zp3))
            o = withflag(op, fg_b)
            @inbounds xb[l_b] = (rb_v - offdiag_f(o, I_b, l_b, pe)) * @inbounds(op.iD[l_b])
        end
    end
    PDL && pdl_launch_dependents()
    return nothing
end

for k in (:k_prol_dz_sp_tiled!, :k_vgs_sp_tiled!, :k_restrict_rb_sp_tiled!,
          :k_incr_proj_tiled!, :k_restrict_rb_coarse_tiled!, :k_vgs_s_tiled!,
          :k_vprol_red_tiled!, :k_vblk_coarse_tiled!)
    @eval kernel_threads(::typeof($k), ::Val{3}, ext) = ext[1]*ext[2] >= BIG_PLANE ? (32, 8, 1) : threads_for(Val(3))
    @eval shrinkable(::typeof($k)) = true
end
for k in (:k_prol_dz_sp2x_tiled!, :k_vgs_sp2x_tiled!, :k_vgs_sp4x_tiled!)
    @eval kernel_threads(::typeof($k), ::Val{3}, ext) = (32, 8, 1)
    @eval shrinkable(::typeof($k)) = true
end
