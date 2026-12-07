# Tiled (sm_80, sm_90+) register->SMEM+shuffle momentum core (`k_momc_tiled!`, 32×8 blocks):
# holds z-window velocities in registers for interior cells while writing `sh_u`, loads only perimeter
# halos in a single pass, writes `y` fluxes to `sh_fy`, shifts `x` fluxes and `u3_p1` by warp shuffle
# (with 2-slot `sh_u3p1` for `y`), and writes `out` directly.

@inline function zflux_hi(um1::T, u0::T, up1::T, up2::T, u3p1::T, u3p1_nb::T, λ::F, ν::T) where {T,F}
    uf = (u3p1 + u3p1_nb) * T(0.5)
    up = uf > zero(T)
    return uf * λ(up ? um1 : up2, up ? u0 : up1, up ? up1 : u0) - ν * (up1 - u0)
end

@inline function smem_flux_x(::Val{i}, sx::Int32, sy::Int32, sh_u, λ::F, ν::T) where {i,T,F}
    @inbounds begin
        uf = (i == 1 ? (sh_u[sx, sy, 1] + sh_u[sx - i32, sy, 1]) :
                       (sh_u[sx, sy, 1] + sh_u[sx, sy - i32, 1])) * T(0.5)
        c = sh_u[sx, sy, i]; b = sh_u[sx - i32, sy, i]
        fm = sh_u[sx - Int32(2), sy, i]; fp = sh_u[sx + i32, sy, i]
    end
    up = uf > zero(T)
    return uf * λ(up ? fm : fp, up ? b : c, up ? c : b) - ν * (c - b)
end

@inline function smem_flux_y(::Val{i}, sx::Int32, sy::Int32, sh_u, λ::F, ν::T) where {i,T,F}
    @inbounds begin
        uf = (i == 1 ? (sh_u[sx, sy, 2] + sh_u[sx - i32, sy, 2]) :
                       (sh_u[sx, sy, 2] + sh_u[sx, sy - i32, 2])) * T(0.5)
        c = sh_u[sx, sy, i]; b = sh_u[sx, sy - i32, i]
        fm = sh_u[sx, sy - Int32(2), i]; fp = sh_u[sx, sy + i32, i]
    end
    up = uf > zero(T)
    return uf * λ(up ? fm : fp, up ? b : c, up ? c : b) - ν * (c - b)
end

# Full-x, interior-y/z (`2:n1-1`, `3:n2-2`, `3:n3-2`) momentum core: 31×7 cells/plane in (32,8,1) blocks.
function k_momc_tiled!(lo::NTuple{3,Int32}, hi::NTuple{3,Int32}, zc::Int32, out, uin, u0, g::AGrid{3},
                        dt, ν::T, λ::F, per, acc::A, t::T, ::Val{corr}, ::Val{same_u}, ::Val{SH_U3},
                        ::Val{PUIN}, ::Val{PU0}, ::Val{PO}) where {T,F,A,corr,same_u,SH_U3,PUIN,PU0,PO}
    sh_u = CuStaticSharedArray(Float32, (36, 11, 3))
    sh_fy = CuStaticSharedArray(Float32, (32, 8, 3, 2))
    sh_u3p1 = CuStaticSharedArray(Float32, SH_U3 ? (32, 9, 2) : (1, 1, 1))

    tx = threadIdx().x; ty = threadIdx().y
    tlin = (tx - i32) + Int32(32) * (ty - i32)
    bx0 = lo[1] + (blockIdx().x - i32) * Int32(31)
    by0 = lo[2] + (blockIdx().y - i32) * Int32(7)
    x = bx0 + tx - i32
    y = by0 + ty - i32
    z0 = lo[3] + (blockIdx().z - i32) * zc
    z1 = min(z0 + zc - i32, hi[3])

    act_x = (tx < Int32(32)) & (x <= hi[1])
    act_y = (ty < Int32(8)) & (y <= hi[2])
    active = act_x & act_y
    in_x = (blockIdx().x > i32) & (blockIdx().x < gridDim().x)
    need_fx = in_x ? act_y : ((x <= hi[1] + i32) & act_y)
    need_fy = act_x & (y <= hi[2] + i32)

    nc = g.nc; sy = g.s[2]; sz = g.s[3]
    c2 = nc; c3 = Int32(2) * nc
    l0_arr = lin(g, (min(x, g.n[1]), min(y, g.n[2]), z0))
    fz1 = active ? fluxi(Int32(3), i32,      l0_arr, uin, g, λ, ν) : zero(T)
    fz2 = active ? fluxi(Int32(3), Int32(2), l0_arr, uin, g, λ, ν) : zero(T)
    fz3 = active ? fluxi(Int32(3), Int32(3), l0_arr, uin, g, λ, ν) : zero(T)

    u1_m1 = gload(uin, l0_arr - sz, Val(PUIN));      u1_0 = gload(uin, l0_arr, Val(PUIN));      u1_p1 = gload(uin, l0_arr + sz, Val(PUIN))
    u2_m1 = gload(uin, l0_arr - sz + c2, Val(PUIN)); u2_0 = gload(uin, l0_arr + c2, Val(PUIN)); u2_p1 = gload(uin, l0_arr + sz + c2, Val(PUIN))
    u3_m1 = gload(uin, l0_arr - sz + c3, Val(PUIN)); u3_0 = gload(uin, l0_arr + c3, Val(PUIN)); u3_p1 = gload(uin, l0_arr + sz + c3, Val(PUIN))

    # Single-pass perimeter halo (3 cols × 11 rows = 33 + top/bottom 3 rows × 32 cols = 96 -> 129 items)
    do_halo = tlin < Int32(129)
    lx = Int32(0); ly = Int32(0)
    if do_halo
        if tlin < Int32(33)
            rc = Base.udiv_int(tlin, Int32(11))
            ly = tlin - rc * Int32(11)
            lx = rc == Int32(2) ? Int32(34) : rc
        else
            h2 = tlin - Int32(33)
            row = h2 >> Int32(5)
            lx = Int32(2) + (h2 & Int32(31))
            ly = row == Int32(2) ? Int32(10) : row
        end
    end
    gx = min(bx0 - Int32(2) + lx, g.n[1])
    gy = min(by0 - Int32(2) + ly, g.n[2])
    gh = i32 + (gx - i32) + (gy - i32) * sy + (z0 - i32) * sz

    sx = tx + Int32(2); syt = ty + Int32(2)
    l = l0_arr
    dtv = rd_dt_full(dt)

    for z in z0:z1
        slot = (z & i32) + i32
        if in_x
            @inbounds begin
                sh_u[sx, syt, 1] = u1_0
                sh_u[sx, syt, 2] = u2_0
                sh_u[sx, syt, 3] = u3_0
                if do_halo
                    sh_u[lx + i32, ly + i32, 1] = gload(uin, gh, Val(PUIN))
                    sh_u[lx + i32, ly + i32, 2] = gload(uin, gh + c2, Val(PUIN))
                    sh_u[lx + i32, ly + i32, 3] = gload(uin, gh + c3, Val(PUIN))
                end
            end
            gh += sz
            sync_threads()
            if need_fy
                @inbounds begin
                    sh_fy[tx, ty, 1, slot] = smem_flux_y(Val(1), sx, syt, sh_u, λ, ν)
                    sh_fy[tx, ty, 2, slot] = smem_flux_y(Val(2), sx, syt, sh_u, λ, ν)
                    uf3 = (sh_u[sx, syt, 2] + u2_m1) * T(0.5)
                    c = sh_u[sx, syt, 3]; b = sh_u[sx, syt - i32, 3]
                    fm = sh_u[sx, syt - Int32(2), 3]; fp = sh_u[sx, syt + i32, 3]
                    up = uf3 > zero(T)
                    sh_fy[tx, ty, 3, slot] = uf3 * λ(up ? fm : fp, up ? b : c, up ? c : b) - ν * (c - b)
                end
            end
            fx1 = need_fx ? smem_flux_x(Val(1), sx, syt, sh_u, λ, ν) : zero(T)
            fx1_hi = shfl_down_sync(0xffffffff, fx1, Int32(1))
            fx2 = need_fx ? smem_flux_x(Val(2), sx, syt, sh_u, λ, ν) : zero(T)
            fx2_hi = shfl_down_sync(0xffffffff, fx2, Int32(1))
            fx3 = if need_fx
                @inbounds begin
                    uf3x = (sh_u[sx, syt, 1] + u1_m1) * T(0.5)
                    c = sh_u[sx, syt, 3]; b = sh_u[sx - i32, syt, 3]
                    fm = sh_u[sx - Int32(2), syt, 3]; fp = sh_u[sx + i32, syt, 3]
                end
                up = uf3x > zero(T)
                uf3x * λ(up ? fm : fp, up ? b : c, up ? c : b) - ν * (c - b)
            else
                zero(T)
            end
            fx3_hi = shfl_down_sync(0xffffffff, fx3, Int32(1))
            if SH_U3
                @inbounds sh_u3p1[tx, ty + i32, slot] = u3_p1
                if ty == i32
                    @inbounds sh_u3p1[tx, i32, slot] = gload(uin, l + sz - sy + c3, Val(PUIN))
                end
            end
            sync_threads()
        else
            if need_fy
                @inbounds sh_fy[tx, ty, 1, slot] = fluxi(Int32(2), i32,      l, uin, g, λ, ν)
                @inbounds sh_fy[tx, ty, 2, slot] = fluxi(Int32(2), Int32(2), l, uin, g, λ, ν)
                @inbounds sh_fy[tx, ty, 3, slot] = fluxi(Int32(2), Int32(3), l, uin, g, λ, ν)
            end
            fx1 = need_fx ? fluxb(i32, i32,      x, l, uin, g, λ, ν, per) : zero(T)
            fx1_hi = shfl_down_sync(0xffffffff, fx1, Int32(1))
            fx2 = need_fx ? fluxb(i32, Int32(2), x, l, uin, g, λ, ν, per) : zero(T)
            fx2_hi = shfl_down_sync(0xffffffff, fx2, Int32(1))
            fx3 = need_fx ? fluxb(i32, Int32(3), x, l, uin, g, λ, ν, per) : zero(T)
            fx3_hi = shfl_down_sync(0xffffffff, fx3, Int32(1))
            if SH_U3
                @inbounds sh_u3p1[tx, ty + i32, slot] = u3_p1
                if ty == i32
                    @inbounds sh_u3p1[tx, i32, slot] = gload(uin, l + sz - sy + c3, Val(PUIN))
                end
            end
            sync_threads()
        end

        u3_p1_up = shfl_up_sync(0xffffffff, u3_p1, Int32(1))
        u1_p2 = gload(uin, l + Int32(2) * sz, Val(PUIN))
        u2_p2 = gload(uin, l + Int32(2) * sz + c2, Val(PUIN))
        u3_p2 = gload(uin, l + Int32(2) * sz + c3, Val(PUIN))
        if active
            u3_p1_xm = tx == i32 ? gload(uin, l + sz - i32 + c3, Val(PUIN)) : u3_p1_up
            u3_p1_ym = SH_U3 ? @inbounds(sh_u3p1[tx, ty, slot]) : gload(uin, l + sz - sy + c3, Val(PUIN))
            fz1_hi = zflux_hi(u1_m1, u1_0, u1_p1, u1_p2, u3_p1, u3_p1_xm, λ, ν)
            fz2_hi = zflux_hi(u2_m1, u2_0, u2_p1, u2_p2, u3_p1, u3_p1_ym, λ, ν)
            fz3_hi = zflux_hi(u3_m1, u3_0, u3_p1, u3_p2, u3_p1, u3_0,     λ, ν)
            @inbounds begin
                fy1 = sh_fy[tx, ty, 1, slot]; fy1_hi = sh_fy[tx, ty + i32, 1, slot]
                fy2 = sh_fy[tx, ty, 2, slot]; fy2_hi = sh_fy[tx, ty + i32, 2, slot]
                fy3 = sh_fy[tx, ty, 3, slot]; fy3_hi = sh_fy[tx, ty + i32, 3, slot]
            end
            r1 = (((((zero(T) + fx1) - fx1_hi) + fy1) - fy1_hi) + fz1) - fz1_hi + accel(acc, i32,      (x, y, z), t, T)
            r2 = (((((zero(T) + fx2) - fx2_hi) + fy2) - fy2_hi) + fz2) - fz2_hi + accel(acc, Int32(2), (x, y, z), t, T)
            r3 = (((((zero(T) + fx3) - fx3_hi) + fy3) - fy3_hi) + fz3) - fz3_hi + accel(acc, Int32(3), (x, y, z), t, T)
            @fastmath v1 = (same_u ? u1_0 : gload(u0, l, Val(PU0))) + dtv * r1
            @fastmath v2 = (same_u ? u2_0 : gload(u0, l + c2, Val(PU0))) + dtv * r2
            @fastmath v3 = (same_u ? u3_0 : gload(u0, l + c3, Val(PU0))) + dtv * r3
            gstore!(out, l,      corr ? T(0.5) * (u1_0 + v1) : v1, Val(PO))
            gstore!(out, l + c2, corr ? T(0.5) * (u2_0 + v2) : v2, Val(PO))
            gstore!(out, l + c3, corr ? T(0.5) * (u3_0 + v3) : v3, Val(PO))
        else
            fz1_hi = zero(T); fz2_hi = zero(T); fz3_hi = zero(T)
        end
        fz1 = fz1_hi; fz2 = fz2_hi; fz3 = fz3_hi
        u1_m1 = u1_0; u1_0 = u1_p1; u1_p1 = u1_p2
        u2_m1 = u2_0; u2_0 = u2_p1; u2_p1 = u2_p2
        u3_m1 = u3_0; u3_0 = u3_p1; u3_p1 = u3_p2
        l += sz
    end
    return nothing
end

function launch_mom_tiled!(a::TFlow{3,T}, out, uin, t, corr, λ, dt=a.Δt[end]) where T
    clo, chi = a.mom_clo, a.mom_chi
    ext = chi .- clo .+ 1
    if all(ext .> 0)
        bx = cld(ext[1], 31); by = cld(ext[2], 7)
        zc = Int32(16)
        bl = (bx, by, cld(ext[3], Int(zc)))
        sm80 = is_sm80()
        @cuda threads=(32, 8, 1) blocks=bl k_momc_tiled!(
            Int32.(clo), Int32.(chi), zc, out, uin, a.u⁰, a.sgrid, dt, a.ν, λ, a.per, a.acc, T(t),
            Val(corr), Val(uin === a.u⁰), Val(!is_sm90()),
            Val(sm80 ? :last_l2 : :def), Val(sm80 ? :cs : :def), Val(sm80 ? :na : :def))
        launch1(k_momslabs!, a.slab_nt, a.slab_lo, a.slab_ext, a.slab_start,
                out, uin, a.u⁰, a.grid, dt, a.ν, λ, a.per, a.acc, T(t), corr)
    else
        launch_core!(a, clo, chi, out, uin, t, corr, λ, dt)
        launch1(k_momslabs!, a.slab_nt, a.slab_lo, a.slab_ext, a.slab_start,
                out, uin, a.u⁰, a.grid, dt, a.ν, λ, a.per, a.acc, T(t), corr)
    end
    return nothing
end
