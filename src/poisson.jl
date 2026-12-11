using WaterLily: MultiLevelPoisson, Poisson, coarsen_mask
using Adapt

"""
    Op

Kernel-side view of one Poisson level `A = L + D + L'`. Cells with bit `0x01` of `reg[I]` have
`L=Lreg` on all 2d faces, so `D=Dreg` and `iD=iDreg`; the solver kernels then skip
reading `L`, `D` and `iD`, which dominate the memory traffic away from the body. Bit `0x02`
marks a regular cell whose 2d neighbours are regular too, so a stencil over `r·iD` needs no
flag of a neighbour.
"""
struct Op{D,T,S<:AbstractArray{T},V<:AbstractArray{T},R<:AbstractArray{UInt8},P<:Per}
    L :: V
    Dg :: S
    iD :: S
    reg :: R
    Lreg :: T
    Dreg :: T
    iDreg :: T
    g :: Grid{D}
    per :: P
end
Adapt.@adapt_structure Op

@inline isreg(op::Op, l) = @inbounds (op.reg[l] & 0x01) != 0x00
@inline isdeep(op::Op, l) = @inbounds (op.reg[l] & 0x02) != 0x00
@inline getiD(op::Op, l) = isreg(op, l) ? op.iDreg : @inbounds(op.iD[l])

"Array as a neighbour-value functor `(I,l)->x[l]`."
struct AV{S}; x::S; end
@inline (f::AV)(I, l) = @inbounds f.x[l]

"""
    Pre(f, op, I, l)

The values of the neighbour functor `f` at cell `l` and its 2d neighbours (wrapped as
`nbm`/`nbp`), loaded up front. A kernel that branches on a cell flag before `mult_f` would
otherwise issue the stencil loads only after the flag load. A neighbour is identified from
its index tuple, which folds to a constant once the stencil loop is unrolled.
"""
struct Pre{D,T}; I::NTuple{D,Int32}; c::T; m::NTuple{D,T}; p::NTuple{D,T}; end
@inline function (f::Pre{3})(Ip, lp)
    Ip[1] != f.I[1] && return Ip[1] < f.I[1] ? f.m[1] : f.p[1]
    Ip[2] != f.I[2] && return Ip[2] < f.I[2] ? f.m[2] : f.p[2]
    Ip[3] != f.I[3] && return Ip[3] < f.I[3] ? f.m[3] : f.p[3]
    return f.c
end
@inline function (f::Pre{2})(Ip, lp)
    Ip[1] != f.I[1] && return Ip[1] < f.I[1] ? f.m[1] : f.p[1]
    Ip[2] != f.I[2] && return Ip[2] < f.I[2] ? f.m[2] : f.p[2]
    return f.c
end
@inline function Pre(f::F, op::Op{3}, I, l) where F
    g, per = op.g, op.per
    m = (f(shift(I,1,-1), nbm(g,I,l,1,per)), f(shift(I,2,-1), nbm(g,I,l,2,per)), f(shift(I,3,-1), nbm(g,I,l,3,per)))
    p = (f(shift(I,1,1), nbp(g,I,l,1,per)), f(shift(I,2,1), nbp(g,I,l,2,per)), f(shift(I,3,1), nbp(g,I,l,3,per)))
    return Pre(I, f(I, l), m, p)
end
@inline function Pre(f::F, op::Op{2}, I, l) where F
    g, per = op.g, op.per
    m = (f(shift(I,1,-1), nbm(g,I,l,1,per)), f(shift(I,2,-1), nbm(g,I,l,2,per)))
    p = (f(shift(I,1,1), nbp(g,I,l,1,per)), f(shift(I,2,1), nbp(g,I,l,2,per)))
    return Pre(I, f(I, l), m, p)
end
# Like `Pre`, without loading the centre cell (for `offdiag_f`, which reads neighbours only).
@inline function PreOff(f::F, op::Op{3}, I, l) where F
    g, per = op.g, op.per
    m = (f(shift(I,1,-1), nbm(g,I,l,1,per)), f(shift(I,2,-1), nbm(g,I,l,2,per)), f(shift(I,3,-1), nbm(g,I,l,3,per)))
    p = (f(shift(I,1,1), nbp(g,I,l,1,per)), f(shift(I,2,1), nbp(g,I,l,2,per)), f(shift(I,3,1), nbp(g,I,l,3,per)))
    return Pre(I, zero(m[1]), m, p)
end
@inline function PreOff(f::F, op::Op{2}, I, l) where F
    g, per = op.g, op.per
    m = (f(shift(I,1,-1), nbm(g,I,l,1,per)), f(shift(I,2,-1), nbm(g,I,l,2,per)))
    p = (f(shift(I,1,1), nbp(g,I,l,1,per)), f(shift(I,2,1), nbp(g,I,l,2,per)))
    return Pre(I, zero(m[1]), m, p)
end
"Preloaded values times a constant (r·iDreg around a cell flagged `isdeep`)."
struct Scaled{P,T}; p::P; s::T; end
@inline (f::Scaled)(Ip, lp) = f.p(Ip, lp)*f.s
"Preloaded values, corrected and scaled ((r-s)·iDreg around a cell flagged `isdeep`)."
struct ShiftScaled{P,T}; p::P; s::T; apply::Bool; iD::T; end
@inline (f::ShiftScaled)(Ip, lp) = (f.apply ? f.p(Ip, lp) - f.s : f.p(Ip, lp))*f.iD

@inline pre_odsum(pe::Pre{3}) = pe.m[1] + pe.p[1] + pe.m[2] + pe.p[2] + pe.m[3] + pe.p[3]
@inline pre_odsum(pe::Pre{2}) = pe.m[1] + pe.p[1] + pe.m[2] + pe.p[2]

# Σ_nb L·f (off-diagonal part of A) with neighbour values from f(I,l)
@inline function offdiag_f(op::Op{D}, I, l, f::F) where {D,F}
    g, per = op.g, op.per
    s = zero(op.Lreg)
    if isreg(op, l)
        @unroll for j in i32:Int32(D)
            s += f(shift(I,j,-1), nbm(g,I,l,j,per))*op.Lreg + f(shift(I,j,1), nbp(g,I,l,j,per))*op.Lreg
        end
    else
        @unroll for j in i32:Int32(D)
            cj = (j-i32)*g.nc
            s += f(shift(I,j,-1), nbm(g,I,l,j,per))*@inbounds(op.L[l+cj]) +
                 f(shift(I,j,1), nbp(g,I,l,j,per))*@inbounds(op.L[l+g.s[j]+cj])
        end
    end
    return s
end
@inline function offdiag_f(op::Op{D}, I, l, f::Pre{D}) where D
    g = op.g
    isreg(op, l) && return op.Lreg * pre_odsum(f)
    s = zero(op.Lreg)
    @unroll for j in i32:Int32(D)
        cj = (j-i32)*g.nc
        s += f.m[j]*@inbounds(op.L[l+cj]) + f.p[j]*@inbounds(op.L[l+g.s[j]+cj])
    end
    return s
end
@inline offdiag_f(op::Op{D}, I, l, f::Scaled{<:Pre{D}}) where D = offdiag_f(op, I, l, f.p) * f.s
# A·f at cell I: Σ_nb L·(f_nb − f), as WaterLily.mult. D is unused, so a constant
# field gives 0 in Float32 where the stored diagonal is not −ΣL.
@inline function mult_f(op::Op{D}, I, l, f::F) where {D,F}
    g, per = op.g, op.per
    fc = f(I, l)
    if isreg(op, l)
        s = zero(op.Lreg)
        @unroll for j in i32:Int32(D)
            s += op.Lreg*(f(shift(I,j,-1), nbm(g,I,l,j,per)) - fc) +
                 op.Lreg*(f(shift(I,j,1), nbp(g,I,l,j,per)) - fc)
        end
    else
        s = zero(op.Lreg)
        @unroll for j in i32:Int32(D)
            cj = (j-i32)*g.nc
            s += @inbounds(op.L[l+cj])*(f(shift(I,j,-1), nbm(g,I,l,j,per)) - fc) +
                 @inbounds(op.L[l+g.s[j]+cj])*(f(shift(I,j,1), nbp(g,I,l,j,per)) - fc)
        end
    end
    return s
end
@inline function mult_f(op::Op{D}, I, l, f::Pre{D}) where D
    g = op.g; fc = f.c
    if isreg(op, l)
        return D == 3 ?
            op.Lreg * ((f.m[1] - fc) + (f.p[1] - fc) + (f.m[2] - fc) + (f.p[2] - fc) + (f.m[3] - fc) + (f.p[3] - fc)) :
            op.Lreg * ((f.m[1] - fc) + (f.p[1] - fc) + (f.m[2] - fc) + (f.p[2] - fc))
    end
    s = zero(op.Lreg)
    @unroll for j in i32:Int32(D)
        cj = (j-i32)*g.nc
        s += @inbounds(op.L[l+cj])*(f.m[j] - fc) + @inbounds(op.L[l+g.s[j]+cj])*(f.p[j] - fc)
    end
    return s
end
@inline mult_f(op::Op{D}, I, l, f::Scaled{<:Pre{D}}) where D = mult_f(op, I, l, f.p) * f.s
@inline mult_f(op::Op{D}, I, l, f::ShiftScaled{<:Pre{D}}) where D = mult_f(op, I, l, f.p) * f.iD
@inline mult(op::Op, I, l, x::AbstractArray) = mult_f(op, I, l, AV(x))

"""
    Level

One multigrid level. Arrays alias the corresponding `WaterLily.Poisson` level;
`r` and `ϵ` may be swapped by the fused Jacobi kernel.
"""
mutable struct Level{D,T,S<:AbstractArray{T},V<:AbstractArray{T},R,P}
    op :: Op{D,T,S,V,R,P}
    x :: S
    ϵ :: S
    r :: S
    z :: S
    c :: NTuple{D,Bool}     # coarsening mask to the next level
end
function Level(p::Poisson{T}, c, per) where T
    g = Grid(p.x)
    reg = similar(p.x, UInt8); fill!(reg, 0x00)
    op = Op(p.L, p.D, p.iD, reg, one(T), -T(2ndims(p.x)), inv(-T(2ndims(p.x))), g, per)
    Level(op, p.x, p.ϵ, p.r, p.z, c)
end

function k_regflag!(lo, hi, reg, L, g::Grid{D}, Lreg) where D
    I, ok = cellidx(lo, hi); ok || return
    l = lin(g, I)
    b = true
    @unroll for j in i32:Int32(D)
        cj = (j-i32)*g.nc
        @inbounds b &= (L[l+cj] == Lreg) & (L[l+g.s[j]+cj] == Lreg)
    end
    @inbounds reg[l] = b ? 0x01 : 0x00
    return nothing
end
# bit 0x02: the cell and its 2d neighbours (wrapped in periodic directions) are regular.
# Only bit 0x02 is modified, so concurrent reads of bit 0x01 are unaffected.
function k_deepflag!(lo, hi, reg, g::Grid{D}, per) where D
    I, ok = cellidx(lo, hi); ok || return
    l = lin(g, I)
    r0 = @inbounds(reg[l]) & 0x01
    b = r0
    @unroll for j in i32:Int32(D)
        b &= @inbounds(reg[nbm(g,I,l,j,per)]) & @inbounds(reg[nbp(g,I,l,j,per)])
    end
    @inbounds reg[l] = b != 0x00 ? 0x03 : r0
    return nothing
end
set_deep!(op::Op, lo=inside_lo(op.g), hi=inside_hi(op.g)) = launch(k_deepflag!, lo, hi, op.reg, op.g, op.per)
"Recompute the regular-cell flags from `L` (after `L` changed)."
function set_reg!(lv::Level{D,T}) where {D,T}
    op = lv.op; g = op.g
    Lreg = maximum(op.L)
    fill!(op.reg, 0x00)
    launch(k_regflag!, inside_lo(g), inside_hi(g), op.reg, op.L, g, Lreg)
    set_deep!(op)
    Dreg = -T(2D)*Lreg
    lv.op = Op(op.L, op.Dg, op.iD, op.reg, Lreg, Dreg, inv(Dreg), g, op.per)
end

# Slots of the solver's reduction buffer `red` (see `RedBuf`); biot.jl uses slots 5 to 8.
const SLOT_RSUM = 1       # Σr of the fine residual set by the caller of `solve!`
const SLOT_R0 = 2         # Σ|r|, max|r| of the corrected residual before the first iteration
const SLOT_R = 3          # Σ|r|, max|r| after an iteration
const SLOT_PROJ_CFL = 4   # max of the CFL flux of the projected velocity (`cfl!`)

# key of a cached graph: (`iteration!` flags, objectid of fine `r`, and of fine `x` when `iteration!` writes it)
const GraphKey = Tuple{NTuple{4,Bool},UInt,UInt}

"""
    TPoisson

Multigrid pressure solver with the same algorithm as `WaterLily.MultiLevelPoisson`
(Jacobi pre-smoothing, red-black Gauss-Seidel post-smoothing, adaptive ω), with
fused CUDA kernels, compressed regular-cell stencils and one host synchronisation
per V-cycle.
"""
mutable struct TPoisson{T,S,V,D,R,P,M<:MultiLevelPoisson{T,S,V},PD<:NTuple} <: AbstractPoisson{T,S,V}
    x :: S
    L :: V
    z :: S
    ml :: M
    levels :: Vector{Level{D,T,S,V,R,P}}
    per :: P
    n :: Vector{Int16}
    perdir :: PD
    red :: RedBuf
    ωd :: CuVector{Float32}          # [ω, r₁]: relaxation and previous Σ|r| (device side)
    fixd :: CuVector{Float32}        # [s, tiny] for the lazy residual correction, s = Σr/nsolve
    nsd :: CuVector{Float64}         # number of solved rows, count(iD≠0), on the device
    graphs :: Dict{GraphKey,Union{Nothing,CuGraphExec}}   # see `graphed!`
    seen :: Set{GraphKey}
    dirty :: Union{Nothing,DirtyBox{D}}
    gb :: Grid{D}                    # split red/black level-1 grid: (cld(n1-2, 2), n2, ...)
    ϵb :: CuVector{Float16}          # level-1 scaled Float16 black δz (views into levels[1].ϵ)
    ϵr :: CuVector{Float16}          # level-1 scaled Float16 red δz
    rb :: CuVector{Float16}          # level-1 scaled Float16 black r̃
    rr :: CuVector{Float16}          # level-1 scaled Float16 red r̃
    reg_rb :: CuVector{UInt8}        # backing buffer for split regular flags
    regb :: CuVector{UInt8}          # black cell regular flags (view into reg_rb)
    regr :: CuVector{UInt8}          # red cell regular flags (view into reg_rb)
    scd :: CuVector{Float32}         # [sc, 1/sc] dynamic Float16 scale on the device
    usevrb :: Bool                   # V(1_RBGS, 2_RBGS): Float16 δz + Float32 cx on level 1, Float32 coarse
    streak1 :: Int8                  # consecutive 1-iter solves for w == 1 (predictor)
    streak2 :: Int8                  # consecutive 1-iter solves for w != 1 (corrector)
    cfl_ready :: Bool                # whether `mom_project!` already fetched `SLOT_PROJ_CFL`
    sparams :: CuVector{Float32}     # [dt_proj, idt_proj, dt_full, tiny] for graphed half-steps
    step_graphs :: Dict{Any,Any}     # cached CUDA graphs for 1-cycle half-steps
    step_seen :: Set{Any}
end
function TPoisson(x::AbstractArray{T,D}, L, z; perdir=(), dirty=nothing) where {T,D}
    ml = MultiLevelPoisson(x, L, z; perdir)
    nl = length(ml.levels)
    per = Per(ntuple(j->j ∈ perdir, D))
    levels = [Level(ml.levels[l], l < nl ? coarsen_mask(ml.levels[l].x, ml.levels[l+1].x) : ntuple(_->false,D), per) for l in 1:nl]
    g1 = levels[1].op.g
    usevrb = nl >= 2 && !any(lv -> oddper(lv.op), levels)
    if usevrb
        e0 = levels[1].ϵ
        fill!(e0, zero(T))
        nx_half = cld(Int(g1.n[1]) - 2, 2)
        gb = Grid((nx_half, Int.(Base.tail(g1.n))...))
        nsp = Int(gb.nc)
        ptr = reinterpret(CuPtr{Float16}, pointer(e0))
        ϵb = unsafe_wrap(CuArray, ptr, nsp; own=false)
        ϵr = unsafe_wrap(CuArray, ptr + sizeof(Float16) * nsp, nsp; own=false)
        rb = unsafe_wrap(CuArray, ptr + 2 * sizeof(Float16) * nsp, nsp; own=false)
        rr = unsafe_wrap(CuArray, ptr + 3 * sizeof(Float16) * nsp, nsp; own=false)
        reg_rb = CUDA.zeros(UInt8, 2 * nsp)
        rptr = pointer(reg_rb)
        regb = unsafe_wrap(CuArray, rptr, nsp; own=false)
        regr = unsafe_wrap(CuArray, rptr + nsp, nsp; own=false)
    else
        gb = g1
        ϵb = CUDA.zeros(Float16, 1); ϵr = CUDA.zeros(Float16, 1)
        rb = CUDA.zeros(Float16, 1); rr = CUDA.zeros(Float16, 1)
        reg_rb = CUDA.zeros(UInt8, 1)
        regb = CUDA.zeros(UInt8, 1); regr = CUDA.zeros(UInt8, 1)
    end
    p = TPoisson{T,typeof(x),typeof(L),D,typeof(levels[1].op.reg),typeof(per),typeof(ml),typeof(perdir)}(x, L, z, ml, levels, per, Int16[], perdir, RedBuf(Grid(x)),
        CUDA.ones(Float32, 2), CUDA.zeros(Float32, 2), CUDA.zeros(Float64, 1),
        Dict{GraphKey,Union{Nothing,CuGraphExec}}(), Set{GraphKey}(), dirty,
        gb, ϵb, ϵr, rb, rr, reg_rb, regb, regr, CuVector{Float32}(Float32[1f0, 1f0]), usevrb,
        Int8(0), Int8(0), false, CUDA.zeros(Float32, 4), Dict{Any,Any}(), Set{Any}())
    finish_update!(p)
end
TPoisson(flow::AbstractFlow) = TPoisson(flow.p, flow.μ₀, flow.σ; perdir=flow.perdir, dirty = flow isa TFlow ? flow.dirty : nothing)
function finish_update!(p::TPoisson)
    p.dirty !== nothing && (p.dirty.valid = false)
    foreach(set_reg!, p.levels)       # sets Lreg per level (the fluid value of L)
    return WaterLily.update!(p)
end

# ---------------------------------------------------------------- kernels
# Jacobi: ϵ=r·iD, r ← r-Aϵ (written to rn), x += ϵ
struct RiD{S,O}; r::S; op::O; end
@inline (f::RiD)(I, l) = @inbounds(f.r[l])*getiD(f.op, l)
# Jacobi at cell I: ϵ=r·iD, new residual r-Aϵ into rn (returned), x += ϵ
@inline function jacobi_cell!(I, rn, r, x, op::Op)
    l = lin(op.g, I)
    pr = Pre(AV(r), op, I, l)
    if isdeep(op, l)
        f = Scaled(pr, op.iDreg)
        e = f(I, l)
        w = pr.c - mult_f(op, I, l, f)
    else
        f = RiD(r, op)
        e = f(I, l)
        w = @inbounds(r[l]) - mult_f(op, I, l, f)
    end
    @inbounds rn[l] = w
    @inbounds x[l] += e
    return w
end
function k_jacobi!(lo, hi, rn, r, x, op::Op, fr)
    I, ok = cellidx(lo, hi)
    w = ok ? jacobi_cell!(I, rn, r, x, op) : 0f0
    restrict_block!(fr, I, ok, w)
    return nothing
end
"""
    FusedR(rc, cx, gc)

Restriction fused into the fine Jacobi kernel (`fr` argument; `nothing` = separate
`k_restrict!`). A `launch` block (32×4×2 or 32×8) starting at the even index 2 holds whole
2ᵈ coarsening blocks, so the block sums its new residuals in shared memory, in the order of
`k_restrict!`, writes the coarse residual and zeroes the coarse solution.
"""
struct FusedR{D,S}; rc::S; cx::S; gc::Grid{D}; end
Adapt.@adapt_structure FusedR
@inline restrict_block!(::Nothing, I, ok, w) = nothing
@inline function restrict_block!(fr::FusedR{D}, I, ok, w) where D
    sh = CuStaticSharedArray(Float32, 256)
    t = flat_tid()
    @inbounds sh[t+i32] = ok ? w : 0f0
    sync_threads()
    lead = ok
    @unroll for d in i32:Int32(D)
        lead &= iseven(I[d])
    end
    if lead
        bx = blockDim().x; bxy = blockDim().x*blockDim().y
        s = 0f0
        if D == 3
            for dz in Int32(0):i32, dy in Int32(0):i32, dx in Int32(0):i32
                @inbounds s += sh[t + i32 + dx + dy*bx + dz*bxy]
            end
        else
            for dy in Int32(0):i32, dx in Int32(0):i32
                @inbounds s += sh[t + i32 + dx + dy*bx]
            end
        end
        lc = lin(fr.gc, ntuple(d-> (I[d]+Int32(2)) >> 1, Val(D)))
        @inbounds fr.rc[lc] = s
        @inbounds fr.cx[lc] = 0f0
    end
    return nothing
end
"`FusedR` for the restriction from `fine` to `coarse`, or `nothing` if a block can't hold whole coarse cells."
function fused_restrict(fine::Level{D}, coarse::Level{D}) where D
    gf, gc = fine.op.g, coarse.op.g
    ok = all(fine.c) && all(d-> gf.n[d]-2 == 2*(gc.n[d]-2), 1:D) && D in (2, 3)
    return ok ? FusedR(coarse.r, coarse.x, gc) : nothing
end
# restriction: coarse r = Σ fine r over the 2ᵈ block (semi-coarsening mask c)
function k_restrict!(lo, hi, rc, gc::Grid{D}, rf, gf::Grid{D}, c) where D
    I, ok = cellidx(lo, hi); ok || return
    restrict_cell!(I, rc, gc, rf, gf, c)
    return nothing
end
@inline function restrict_cell!(I, rc, gc::Grid{D}, rf, gf::Grid{D}, c) where D
    J0 = ntuple(d-> c[d] ? Int32(2)*I[d]-Int32(2) : I[d], Val(D))
    l0 = lin(gf, J0)
    s = 0f0
    if D == 3
        for dz in 0:Int(c[3]), dy in 0:Int(c[2]), dx in 0:Int(c[1])
            @inbounds s += rf[l0 + dx*gf.s[1] + dy*gf.s[2] + dz*gf.s[3]]
        end
    else
        for dy in 0:Int(c[2]), dx in 0:Int(c[1])
            @inbounds s += rf[l0 + dx*gf.s[1] + dy*gf.s[2]]
        end
    end
    @inbounds rc[lin(gc, I)] = s
    return nothing
end
# piecewise-constant prolongation of the coarse solution
@inline function down(I::NTuple{D,Int32}, c) where D
    ntuple(d-> c[d] ? (I[d]+Int32(2)) >> i32 : I[d], Val(D))
end
@inline function wrapI(g::Grid{D}, I, per) where D
    ntuple(Val(D)) do d
        (per[d] && I[d]==i32) ? g.n[d]-i32 : (per[d] && I[d]==g.n[d]) ? Int32(2) : I[d]
    end
end
struct Prol{D,S,C,P}; cx::S; gc::Grid{D}; g::Grid{D}; c::C; per::P; end
@inline (f::Prol)(I, l) = @inbounds f.cx[lin(f.gc, down(wrapI(f.g, I, f.per), f.c))]
# increment with ϵ = prolongation(cx): r -= ωAϵ, x += ωϵ
function k_prol_incr!(lo, hi, r, x, op::Op, cx, gc::Grid, c, ωd)
    I, ok = cellidx(lo, hi); ok || return
    prol_cell!(I, r, x, op, cx, gc, c, @inbounds(ωd[1]))
    return nothing
end
@inline function prol_cell!(I, r, x, op::Op, cx, gc::Grid, c, ω)
    l = lin(op.g, I)
    f = Pre(Prol(cx, gc, op.g, c, op.per), op, I, l)
    e = f.c
    @inbounds r[l] -= ω*mult_f(op, I, l, f)
    @inbounds x[l] += ω*e
    return nothing
end
# increment with stored ϵ (optionally the block partials of Σ|r| and max|r|; with `exclb`
# the max skips the cells next to the domain boundary, which a Biot-Savart update changes)
function k_incr!(lo, hi, ps, pm, r, x, ϵ, op::Op{D}, ωd, ::Val{norms}, ::Val{exclb}) where {D, norms, exclb}
    I, ok = cellidx(lo, hi)
    ω = @inbounds ωd[1]
    a = 0f0; m = 0f0
    if ok
        v = incr_cell!(I, r, x, ϵ, op, ω)
        a = abs(v)
        edge = false
        if exclb
            @unroll for d in i32:Int32(D)
                edge |= (I[d] == Int32(2)) | (I[d] == op.g.n[d] - i32)
            end
        end
        m = edge ? 0f0 : a
    end
    norms && block_partial!(ps, pm, a, m)
    return nothing
end
@inline function incr_cell!(I, r, x, ϵ, op::Op, ω)
    l = lin(op.g, I)
    pe = Pre(AV(ϵ), op, I, l)
    v = @inbounds(r[l]) - ω*mult_f(op, I, l, pe)
    @inbounds r[l] = v
    @inbounds x[l] += ω*pe.c
    return v
end
# Red-black Gauss-Seidel half sweep on ϵ, with pairs along the last direction.
# `init`: first sweep, also sets ϵ=r·iD on the partner cell and reads neighbours as r·iD.
function k_gs!(lo, hi, ϵ, r, op::Op{D}, k0::Int32, init::Bool) where D
    Iv, ok = cellidx(lo, hi); ok || return
    gs_cell!(Iv, ϵ, r, op, k0, init)
    return nothing
end
@inline function gs_cell!(Iv, ϵ, r, op::Op{D}, k0::Int32, init::Bool) where D
    g = op.g
    fs = Int32(0)
    @unroll for d in i32:Int32(D-1)
        fs += Iv[d]
    end
    p = (fs + k0) % Int32(2)
    k = Int32(2)*Iv[D] - i32 - p
    I = setj(Iv, D, k)
    l = lin(g, I)
    if init
        kp = Int32(2)*Iv[D] - i32 - (i32 - p)       # partner cell in the pair {2kk-2, 2kk-1}
        if kp <= g.n[D] - i32
            lp = lin(g, setj(Iv, D, kp))
            @inbounds ϵ[lp] = r[lp]*getiD(op, lp)
        end
    end
    k <= g.n[D] - i32 || return             # the last pair can have only one interior cell
    if init
        pr = Pre(AV(r), op, I, l)
        if isdeep(op, l)
            @inbounds ϵ[l] = (pr.c - offdiag_f(op, I, l, Scaled(pr, op.iDreg)))*op.iDreg
        else
            @inbounds ϵ[l] = (r[l] - offdiag_f(op, I, l, RiD(r, op)))*getiD(op, l)
        end
    else
        pe = Pre(AV(ϵ), op, I, l)
        @inbounds ϵ[l] = (r[l] - offdiag_f(op, I, l, pe))*getiD(op, l)
    end
    return nothing
end
# ---------------------------------------------------------------- fused Gauss-Seidel pair
# Half sweeps k0 (red) and k0+1 (black) in one pass, on 3D non-periodic levels: blocks of
# 32×8 threads own an x-y tile with a one-cell halo and march a chunk of z planes, updating
# red at plane z and black at plane z-1 (in-plane neighbours in shared memory, the column in
# registers, the next planes prefetched). ϵ is read from `ϵi` and written to `ϵo`, so blocks
# never see each other's updates. offdiag_f is called with the neighbour values, so the
# result equals two k_gs! launches. In a periodic direction (even length) the halo column or
# plane at index 1 or n stands for the wrapped cell n-1 or 2, which nbm/nbp would read.
const GS2_TX, GS2_TY, GS2_CH = 32, 8, 16
const GS2_CELLS = 2^18
"Neighbour values of cell I for offdiag_f, identified by the neighbour's index tuple."
struct NBV{T}; I::NTuple{3,Int32}; xm::T; xp::T; ym::T; yp::T; zm::T; zp::T; end
@inline function offdiag_f(op::Op{3}, I, l, f::NBV)
    g = op.g
    isreg(op, l) && return op.Lreg * (f.xm + f.xp + f.ym + f.yp + f.zm + f.zp)
    nc = g.nc
    return ((f.xm*@inbounds(op.L[l]) + f.xp*@inbounds(op.L[l+i32])) +
            (f.ym*@inbounds(op.L[l+nc]) + f.yp*@inbounds(op.L[l+nc+g.s[2]]))) +
           (f.zm*@inbounds(op.L[l+Int32(2)*nc]) + f.zp*@inbounds(op.L[l+Int32(2)*nc+g.s[3]]))
end
"A one-element stand-in for the regular flags: the prefetched flag of the cell being updated."
struct Flag <: AbstractVector{UInt8}; v::UInt8; end
@inline Base.getindex(f::Flag, i::Integer) = f.v
Base.size(::Flag) = (1,)
@inline withflag(op::Op, f::UInt8) = Op(op.L, op.Dg, op.iD, Flag(f), op.Lreg, op.Dreg, op.iDreg, op.g, op.per)
# index k in direction j as the cell it stands for (wrapped in a periodic direction)
@inline wrapk(k, n, per::Bool) = per ? (k < Int32(2) ? k + n - Int32(2) : k > n - i32 ? k - n + Int32(2) : k) : k
# (r, regular flag, ϵ) of the column starting at `lcol` on plane z (zeros outside the array)
@inline function gs2_ld(ϵi, r, op, inarray, lcol, z, n3, sz)
    z = wrapk(z, n3, op.per[3])
    ok = inarray & (z >= i32) & (z <= n3)
    l = lcol + (z - i32)*sz
    return (ok ? @inbounds(r[l]) : 0f0), (ok ? @inbounds(op.reg[l]) : 0x00), (ok ? @inbounds(ϵi[l]) : 0f0)
end
# ϵ of the neighbour outside the tile, at offset `off` from cell `l` (0 where there is none)
@inline gs2_halo(ϵi, l, off, ok) = (ok & (off != 0)) ? @inbounds(ϵi[l + off]) : 0f0
# Each thread owns one x-y column and walks up its z planes. At plane z it holds, in registers,
# the values of its column around z (suffixes: `_dn` = z-1, `_c` = z, `_up` = z+1, `_up2` = z+2):
#   e_*    ϵ before the sweeps        r_*, f_*   residual and regular flag
#   red_*  ϵ after the red half sweep (`red_dn2` = z-2)
#   hx, hy ϵ of the neighbour outside the tile in x and y (edge threads only)
# and the block shares, per plane, ϵ before the sweeps (`plane`) and after the red half sweep
# of planes z and z-1 (`redp`, two alternating slots).
function k_gs2!(ϵi, ϵo, r, op::Op{3}, k0::Int32)
    TX, TY, CH = Int32(GS2_TX), Int32(GS2_TY), Int32(GS2_CH)
    g = op.g; n1, n2, n3 = g.n; sy, sz = g.s[2], g.s[3]
    plane = CuStaticSharedArray(Float32, (GS2_TX, GS2_TY))
    redp = CuStaticSharedArray(Float32, (GS2_TX, GS2_TY, 2))

    # ---- the column of this thread. Tiles overlap by two columns: the first and last thread
    # in x and y hold the halo (tx=1 is the column left of the tile's first cell).
    tx = threadIdx().x; ty = threadIdx().y
    x = (blockIdx().x - i32)*(TX - Int32(2)) + tx
    y = (blockIdx().y - i32)*(TY - Int32(2)) + ty
    zfirst = Int32(2) + (blockIdx().z - i32)*CH             # the z chunk of this block
    zlast = min(zfirst + CH - i32, n3 - i32)
    inarray = (x <= n1) & (y <= n2)
    # this thread writes its column: an interior cell that is not in the halo of the tile
    writes = inarray & (x >= Int32(2)) & (x <= n1 - i32) & (y >= Int32(2)) & (y <= n2 - i32) &
             (tx > i32) & (tx < TX) & (ty > i32) & (ty < TY)
    # edge threads: one neighbour is outside the tile (the last active column or row, index n,
    # has its upper neighbour outside the tile too)
    xlo = tx == i32; xhi = (tx == TX) | (x == n1)
    ylo = ty == i32; yhi = (ty == TY) | (y == n2)
    x = wrapk(x, n1, op.per[1]); y = wrapk(y, n2, op.per[2])     # the cell this column stands for
    interior = inarray & (x >= Int32(2)) & (x <= n1 - i32) & (y >= Int32(2)) & (y <= n2 - i32)
    # offset of the neighbour outside the tile (edge threads), wrapped as nbm/nbp
    xoff = xlo ? (op.per[1] & (x == Int32(2)) ? (n1-Int32(3)) : -i32) :
           xhi ? (op.per[1] & (x == n1 - i32) ? -(n1-Int32(3)) : i32) : Int32(0)
    yoff = ylo ? (op.per[2] & (y == Int32(2)) ? (n2-Int32(3))*sy : -sy) :
           yhi ? (op.per[2] & (y == n2 - i32) ? -(n2-Int32(3))*sy : sy) : Int32(0)
    lcol = inarray ? lin(g, (x, y, i32)) : i32               # this column at z=1

    # ---- fill the registers for the first plane of the loop, z = zfirst-1
    _, _, e_dn = gs2_ld(ϵi, r, op, inarray, lcol, zfirst - Int32(2), n3, sz)
    r_c, f_c, e_c = gs2_ld(ϵi, r, op, inarray, lcol, zfirst - i32, n3, sz)
    r_up, f_up, e_up = gs2_ld(ϵi, r, op, inarray, lcol, zfirst, n3, sz)
    zw = wrapk(zfirst - i32, n3, op.per[3])
    l = lcol + (zw - i32)*sz
    ok = interior & (zw >= Int32(2))
    hx = gs2_halo(ϵi, l, xoff, ok)
    hy = gs2_halo(ϵi, l, yoff, ok)
    red_dn2 = 0f0; red_dn = 0f0; r_dn = 0f0; f_dn = 0x00

    # ---- march: red half sweep at plane z, black half sweep at plane z-1. The loop starts
    # one plane below the chunk and ends one above, as the black sweep reads the red values
    # of both z neighbours.
    for z in zfirst-i32:zlast+i32
        zw = wrapk(z, n3, op.per[3])                        # the plane z stands for
        l = lcol + (zw - i32)*sz
        # share this plane and, while the block synchronises, load what the next plane needs
        @inbounds plane[tx, ty] = e_c
        r_up2, f_up2, e_up2 = gs2_ld(ϵi, r, op, inarray, lcol, z + Int32(2), n3, sz)
        zn = wrapk(z + i32, n3, op.per[3])
        okn = interior & (zn >= Int32(2)) & (zn <= n3 - i32)
        ln = lcol + (zn - i32)*sz
        hx_up = gs2_halo(ϵi, ln, xoff, okn)
        hy_up = gs2_halo(ϵi, ln, yoff, okn)
        sync_threads()

        # red half sweep (colour k0) at plane z: all six neighbours hold ϵ from before the sweeps
        red_c = e_c
        if interior & (zw >= Int32(2)) & (zw <= n3 - i32) & isodd(x + y + zw + k0)
            xm = xlo ? hx : @inbounds(plane[tx-1, ty])
            xp = (xhi & !xlo) ? hx : @inbounds(plane[tx+1, ty])
            ym = ylo ? hy : @inbounds(plane[tx, ty-1])
            yp = (yhi & !ylo) ? hy : @inbounds(plane[tx, ty+1])
            I = (x, y, zw); o = withflag(op, f_c)
            red_c = (r_c - offdiag_f(o, I, l, NBV(I, xm, xp, ym, yp, e_dn, e_up)))*getiD(o, l)
        end
        slot = (z & i32) + i32                               # alternates between planes
        @inbounds redp[tx, ty, slot] = red_c
        sync_threads()

        # black half sweep (colour k0+1) at plane z-1: all six neighbours are red-swept. The
        # in-plane ones come from the other slot of `redp`, written one plane ago.
        zb = z - i32
        if writes & (zb >= zfirst)
            lb = lcol + (zb - i32)*sz
            v = red_dn
            if iseven(x + y + zb + k0)
                below = Int32(3) - slot
                I = (x, y, zb); o = withflag(op, f_dn)
                nb = NBV(I, @inbounds(redp[tx-1, ty, below]), @inbounds(redp[tx+1, ty, below]),
                         @inbounds(redp[tx, ty-1, below]), @inbounds(redp[tx, ty+1, below]), red_dn2, red_c)
                v = (r_dn - offdiag_f(o, I, lb, nb))*getiD(o, lb)
            end
            @inbounds ϵo[lb] = v
        end

        # move the registers up one plane
        red_dn2 = red_dn; red_dn = red_c
        e_dn = e_c; e_c = e_up; e_up = e_up2
        r_dn = r_c; r_c = r_up; r_up = r_up2
        f_dn = f_c; f_c = f_up; f_up = f_up2
        hx = hx_up; hy = hy_up
    end
    return nothing
end
# Each block of `k_gs2!` marches its z chunk plane by plane, so it needs many blocks per SM to
# hide the latency; with fewer, two separate half-sweep launches are faster.
const GS2_MIN_BLOCKS_PER_SM = Ref(16)
gs2_blocks(g::Grid{3}) = (cld(Int(g.n[1]) - 2, GS2_TX - 2), cld(Int(g.n[2]) - 2, GS2_TY - 2), cld(Int(g.n[3]) - 2, GS2_CH))
"Use the fused pair on this level: 3D, at least GS2_CELLS cells and GS2_MIN_BLOCKS_PER_SM blocks per SM, no odd periodic length."
usegs2(op::Op{3}) = prod(Int.(op.g.n)) >= GS2_CELLS && !oddper(op) &&
    prod(gs2_blocks(op.g)) >= GS2_MIN_BLOCKS_PER_SM[] * nsm()
usegs2(op::Op) = false
gs2!(ϵi, ϵo, r, op::Op{3}, k0) = @cuda threads=(GS2_TX, GS2_TY) blocks=gs2_blocks(op.g) k_gs2!(ϵi, ϵo, r, op, Int32(k0))

# ---------------------------------------------------------------- V(1_RBGS, 2_RBGS) cycle
# Level 1 splits the correction as `prol(cx) + δz`: the smooth coarse solution `cx` stays in
# Float32 (zero quantization noise on large grids) while the local high-frequency `δz` and
# shifted residual `r̃ = r - A·prol(cx)` run in dynamically scaled Float16 (`sc = 1 / max|r|`),
# aliasing `levels[1].ϵ` (zero extra GPU memory). Coarse levels (l ≥ 2) run in Float32.
@inline pack16(x::Float32, sc::Float32) = Float16(clamp(x * sc, -65000f0, 65000f0))
struct CastF32{S}; a::S; end
@inline (f::CastF32)(I, l) = Float32(@inbounds f.a[l])
# Apply the mean-residual fix (WaterLily.residual!) to `r` in place when |s| > tiny,
# and reduce Σ|r| into `ps` (SLOT_R0 for `k_omega!`). Returns immediately when |s| ≤ tiny
# since `k_resid_src!`/`k_residual!` already populated SLOT_R0.
# Each thread loops over the last dimension with the grid stride, so the launch has few blocks:
# the kernel usually returns at once, and a full-grid launch of early exits costs ~45 µs.
function k_fix_r!(lo, hi, ps, pm, r, op::Op{D}, fixd) where D
    skip_fix(fixd) && return nothing
    t = tid3()
    i = lo[1] + t[1] - i32; j = lo[2] + t[2] - i32
    a = 0f0; m = 0f0
    if D == 3
        ok = (i <= hi[1]) & (j <= hi[2])
        stride = gridDim().z*blockDim().z
        k = lo[D] + t[3] - i32
        while ok & (k <= hi[D])
            l = lin(op.g, (i, j, k))
            v = getiD(op, l) == 0 ? 0f0 : @inbounds(r[l]) - @inbounds(fixd[1])
            @inbounds r[l] = v
            a += abs(v); m = max(m, abs(v))
            k += stride
        end
    else
        ok = i <= hi[1]
        stride = gridDim().y*blockDim().y
        while ok & (j <= hi[2])
            l = lin(op.g, (i, j))
            v = getiD(op, l) == 0 ? 0f0 : @inbounds(r[l]) - @inbounds(fixd[1])
            @inbounds r[l] = v
            a += abs(v); m = max(m, abs(v))
            j += stride
        end
    end
    block_partial!(ps, pm, a, m)
    return nothing
end
# Blocks along the strided dimension of `k_fix_r!`: about 8 blocks per SM in total.
function fix_r!(p, top)
    g = top.op.g; lo, hi = inside_lo(g), inside_hi(g); D = length(lo)
    ext = hi .- lo .+ 1
    th = (32, 8, 1)
    bxy = D == 3 ? (cld(ext[1], th[1]), cld(ext[2], th[2])) : (cld(ext[1], th[1]),)
    nlast = clamp(cld(8nsm(), prod(bxy)), 1, cld(ext[D], th[D]))
    bl = D == 3 ? (bxy..., nlast) : (bxy[1], nlast, 1)
    checkcap(p.red, prod(bl))
    @cuda threads=th blocks=bl k_fix_r!(Int32.(lo), Int32.(hi), p.red.ps, p.red.pm, top.r, top.op, p.fixd)
    return prod(bl)
end
# Split red/black layout on level 1: `gb` has size (cld(n1-2, 2), n2, ...).
# Pair iv = 1:gb.n[1] covers x-indices {2*iv, 2*iv+1} with black at 2*iv+qb, red at 2*iv+(1-qb).
@inline split_lin(gb::Grid{3}, Iv) = i32 + (Iv[1] - i32) + (Iv[2] - i32)*gb.s[2] + (Iv[3] - i32)*gb.s[3]
@inline split_lin(gb::Grid{2}, Iv) = i32 + (Iv[1] - i32) + (Iv[2] - i32)*gb.s[2]
@inline split_lin(gb::Grid{3}, iv, j, k) = i32 + (iv - i32) + (j - i32)*gb.s[2] + (k - i32)*gb.s[3]
@inline split_lin(gb::Grid{2}, iv, j) = i32 + (iv - i32) + (j - i32)*gb.s[2]
@inline split_range(g::Grid{D}, gb::Grid{D}) where D =
    (ntuple(d -> d == 1 ? 1 : 2, D), ntuple(d -> d == 1 ? Int(gb.n[1]) : Int(g.n[d]) - 1, D))

function k_pack_reg!(lo, hi, regb, regr, reg, g::Grid{D}, gb::Grid{D}) where D
    Iv, ok = cellidx(lo, hi); ok || return
    iv = Iv[1]; n1 = g.n[1]
    lb = split_lin(gb, Iv)
    qb = (D == 3 ? (Iv[2] + Iv[3]) : Iv[2]) & i32
    qr = i32 - qb
    ib = Int32(2)*iv + qb
    ib <= n1 - i32 && (@inbounds regb[lb] = reg[lin(g, setj(Iv, 1, ib))])
    ir = Int32(2)*iv + qr
    ir <= n1 - i32 && (@inbounds regr[lb] = reg[lin(g, setj(Iv, 1, ir))])
    return nothing
end
function pack_reg!(p::TPoisson{T,S,V,D}, lo, hi) where {T,S,V,D}
    p.usevrb || return nothing
    g = p.levels[1].op.g; gb = p.gb
    slo = ntuple(d -> d == 1 ? max(1, lo[1] >> 1) : lo[d], D)
    shi = ntuple(d -> d == 1 ? min(Int(gb.n[1]), hi[1] >> 1) : hi[d], D)
    all(slo .<= shi) && launch(k_pack_reg!, slo, shi, p.regb, p.regr, p.levels[1].op.reg, g, gb)
    return nothing
end

@inline function split_pre(arr, op::Op{3}, gb::Grid{3}, I::NTuple{3,Int32}, iv, q, c_val=0f0)
    g = op.g; n1 = g.n[1]; nx_half = gb.n[1]
    i, j, k = I
    xm_iv = (op.per[1] & (i == Int32(2))) ? nx_half : (q == 0 ? iv - i32 : iv)
    xp_iv = (op.per[1] & (i == n1 - i32)) ? i32 : (q == 0 ? iv : iv + i32)
    ym_j = (op.per[2] & (j == Int32(2))) ? g.n[2] - i32 : j - i32
    yp_j = (op.per[2] & (j == g.n[2] - i32)) ? Int32(2) : j + i32
    zm_k = (op.per[3] & (k == Int32(2))) ? g.n[3] - i32 : k - i32
    zp_k = (op.per[3] & (k == g.n[3] - i32)) ? Int32(2) : k + i32
    xm = (!op.per[1] & (i == Int32(2))) ? 0f0 : Float32(@inbounds arr[split_lin(gb, xm_iv, j, k)])
    xp = (!op.per[1] & (i == n1 - i32)) ? 0f0 : Float32(@inbounds arr[split_lin(gb, xp_iv, j, k)])
    ym = (!op.per[2] & (j == Int32(2))) ? 0f0 : Float32(@inbounds arr[split_lin(gb, iv, ym_j, k)])
    yp = (!op.per[2] & (j == g.n[2] - i32)) ? 0f0 : Float32(@inbounds arr[split_lin(gb, iv, yp_j, k)])
    zm = (!op.per[3] & (k == Int32(2))) ? 0f0 : Float32(@inbounds arr[split_lin(gb, iv, j, zm_k)])
    zp = (!op.per[3] & (k == g.n[3] - i32)) ? 0f0 : Float32(@inbounds arr[split_lin(gb, iv, j, zp_k)])
    return Pre(I, c_val, (xm, ym, zm), (xp, yp, zp))
end
@inline function split_pre(arr, op::Op{2}, gb::Grid{2}, I::NTuple{2,Int32}, iv, q, c_val=0f0)
    g = op.g; n1 = g.n[1]; nx_half = gb.n[1]
    i, j = I
    xm_iv = (op.per[1] & (i == Int32(2))) ? nx_half : (q == 0 ? iv - i32 : iv)
    xp_iv = (op.per[1] & (i == n1 - i32)) ? i32 : (q == 0 ? iv : iv + i32)
    ym_j = (op.per[2] & (j == Int32(2))) ? g.n[2] - i32 : j - i32
    yp_j = (op.per[2] & (j == g.n[2] - i32)) ? Int32(2) : j + i32
    xm = (!op.per[1] & (i == Int32(2))) ? 0f0 : Float32(@inbounds arr[split_lin(gb, xm_iv, j)])
    xp = (!op.per[1] & (i == n1 - i32)) ? 0f0 : Float32(@inbounds arr[split_lin(gb, xp_iv, j)])
    ym = (!op.per[2] & (j == Int32(2))) ? 0f0 : Float32(@inbounds arr[split_lin(gb, iv, ym_j)])
    yp = (!op.per[2] & (j == g.n[2] - i32)) ? 0f0 : Float32(@inbounds arr[split_lin(gb, iv, yp_j)])
    return Pre(I, c_val, (xm, ym), (xp, yp))
end

# Pass 1a (level 1, split R/B): black cells of RBGS pre-sweep from ϵ=0 into scaled Float16 `ϵb`.
function k_pre_rb16_sp!(lo, hi, ϵb, r, regb, op::Op{D}, gb::Grid{D}, scd) where D
    Iv, ok = cellidx(lo, hi); ok || return
    g = op.g; iv = Iv[1]
    q = (D == 3 ? (Iv[2] + Iv[3]) : Iv[2]) & i32
    i = Int32(2)*iv + q
    i <= g.n[1] - i32 || return
    I = setj(Iv, 1, i); l = lin(g, I)
    lb = split_lin(gb, Iv)
    o = withflag(op, @inbounds(regb[lb]))
    sc = @inbounds scd[1]
    pr = Pre(AV(r), o, I, l)
    e = isdeep(o, l) ?
        (pr.c - offdiag_f(o, I, l, Scaled(pr, o.iDreg))) * o.iDreg :
        (pr.c - offdiag_f(o, I, l, RiD(r, o))) * getiD(o, l)
    @inbounds ϵb[lb] = pack16(e, sc)
    return nothing
end
# Pass 1a (coarse levels, Float32): black cells of the RBGS pre-sweep from ϵ=0 (x-paired).
function k_pre_rb32!(lo, hi, ϵ, r, op::Op{D}) where D
    Iv, ok = cellidx(lo, hi); ok || return
    g = op.g
    fs = D == 3 ? (Iv[2] + Iv[3]) : Iv[2]
    p = (fs + i32) % Int32(2)
    i = Int32(2)*Iv[1] - i32 - p
    i <= g.n[1] - i32 || return
    I = setj(Iv, 1, i); l = lin(g, I)
    pr = Pre(AV(r), op, I, l)
    e = isdeep(op, l) ?
        (pr.c - offdiag_f(op, I, l, Scaled(pr, op.iDreg))) * op.iDreg :
        (pr.c - offdiag_f(op, I, l, RiD(r, op))) * getiD(op, l)
    @inbounds ϵ[l] = e
    return nothing
end
# Pass 1b: restrict r₁ = r - A·ϵ after the full RBGS pre-sweep. On black cells r₁ ≡ 0;
# on red cells (odd sum(J)) r₁ = -offdiag(ϵ_blk). Writes Float32 `rc` and zeroes `cx`.
function k_restrict_rb!(lo, hi, rc, cx, gc::Grid{D}, ϵb, op::Op{D}, c::Per, scd) where D
    I, ok = cellidx(lo, hi); ok || return
    isc = eltype(ϵb) === Float16 ? @inbounds(scd[2]) : 1f0
    gf = op.g
    J0 = ntuple(d -> c[d] ? Int32(2)*I[d] - Int32(2) : I[d], Val(D))
    fe = CastF32(ϵb)
    s = 0f0
    if D == 3
        for dz in 0:Int(c[3]), dy in 0:Int(c[2]), dx in 0:Int(c[1])
            J = (J0[1] + Int32(dx), J0[2] + Int32(dy), J0[3] + Int32(dz))
            if isodd(J[1] + J[2] + J[3])
                s -= offdiag_f(op, J, lin(gf, J), fe)
            end
        end
    else
        for dy in 0:Int(c[2]), dx in 0:Int(c[1])
            J = (J0[1] + Int32(dx), J0[2] + Int32(dy))
            if isodd(J[1] + J[2])
                s -= offdiag_f(op, J, lin(gf, J), fe)
            end
        end
    end
    lc = lin(gc, I)
    @inbounds rc[lc] = s * isc
    @inbounds cx[lc] = 0f0
    return nothing
end
# Coarse-face deltas `cx[Ic ± δ_j] - cc` for `A·prol(cx)` (at most 1 non-zero per coarsened axis).
@inline function coarse_d1(cx, gc::Grid, Ic, lc, Ij, j, cj::Bool, per, cc::Float32)
    if cj
        lc2 = iseven(Ij) ? nbm(gc, Ic, lc, j, per) : nbp(gc, Ic, lc, j, per)
        return (@inbounds(cx[lc2]) - cc), 0f0
    else
        return (@inbounds(cx[nbm(gc, Ic, lc, j, per)]) - cc),
               (@inbounds(cx[nbp(gc, Ic, lc, j, per)]) - cc)
    end
end
@inline function aprol_terms(cx, gc::Grid{3}, c::Per, per, I, Ic, lc, cc::Float32)
    d1m, d1p = coarse_d1(cx, gc, Ic, lc, I[1], 1, c[1], per, cc)
    d2m, d2p = coarse_d1(cx, gc, Ic, lc, I[2], 2, c[2], per, cc)
    d3m, d3p = coarse_d1(cx, gc, Ic, lc, I[3], 3, c[3], per, cc)
    return (d1m, d2m, d3m), (d1p, d2p, d3p)
end
@inline function aprol_terms(cx, gc::Grid{2}, c::Per, per, I, Ic, lc, cc::Float32)
    d1m, d1p = coarse_d1(cx, gc, Ic, lc, I[1], 1, c[1], per, cc)
    d2m, d2p = coarse_d1(cx, gc, Ic, lc, I[2], 2, c[2], per, cc)
    return (d1m, d2m), (d1p, d2p)
end
@inline function aprol_irreg(op::Op{3}, I, l, c::Per, dm, dp)
    g = op.g; nc = g.nc
    s = c[1] ? @inbounds(op.L[l + (iseven(I[1]) ? Int32(0) : i32)]) * dm[1] :
               (@inbounds(op.L[l]) * dm[1] + @inbounds(op.L[l + i32]) * dp[1])
    s += c[2] ? @inbounds(op.L[l + nc + (iseven(I[2]) ? Int32(0) : g.s[2])]) * dm[2] :
                (@inbounds(op.L[l + nc]) * dm[2] + @inbounds(op.L[l + nc + g.s[2]]) * dp[2])
    s += c[3] ? @inbounds(op.L[l + Int32(2)*nc + (iseven(I[3]) ? Int32(0) : g.s[3])]) * dm[3] :
                (@inbounds(op.L[l + Int32(2)*nc]) * dm[3] + @inbounds(op.L[l + Int32(2)*nc + g.s[3]]) * dp[3])
    return s
end
@inline function aprol_irreg(op::Op{2}, I, l, c::Per, dm, dp)
    g = op.g; nc = g.nc
    s = c[1] ? @inbounds(op.L[l + (iseven(I[1]) ? Int32(0) : i32)]) * dm[1] :
               (@inbounds(op.L[l]) * dm[1] + @inbounds(op.L[l + i32]) * dp[1])
    s += c[2] ? @inbounds(op.L[l + nc + (iseven(I[2]) ? Int32(0) : g.s[2])]) * dm[2] :
                (@inbounds(op.L[l + nc]) * dm[2] + @inbounds(op.L[l + nc + g.s[2]]) * dp[2])
    return s
end
@inline aprol_regsum(dm::NTuple{3,Float32}, dp::NTuple{3,Float32}) = dm[1] + dp[1] + dm[2] + dp[2] + dm[3] + dp[3]
@inline aprol_regsum(dm::NTuple{2,Float32}, dp::NTuple{2,Float32}) = dm[1] + dp[1] + dm[2] + dp[2]

# Pass 1b (level 1, split R/B): restrict r₁ = -offdiag(ϵb) over red cells into `rc`, zero `cx`.
function k_restrict_rb_sp!(lo, hi, rc, cx, gc::Grid{D}, ϵb, regr, op::Op{D}, gb::Grid{D}, c::Per, scd) where D
    Ic, ok = cellidx(lo, hi); ok || return
    isc = @inbounds scd[2]
    gf = op.g
    J0 = ntuple(d -> c[d] ? Int32(2)*Ic[d] - Int32(2) : Ic[d], Val(D))
    s = 0f0
    if D == 3
        for dz in Int32(0):Int32(c[3]), dy in Int32(0):Int32(c[2]), dx in Int32(0):Int32(c[1])
            i = J0[1] + dx; j = J0[2] + dy; k = J0[3] + dz
            if isodd(i + j + k)
                iv = i >> 1; q = i & i32
                J = (i, j, k); l = lin(gf, J)
                o = withflag(op, @inbounds(regr[split_lin(gb, iv, j, k)]))
                s -= offdiag_f(o, J, l, split_pre(ϵb, o, gb, J, iv, q))
            end
        end
    else
        for dy in Int32(0):Int32(c[2]), dx in Int32(0):Int32(c[1])
            i = J0[1] + dx; j = J0[2] + dy
            if isodd(i + j)
                iv = i >> 1; q = i & i32
                J = (i, j); l = lin(gf, J)
                o = withflag(op, @inbounds(regr[split_lin(gb, iv, j)]))
                s -= offdiag_f(o, J, l, split_pre(ϵb, o, gb, J, iv, q))
            end
        end
    end
    lc = lin(gc, Ic)
    @inbounds rc[lc] = s * isc
    @inbounds cx[lc] = 0f0
    return nothing
end

# Pass 2 (level 1, split R/B): writes `rb`/`rr` = pack16(r - A·prol(cx)) and runs first red GS sweep into `ϵr`.
function k_prol_dz_sp!(lo, hi, ϵb, ϵr, rb, rr, regb, regr, cx, gc::Grid{D}, c::Per, r, op::Op{D}, gb::Grid{D}, scd) where D
    Iv, ok = cellidx(lo, hi); ok || return
    sc = @inbounds scd[1]; isc = @inbounds scd[2]
    g = op.g; n1 = g.n[1]; iv = Iv[1]
    lb = split_lin(gb, Iv)
    qb = (D == 3 ? (Iv[2] + Iv[3]) : Iv[2]) & i32
    qr = i32 - qb

    ib = Int32(2)*iv + qb
    if ib <= n1 - i32
        Ib = setj(Iv, 1, ib); l = lin(g, Ib)
        Ic = down(Ib, c); lc = lin(gc, Ic)
        cc = @inbounds cx[lc]
        dm, dp = aprol_terms(cx, gc, c, op.per, Ib, Ic, lc, cc)
        ob = withflag(op, @inbounds(regb[lb]))
        ap = isreg(ob, l) ? op.Lreg * aprol_regsum(dm, dp) : aprol_irreg(ob, Ib, l, c, dm, dp)
        @inbounds rb[lb] = pack16(@inbounds(r[l]) - ap, sc)
    end

    ir = Int32(2)*iv + qr
    if ir <= n1 - i32
        Ir = setj(Iv, 1, ir); l = lin(g, Ir)
        Ic = down(Ir, c); lc = lin(gc, Ic)
        cc = @inbounds cx[lc]
        dm, dp = aprol_terms(cx, gc, c, op.per, Ir, Ic, lc, cc)
        orr = withflag(op, @inbounds(regr[lb]))
        reg = isreg(orr, l)
        ap = reg ? op.Lreg * aprol_regsum(dm, dp) : aprol_irreg(orr, Ir, l, c, dm, dp)
        rt = @inbounds(r[l]) - ap
        @inbounds rr[lb] = pack16(rt, sc)
        pe = split_pre(ϵb, orr, gb, Ir, iv, qr)
        od = reg ? op.Lreg * pre_odsum(pe) : offdiag_f(orr, Ir, l, pe)
        iD = reg ? op.iDreg : @inbounds(op.iD[l])
        @inbounds ϵr[lb] = pack16((rt - isc * od) * iD, sc)
    end
    return nothing
end
# Simple prolongation `z = ϵ + prol(cx)` when coarse level uses `gs2!` for all 4 sweeps.
function k_vprol_add!(lo, hi, zb, ϵb, cx, gc::Grid{D}, c::Per, op::Op{D}) where D
    I, ok = cellidx(lo, hi); ok || return
    l = lin(op.g, I)
    @inbounds zb[l] = ϵb[l] + cx[lin(gc, down(I, c))]
    return nothing
end
# Pass 2 (coarse levels, Float32): fused prolongation (`ϵb + prol(cx)`) and first red GS sweep.
@inline function cnb_pair(cx, gc::Grid, Ic, lc, Ij, j, cj::Bool, per, cc::Float32)
    if cj
        if iseven(Ij)
            return @inbounds(cx[nbm(gc, Ic, lc, j, per)]), cc
        else
            return cc, @inbounds(cx[nbp(gc, Ic, lc, j, per)])
        end
    else
        return @inbounds(cx[nbm(gc, Ic, lc, j, per)]), @inbounds(cx[nbp(gc, Ic, lc, j, per)])
    end
end
function k_vprol_red!(lo, hi, zb, ϵb, cx, gc::Grid{D}, c::Per, rb, op::Op{D}) where D
    I, ok = cellidx(lo, hi); ok || return
    g, per = op.g, op.per
    l = lin(g, I)
    Ic = down(I, c); lc = lin(gc, Ic)
    cc = @inbounds cx[lc]
    sidx = D == 3 ? (I[1] + I[2] + I[3]) : (I[1] + I[2])
    if iseven(sidx)
        @inbounds zb[l] = ϵb[l] + cc
    else
        em = PreOff(AV(ϵb), op, I, l)
        if D == 3
            cm1, cp1 = cnb_pair(cx, gc, Ic, lc, I[1], 1, c[1], per, cc)
            cm2, cp2 = cnb_pair(cx, gc, Ic, lc, I[2], 2, c[2], per, cc)
            cm3, cp3 = cnb_pair(cx, gc, Ic, lc, I[3], 3, c[3], per, cc)
            pe = Pre(I, 0f0, (em.m[1] + cm1, em.m[2] + cm2, em.m[3] + cm3),
                             (em.p[1] + cp1, em.p[2] + cp2, em.p[3] + cp3))
        else
            cm1, cp1 = cnb_pair(cx, gc, Ic, lc, I[1], 1, c[1], per, cc)
            cm2, cp2 = cnb_pair(cx, gc, Ic, lc, I[2], 2, c[2], per, cc)
            pe = Pre(I, 0f0, (em.m[1] + cm1, em.m[2] + cm2),
                             (em.p[1] + cp1, em.p[2] + cp2))
        end
        @inbounds zb[l] = (@inbounds(rb[l]) - offdiag_f(op, I, l, pe)) * getiD(op, l)
    end
    return nothing
end
# Single RBGS half sweep on split Float16 buffers (level 1): coalesced unit-stride reads/writes.
function k_vgs_sp!(lo, hi, outc, inc, rc, regc, op::Op{D}, gb::Grid{D}, k0::Int32) where D
    Iv, ok = cellidx(lo, hi); ok || return
    g = op.g; iv = Iv[1]
    fs = D == 3 ? (Iv[2] + Iv[3]) : Iv[2]
    q = (fs + k0 - i32) & i32
    i = Int32(2)*iv + q
    i <= g.n[1] - i32 || return
    I = setj(Iv, 1, i); l = lin(g, I)
    lb = split_lin(gb, Iv)
    o = withflag(op, @inbounds(regc[lb]))
    pe = split_pre(inc, o, gb, I, iv, q)
    v = (Float32(@inbounds rc[lb]) - offdiag_f(o, I, l, pe)) * getiD(o, l)
    @inbounds outc[lb] = pack16(v, 1f0)
    return nothing
end
# Single RBGS half sweep on Float32 (coarse levels), paired along x.
function k_vgs_s!(lo, hi, zb, rb, op::Op{D}, k0::Int32) where D
    Iv, ok = cellidx(lo, hi); ok || return
    g = op.g
    fs = D == 3 ? (Iv[2] + Iv[3]) : Iv[2]
    p = (fs + k0) % Int32(2)
    i = Int32(2)*Iv[1] - i32 - p
    i <= g.n[1] - i32 || return
    I = setj(Iv, 1, i); l = lin(g, I)
    pe = PreOff(AV(zb), op, I, l)
    @inbounds zb[l] = (rb[l] - offdiag_f(op, I, l, pe)) * getiD(op, l)
    return nothing
end
# Coarse-level final black GS sweep: copies red cells and updates black cells directly into `xb`.
function k_vblk_coarse!(lo, hi, xb, zb, rb, op::Op{D}) where D
    I, ok = cellidx(lo, hi); ok || return
    g = op.g; l = lin(g, I)
    sidx = D == 3 ? (I[1] + I[2] + I[3]) : (I[1] + I[2])
    if isodd(sidx)
        @inbounds xb[l] = zb[l]
    else
        pe = PreOff(AV(zb), op, I, l)
        @inbounds xb[l] = (@inbounds(rb[l]) - offdiag_f(op, I, l, pe)) * getiD(op, l)
    end
    return nothing
end
# Level-1 FP32 outer update on split R/B buffers: `r -= ω·(A·prol(cx) + A·(δz/sc))`, `x += ω·(prol(cx) + δz/sc)`.
# Loads of one cell for `incr_cell_sp!`, issued before either cell of the pair stores r and x.
struct IncrPre{D}; l::Int32; cc::Float32; dm::NTuple{D,Float32}; dp::NTuple{D,Float32}; rl::Float32; xl::Float32; end
@inline function IncrPre(I::NTuple{D,Int32}, r, x, cx, gc::Grid{D}, c::Per, op::Op{D}) where D
    l = lin(op.g, I)
    Ic = down(I, c); lc = lin(gc, Ic)
    cc = @inbounds cx[lc]
    dm, dp = aprol_terms(cx, gc, c, op.per, I, Ic, lc, cc)
    return IncrPre{D}(l, cc, dm, dp, @inbounds(r[l]), @inbounds(x[l]))
end
@inline function incr_cell_sp!(I::NTuple{D,Int32}, r, x, l::Int32, rl::Float32, xl::Float32, cc::Float32,
                               dm::NTuple{D,Float32}, dp::NTuple{D,Float32}, ec::Float32, pe::Pre{D}, o::Op{D},
                               c::Per, ω, isc, ::Val{exclb}) where {D,exclb}
    g = o.g
    if isreg(o, l)
        az = o.Lreg * (aprol_regsum(dm, dp) + isc * (pre_odsum(pe) - Float32(2D) * ec))
    else
        az = aprol_irreg(o, I, l, c, dm, dp) + isc * mult_f(o, I, l, pe)
    end
    v = rl - ω * az
    @inbounds r[l] = v
    @inbounds x[l] = xl + ω * (cc + isc * ec)
    av = abs(v)
    edge = false
    if exclb
        @unroll for d in i32:Int32(D)
            edge |= (I[d] == Int32(2)) | (I[d] == g.n[d] - i32)
        end
    end
    return av, (edge ? 0f0 : av)
end
function k_incr_dz_sp2!(lo, hi, ps, pm, r, x, ϵb, ϵr, regb, regr, cx, gc::Grid{D}, c::Per, op::Op{D}, gb::Grid{D}, ωd, scd, ex::Val{exclb}) where {D,exclb}
    Iv, ok = cellidx(lo, hi)
    ω = @inbounds ωd[1]; isc = @inbounds scd[2]
    a_sum = 0f0; m_max = 0f0
    if ok
        g = op.g; n1 = g.n[1]; nx_half = gb.n[1]; iv = Iv[1]
        lb = split_lin(gb, Iv)
        qb = (D == 3 ? (Iv[2] + Iv[3]) : Iv[2]) & i32
        qr = i32 - qb
        eb_c = Float32(@inbounds ϵb[lb])
        er_c = Float32(@inbounds ϵr[lb])
        ob = withflag(op, @inbounds(regb[lb]))
        orr = withflag(op, @inbounds(regr[lb]))
        if D == 3
            j, k = Iv[2], Iv[3]
            ym_j = (op.per[2] & (j == Int32(2))) ? g.n[2] - i32 : j - i32
            yp_j = (op.per[2] & (j == g.n[2] - i32)) ? Int32(2) : j + i32
            zm_k = (op.per[3] & (k == Int32(2))) ? g.n[3] - i32 : k - i32
            zp_k = (op.per[3] & (k == g.n[3] - i32)) ? Int32(2) : k + i32
            lym = split_lin(gb, iv, ym_j, k); lyp = split_lin(gb, iv, yp_j, k)
            lzm = split_lin(gb, iv, j, zm_k); lzp = split_lin(gb, iv, j, zp_k)
            prev_iv = (op.per[1] & (iv == i32)) ? nx_half : iv - i32
            next_iv = (op.per[1] & (iv == nx_half)) ? i32 : iv + i32
            lprev = split_lin(gb, prev_iv, j, k); lnext = split_lin(gb, next_iv, j, k)
            er_prev = Float32(@inbounds ϵr[lprev]); er_next = Float32(@inbounds ϵr[lnext])
            er_ym = Float32(@inbounds ϵr[lym]); er_yp = Float32(@inbounds ϵr[lyp])
            er_zm = Float32(@inbounds ϵr[lzm]); er_zp = Float32(@inbounds ϵr[lzp])
            eb_prev = Float32(@inbounds ϵb[lprev]); eb_next = Float32(@inbounds ϵb[lnext])
            eb_ym = Float32(@inbounds ϵb[lym]); eb_yp = Float32(@inbounds ϵb[lyp])
            eb_zm = Float32(@inbounds ϵb[lzm]); eb_zp = Float32(@inbounds ϵb[lzp])

            ib = Int32(2)*iv + qb; ir = Int32(2)*iv + qr
            Ib = (ib, j, k); Ir = (ir, j, k)
            okb = ib <= n1 - i32; okr = ir <= n1 - i32
            Ib_c = (min(ib, n1 - i32), j, k); Ir_c = (min(ir, n1 - i32), j, k)
            lbf = lin(g, Ib_c); lrf = lin(g, Ir_c)
            # Both cells' coarse/r/x loads issued before either cell's stores; deduplicate cx when c[1].
            if c[1]
                Ic_p = (iv + i32, c[2] ? (j + Int32(2)) >> i32 : j, c[3] ? (k + Int32(2)) >> i32 : k)
                lc_p = lin(gc, Ic_p)
                cc_p = @inbounds cx[lc_p]
                d2m_p, d2p_p = coarse_d1(cx, gc, Ic_p, lc_p, j, 2, c[2], op.per, cc_p)
                d3m_p, d3p_p = coarse_d1(cx, gc, Ic_p, lc_p, k, 3, c[3], op.per, cc_p)
                dx_ev = @inbounds(cx[nbm(gc, Ic_p, lc_p, 1, op.per)]) - cc_p
                dx_od = @inbounds(cx[nbp(gc, Ic_p, lc_p, 1, op.per)]) - cc_p
                rb_v = @inbounds r[lbf]; xb_v = @inbounds x[lbf]
                rr_v = @inbounds r[lrf]; xr_v = @inbounds x[lrf]
                if okb
                    xm = (!op.per[1] & (ib == Int32(2))) ? 0f0 : (qb == 0 ? er_prev : er_c)
                    xp = (!op.per[1] & (ib == n1 - i32)) ? 0f0 : (qb == 0 ? er_c : er_next)
                    ym = (!op.per[2] & (j == Int32(2))) ? 0f0 : er_ym
                    yp = (!op.per[2] & (j == g.n[2] - i32)) ? 0f0 : er_yp
                    zm = (!op.per[3] & (k == Int32(2))) ? 0f0 : er_zm
                    zp = (!op.per[3] & (k == g.n[3] - i32)) ? 0f0 : er_zp
                    av, mv = incr_cell_sp!(Ib, r, x, lbf, rb_v, xb_v, cc_p,
                                           (qb == Int32(0) ? dx_ev : dx_od, d2m_p, d3m_p), (0f0, d2p_p, d3p_p),
                                           eb_c, Pre(Ib, eb_c, (xm, ym, zm), (xp, yp, zp)), ob, c, ω, isc, ex)
                    a_sum += av; m_max = max(m_max, mv)
                end
                if okr
                    xm = (!op.per[1] & (ir == Int32(2))) ? 0f0 : (qr == 0 ? eb_prev : eb_c)
                    xp = (!op.per[1] & (ir == n1 - i32)) ? 0f0 : (qr == 0 ? eb_c : eb_next)
                    ym = (!op.per[2] & (j == Int32(2))) ? 0f0 : eb_ym
                    yp = (!op.per[2] & (j == g.n[2] - i32)) ? 0f0 : eb_yp
                    zm = (!op.per[3] & (k == Int32(2))) ? 0f0 : eb_zm
                    zp = (!op.per[3] & (k == g.n[3] - i32)) ? 0f0 : eb_zp
                    av, mv = incr_cell_sp!(Ir, r, x, lrf, rr_v, xr_v, cc_p,
                                           (qr == Int32(0) ? dx_ev : dx_od, d2m_p, d3m_p), (0f0, d2p_p, d3p_p),
                                           er_c, Pre(Ir, er_c, (xm, ym, zm), (xp, yp, zp)), orr, c, ω, isc, ex)
                    a_sum += av; m_max = max(m_max, mv)
                end
            else
                ipb = IncrPre(Ib_c, r, x, cx, gc, c, op)
                ipr = IncrPre(Ir_c, r, x, cx, gc, c, op)
                if okb
                    xm = (!op.per[1] & (ib == Int32(2))) ? 0f0 : (qb == 0 ? er_prev : er_c)
                    xp = (!op.per[1] & (ib == n1 - i32)) ? 0f0 : (qb == 0 ? er_c : er_next)
                    ym = (!op.per[2] & (j == Int32(2))) ? 0f0 : er_ym
                    yp = (!op.per[2] & (j == g.n[2] - i32)) ? 0f0 : er_yp
                    zm = (!op.per[3] & (k == Int32(2))) ? 0f0 : er_zm
                    zp = (!op.per[3] & (k == g.n[3] - i32)) ? 0f0 : er_zp
                    av, mv = incr_cell_sp!(Ib, r, x, lbf, ipb.rl, ipb.xl, ipb.cc, ipb.dm, ipb.dp,
                                           eb_c, Pre(Ib, eb_c, (xm, ym, zm), (xp, yp, zp)), ob, c, ω, isc, ex)
                    a_sum += av; m_max = max(m_max, mv)
                end
                if okr
                    xm = (!op.per[1] & (ir == Int32(2))) ? 0f0 : (qr == 0 ? eb_prev : eb_c)
                    xp = (!op.per[1] & (ir == n1 - i32)) ? 0f0 : (qr == 0 ? eb_c : eb_next)
                    ym = (!op.per[2] & (j == Int32(2))) ? 0f0 : eb_ym
                    yp = (!op.per[2] & (j == g.n[2] - i32)) ? 0f0 : eb_yp
                    zm = (!op.per[3] & (k == Int32(2))) ? 0f0 : eb_zm
                    zp = (!op.per[3] & (k == g.n[3] - i32)) ? 0f0 : eb_zp
                    av, mv = incr_cell_sp!(Ir, r, x, lrf, ipr.rl, ipr.xl, ipr.cc, ipr.dm, ipr.dp,
                                           er_c, Pre(Ir, er_c, (xm, ym, zm), (xp, yp, zp)), orr, c, ω, isc, ex)
                    a_sum += av; m_max = max(m_max, mv)
                end
            end
        else
            ib = Int32(2)*iv + qb; ir = Int32(2)*iv + qr
            Ib = (ib, Iv[2]); Ir = (ir, Iv[2])
            okb = ib <= n1 - i32; okr = ir <= n1 - i32
            ipb = IncrPre((min(ib, n1 - i32), Iv[2]), r, x, cx, gc, c, op)
            ipr = IncrPre((min(ir, n1 - i32), Iv[2]), r, x, cx, gc, c, op)
            if okb
                av, mv = incr_cell_sp!(Ib, r, x, ipb.l, ipb.rl, ipb.xl, ipb.cc, ipb.dm, ipb.dp,
                                       eb_c, split_pre(ϵr, ob, gb, Ib, iv, qb, eb_c), ob, c, ω, isc, ex)
                a_sum += av; m_max = max(m_max, mv)
            end
            if okr
                av, mv = incr_cell_sp!(Ir, r, x, ipr.l, ipr.rl, ipr.xl, ipr.cc, ipr.dm, ipr.dp,
                                       er_c, split_pre(ϵb, orr, gb, Ir, iv, qr, er_c), orr, c, ω, isc, ex)
                a_sum += av; m_max = max(m_max, mv)
            end
        end
    end
    block_partial!(ps, pm, a_sum, m_max)
    return nothing
end
function k_set_scale!(scd, maxs, slot::Int32)
    rm = Float32(@inbounds maxs[slot])
    sc = rm > 1f-30 ? inv(rm) : 1f0
    @inbounds scd[1] = sc; @inbounds scd[2] = inv(sc)
    return nothing
end
function k_set_scale_val!(scd, rm::Float32)
    sc = rm > 1f-30 ? inv(rm) : 1f0
    @inbounds scd[1] = sc; @inbounds scd[2] = inv(sc)
    return nothing
end

# perBC! for a scalar field
function k_perbc!(lo, hi, j, a, g::Grid)
    I, ok = faceidx(lo, hi, j); ok || return
    l1 = lin(g, I); sj = g.s[j]; nj = g.n[j]
    @inbounds a[l1] = a[l1 + (nj-Int32(2))*sj]
    @inbounds a[l1 + (nj-i32)*sj] = a[l1 + sj]
    return nothing
end
function perBC!(a, g::Grid{D}, per) where D
    for j in 1:D
        per[j] || continue
        launch_face(k_perbc!, ntuple(_->1,D), ntuple(d-> d==j ? 1 : Int(g.n[d]), D), j, a, g)
    end
end

# ---------------------------------------------------------------- lazily corrected residual
# rc = iD==0 ? 0 : r-s, with s = Σr/nsolve applied only when |s|>tiny (WaterLily.residual!)
struct Rc{S,O}; r::S; op::O; s::Float32; apply::Bool; end
@inline function (f::Rc)(I, l)
    v = @inbounds f.r[l]
    return f.apply ? (getiD(f.op, l) == 0 ? 0f0 : v - f.s) : v
end
struct RcD{S,O}; rc::Rc{S,O}; end
@inline (f::RcD)(I, l) = f.rc(I, l)*getiD(f.rc.op, l)
@inline function make_rc(r, op, fixd)
    s = @inbounds fixd[1]
    return Rc(r, op, s, abs(s) > @inbounds(fixd[2]))
end
# s = Σr/nsolve, once per solve (a Float64 division per thread is slow on GeForce cards)
function k_mkfix!(fixd, sums, nsd)
    @inbounds fixd[1] = Float32(sums[SLOT_RSUM] / nsd[1])
    return nothing
end
# Jacobi on the corrected residual; partial Σ|rc|, max|rc| (the initial residual norms)
function k_jacobi_fix!(lo, hi, ps, pm, rn, r, x, op::Op, fixd, fr)
    I, ok = cellidx(lo, hi)
    a = 0f0; w = 0f0
    if ok
        l = lin(op.g, I)
        pr = Pre(AV(r), op, I, l)
        rc = make_rc(r, op, fixd)
        v = rc(I, l)
        if isdeep(op, l)
            w = v - mult_f(op, I, l, ShiftScaled(pr, rc.s, rc.apply, op.iDreg))
            @inbounds x[l] += v*op.iDreg
        else
            w = v - mult_f(op, I, l, RcD(rc))
            @inbounds x[l] += v*getiD(op, l)
        end
        @inbounds rn[l] = w
        a = abs(v)
    end
    restrict_block!(fr, I, ok, w)
    block_partial!(ps, pm, a, a)
    return nothing
end

# ---------------------------------------------------------------- solver pieces
function jacobi!(lv::Level, fr=nothing)
    g = lv.op.g
    launch(k_jacobi!, inside_lo(g), inside_hi(g), lv.ϵ, lv.r, lv.x, lv.op, fr)
    lv.r, lv.ϵ = lv.ϵ, lv.r
end
gs_range(g::Grid{D}) where D = (inside_lo(g), ntuple(d-> d==D ? cld(Int(g.n[d]),2) : Int(g.n[d])-1, D))
gs_range_x(g::Grid{D}) where D = (inside_lo(g), ntuple(d-> d==1 ? cld(Int(g.n[1]),2) : Int(g.n[d])-1, D))
function k_rid!(lo, hi, ϵ, r, op::Op)
    I, ok = cellidx(lo, hi); ok || return
    l = lin(op.g, I)
    @inbounds ϵ[l] = r[l]*getiD(op, l)
    return nothing
end
# An odd periodic length puts the first and last interior cells, which are neighbours across
# the wrap, in the same red-black colour. Reading the wrapped neighbour would then race with
# its update, so such levels read the periodic ghosts, filled once before the sweeps
# (as WaterLily.GaussSeidelRB!).
oddper(op::Op{D}) where D = any(d-> op.per[d] && isodd(op.g.n[d]), 1:D)
noper(op::Op{D}) where D = Op(op.L, op.Dg, op.iD, op.reg, op.Lreg, op.Dreg, op.iDreg, op.g, Per(ntuple(_->false, D)))
function smooth!(lv::Level{D,T}, ωd, red::RedBuf, norms::Bool=false; it=4, exclb=false) where {D,T}
    g = lv.op.g
    lo, hi = gs_range(g)
    if oddper(lv.op)
        launch(k_rid!, inside_lo(g), inside_hi(g), lv.ϵ, lv.r, lv.op)
        perBC!(lv.ϵ, g, lv.op.per)
        op = noper(lv.op)
        for i in 1:it
            launch(k_gs!, lo, hi, lv.ϵ, lv.r, op, Int32(i), false)
        end
    elseif it == 4 && usegs2(lv.op)
        # sweeps 1 and 2 on z (scratch during the solve), the fused pair 3,4 from z into ϵ
        launch(k_gs!, lo, hi, lv.z, lv.r, lv.op, Int32(1), true)
        launch(k_gs!, lo, hi, lv.z, lv.r, lv.op, Int32(2), false)
        gs2!(lv.z, lv.ϵ, lv.r, lv.op, 3)
    else
        for i in 1:it
            launch(k_gs!, lo, hi, lv.ϵ, lv.r, lv.op, Int32(i), i==1)
        end
    end
    if norms
        red_launch(k_incr!, inside_lo(g), inside_hi(g), red, SLOT_R, lv.r, lv.x, lv.ϵ, lv.op, ωd, Val(true), Val(exclb))
    else
        launch(k_incr!, inside_lo(g), inside_hi(g), red.ps, red.pm, lv.r, lv.x, lv.ϵ, lv.op, ωd, Val(false), Val(false))
    end
end
# V-cycle below level l. With `fix`, the fine residual still needs the global correction
# (see `Rc`), which is applied inside the fine Jacobi (norms into SLOT_R0).
function vcycle!(p::TPoisson{T}, l, fix::Bool=false) where T
    fine, coarse = p.levels[l], p.levels[l+1]
    fr = fused_restrict(fine, coarse)
    if !fix
        jacobi!(fine, fr)
    else
        g = fine.op.g
        @cuda k_mkfix!(p.fixd, p.red.s, p.nsd)
        red_launch(k_jacobi_fix!, inside_lo(g), inside_hi(g), p.red, SLOT_R0, fine.ϵ, fine.r, fine.x, fine.op, p.fixd, fr)
        fine.r, fine.ϵ = fine.ϵ, fine.r
    end
    gc = coarse.op.g
    if fr === nothing
        launch(k_restrict!, inside_lo(gc), inside_hi(gc), coarse.r, gc, fine.r, fine.op.g, fine.c)
        fill!(coarse.x, 0)
    end
    if l+1 == bottom_index(p)
        bottom!(p, l+1)
    else
        l+1 < length(p.levels) && vcycle!(p, l+1)
        smooth!(coarse, p.ωd, p.red)
    end
    g = fine.op.g
    launch(k_prol_incr!, inside_lo(g), inside_hi(g), fine.r, fine.x, fine.op, coarse.x, gc, fine.c, p.ωd)
end

# ---------------------------------------------------------------- small coarse levels
# On levels of a few thousand cells every kernel is a few µs of launch overhead. The V-cycle
# below such a level runs as one single-block kernel, with block barriers between the passes
# of the separate kernels and the same cell functions, so the results are identical.
const BOTTOM_CELLS = 2048
"Kernel-side view of one level for `k_bottom!` (`ϵ`, `r` as before the V-cycle's swap)."
struct DLevel{O,S,C}; op::O; x::S; ϵ::S; r::S; c::C; end
Adapt.@adapt_structure DLevel
@inline boxlen(e::NTuple{3,Int32}) = e[1]*e[2]*e[3]
@inline boxlen(e::NTuple{2,Int32}) = e[1]*e[2]
@inline function unravel(k::Int32, lo::NTuple{3,Int32}, e::NTuple{3,Int32})
    q = Base.udiv_int(k, e[1])
    z = Base.udiv_int(q, e[2])
    return (lo[1] + k - q * e[1], lo[2] + q - z * e[2], lo[3] + z)
end
@inline function unravel(k::Int32, lo::NTuple{2,Int32}, e::NTuple{2,Int32})
    q = Base.udiv_int(k, e[1])
    return (lo[1] + k - q * e[1], lo[2] + q)
end
@inline inner(g::Grid{D}) where D = (ntuple(_->Int32(2), Val(D)), ntuple(d-> g.n[d]-Int32(2), Val(D)))
# each pass: thread t takes cells t, t+nt, … of its box, then the block synchronises
@inline function b_jacobi!(op::Op, rn, r, x)
    lo, e = inner(op.g); k = threadIdx().x - i32
    while k < boxlen(e)
        jacobi_cell!(unravel(k, lo, e), rn, r, x, op)
        k += blockDim().x
    end
    sync_threads()
end
@inline function b_restrict_zero!(rc, cx, gc::Grid, rf, gf::Grid, c)
    lo, e = inner(gc); k = threadIdx().x - i32
    while k < boxlen(e)
        restrict_cell!(unravel(k, lo, e), rc, gc, rf, gf, c)
        k += blockDim().x
    end
    k = threadIdx().x
    while k <= length(cx)
        @inbounds cx[k] = 0f0
        k += blockDim().x
    end
    sync_threads()
end
@inline function b_smooth!(op::Op{D}, ϵ, r, x, ω) where D
    g = op.g
    lo = ntuple(_->Int32(2), Val(D))
    e = ntuple(d-> d == D ? cld(g.n[d], Int32(2)) - i32 : g.n[d] - Int32(2), Val(D))
    for i in i32:Int32(4)
        k = threadIdx().x - i32
        while k < boxlen(e)
            gs_cell!(unravel(k, lo, e), ϵ, r, op, i, i == i32)
            k += blockDim().x
        end
        sync_threads()
    end
    lo, e = inner(g); k = threadIdx().x - i32
    while k < boxlen(e)
        incr_cell!(unravel(k, lo, e), r, x, ϵ, op, ω)
        k += blockDim().x
    end
    sync_threads()
end
@inline function b_prol!(op::Op, r, x, cx, gc::Grid, c, ω)
    lo, e = inner(op.g); k = threadIdx().x - i32
    while k < boxlen(e)
        prol_cell!(unravel(k, lo, e), r, x, op, cx, gc, c, ω)
        k += blockDim().x
    end
    sync_threads()
end
# vcycle!(levels[1]) followed by smooth!(levels[1]), as the host recursion does them
function k_bottom!(lv::NTuple{K,DLevel}, ωd) where K
    ω = @inbounds ωd[1]
    @unroll for k in 1:K-1
        a = lv[k]; b = lv[k+1]
        b_jacobi!(a.op, a.ϵ, a.r, a.x)                  # new residual in ϵ: the roles swap
        b_restrict_zero!(b.r, b.x, b.op.g, a.ϵ, a.op.g, a.c)
    end
    c = lv[K]
    b_smooth!(c.op, c.ϵ, c.r, c.x, ω)
    @unroll for kk in 1:K-1
        k = K - kk
        a = lv[k]; b = lv[k+1]
        b_prol!(a.op, a.ϵ, a.x, b.x, b.op.g, a.c, ω)
        b_smooth!(a.op, a.r, a.ϵ, a.x, ω)
    end
    return nothing
end
"First level from which every coarser level is small enough for `k_bottom!` (0: none)."
function bottom_index(p::TPoisson)
    nl = length(p.levels); lb = nl + 1
    while lb > 2 && prod(p.levels[lb-1].op.g.n) <= BOTTOM_CELLS && !oddper(p.levels[lb-1].op)
        lb -= 1
    end
    return lb <= nl ? lb : 0
end
function bottom!(p::TPoisson, lb; swap::Bool=true)
    lv = Tuple(DLevel(v.op, v.x, v.ϵ, v.r, v.c) for v in p.levels[lb:end])
    kern = @cuda launch=false k_bottom!(lv, p.ωd)
    # 512 threads, fewer where the kernel's registers do not allow a block of that size (196 per
    # thread on sm_90); the passes stride by blockDim, so the thread count does not change the result
    kern(lv, p.ωd; threads=fit_threads((512,), CUDA.maxthreads(kern)))
    if swap
        for l in lb:length(p.levels)-1
            v = p.levels[l]; v.r, v.ϵ = v.ϵ, v.r
        end
    end
end

# Coarse-level recursion for the V(1_RBGS, 2_RBGS) cycle (all Float32).
function vrb_coarse!(p::TPoisson, l::Int, lb::Int)
    fine, coarse = p.levels[l], p.levels[l+1]
    gf, gc = fine.op.g, coarse.op.g
    cp = Per(fine.c)
    lo, hi = gs_range_x(gf)
    launch(k_pre_rb32!, lo, hi, fine.ϵ, fine.r, fine.op)
    D = length(gf.n)
    full3 = D == 3 && all(fine.c) &&
            (gf.n[1] - 2 == 2 * (gc.n[1] - 2)) &&
            (gf.n[2] - 2 == 2 * (gc.n[2] - 2)) &&
            (gf.n[3] - 2 == 2 * (gc.n[3] - 2))
    if use_tiled() && full3
        launch(k_restrict_rb_coarse_tiled!, inside_lo(gc), inside_hi(gc), coarse.r, coarse.x, gc, fine.ϵ, fine.op)
    else
        launch(k_restrict_rb!, inside_lo(gc), inside_hi(gc), coarse.r, coarse.x, gc, fine.ϵ, fine.op, cp, p.scd)
    end
    if l + 1 == lb
        bottom!(p, lb; swap=false)
    elseif l + 1 < length(p.levels)
        vrb_coarse!(p, l + 1, lb)
    else
        # coarsest level when no level fits in `k_bottom!`: 3 full RBGS sweeps into `coarse.x`
        clo, chi = gs_range_x(gc)
        launch(k_pre_rb32!, clo, chi, coarse.x, coarse.r, coarse.op)
        if use_tiled() && D == 3
            for k0 in (Int32(2), Int32(1), Int32(2), Int32(1))
                launch(k_vgs_s_tiled!, clo, chi, coarse.x, coarse.r, coarse.op, k0, Val(false))
            end
        else
            for k0 in (Int32(2), Int32(1), Int32(2), Int32(1))
                launch(k_vgs_s!, clo, chi, coarse.x, coarse.r, coarse.op, k0)
            end
        end
    end
    if usegs2(fine.op)
        launch(k_vprol_add!, inside_lo(gf), inside_hi(gf), fine.z, fine.ϵ, coarse.x, gc, cp, fine.op)
        gs2!(fine.z, fine.ϵ, fine.r, fine.op, 2)
        gs2!(fine.ϵ, fine.x, fine.r, fine.op, 2)
    else
        if use_tiled() && D == 3
            pdl = is_sm90()
            launch(k_vprol_red_tiled!, lo, hi, fine.z, fine.ϵ, coarse.x, gc, cp, fine.r, fine.op, Val(pdl); pdl=false)
            launch(k_vgs_s_tiled!, lo, hi, fine.z, fine.r, fine.op, Int32(1), Val(pdl); pdl=pdl)
            launch(k_vgs_s_tiled!, lo, hi, fine.z, fine.r, fine.op, Int32(2), Val(pdl); pdl=pdl)
            launch(k_vblk_coarse_tiled!, lo, hi, fine.x, fine.z, fine.r, fine.op, Val(pdl); pdl=pdl)
        else
            launch(k_vprol_red!, inside_lo(gf), inside_hi(gf), fine.z, fine.ϵ, coarse.x, gc, cp, fine.r, fine.op)
            launch(k_vgs_s!, lo, hi, fine.z, fine.r, fine.op, Int32(1))
            launch(k_vgs_s!, lo, hi, fine.z, fine.r, fine.op, Int32(2))
            launch(k_vblk_coarse!, inside_lo(gf), inside_hi(gf), fine.x, fine.z, fine.r, fine.op)
        end
    end
    return nothing
end
# One V-cycle body up through the fine post-smoothing sweeps (without `k_incr_dz_sp2!` / `k_omega!`).
function vrb_body!(p::TPoisson; fix::Bool=false, exclb::Bool=false)
    lb = bottom_index(p)
    top, c2 = p.levels[1], p.levels[2]
    g1, g2 = top.op.g, c2.op.g
    gb = p.gb
    cp = Per(top.c)
    if fix
        @cuda k_mkfix!(p.fixd, p.red.s, p.nsd)
        nb = fix_r!(p, top)
        finish!(p.red, nb, p.red.s, p.red.m, SLOT_R0; fixd=p.fixd)
        @cuda k_set_scale!(p.scd, p.red.m, Int32(SLOT_R0))
    end
    slo, shi = split_range(g1, gb)
    launch(k_pre_rb16_sp!, slo, shi, p.ϵb, top.r, p.regb, top.op, gb, p.scd)
    if use_tiled() && length(g1.n) == 3
        launch_restrict_rb_sp_tiled!(p, p.ϵb)
    else
        launch(k_restrict_rb_sp!, inside_lo(g2), inside_hi(g2), c2.r, c2.x, g2, p.ϵb, p.regr, top.op, gb, cp, p.scd)
    end
    if 2 == lb
        bottom!(p, lb; swap=false)
    elseif 2 < length(p.levels)
        vrb_coarse!(p, 2, lb)
    else
        clo, chi = gs_range_x(g2)
        launch(k_pre_rb32!, clo, chi, c2.x, c2.r, c2.op)
        if use_tiled() && length(g1.n) == 3
            for k0 in (Int32(2), Int32(1), Int32(2), Int32(1))
                launch(k_vgs_s_tiled!, clo, chi, c2.x, c2.r, c2.op, k0, Val(false))
            end
        else
            for k0 in (Int32(2), Int32(1), Int32(2), Int32(1))
                launch(k_vgs_s!, clo, chi, c2.x, c2.r, c2.op, k0)
            end
        end
    end
    if use_tiled() && length(g1.n) == 3
        pdl = is_sm90()
        launch_prol_dz_sp_tiled!(p.ϵb, p.ϵr, p.rb, p.rr, p.regb, p.regr, c2.x, g2, cp, top.r, top.op, gb, p.scd, pdl)
        launch_vgs_sp_tiled!(p.ϵb, p.ϵr, p.rb, p.regb, top.op, gb, Int32(1), pdl)
        launch_vgs_sp_tiled!(p.ϵr, p.ϵb, p.rr, p.regr, top.op, gb, Int32(2), pdl)
        launch_vgs_sp_tiled!(p.ϵb, p.ϵr, p.rb, p.regb, top.op, gb, Int32(1), pdl)
        !exclb && launch_vgs_sp_tiled!(p.ϵr, p.ϵb, p.rr, p.regr, top.op, gb, Int32(2), pdl)
    else
        launch(k_prol_dz_sp!, slo, shi, p.ϵb, p.ϵr, p.rb, p.rr, p.regb, p.regr, c2.x, g2, cp, top.r, top.op, gb, p.scd)
        launch(k_vgs_sp!, slo, shi, p.ϵb, p.ϵr, p.rb, p.regb, top.op, gb, Int32(1))
        launch(k_vgs_sp!, slo, shi, p.ϵr, p.ϵb, p.rr, p.regr, top.op, gb, Int32(2))
        launch(k_vgs_sp!, slo, shi, p.ϵb, p.ϵr, p.rb, p.regb, top.op, gb, Int32(1))
        !exclb && launch(k_vgs_sp!, slo, shi, p.ϵr, p.ϵb, p.rr, p.regr, top.op, gb, Int32(2))
    end
    return nothing
end
# One V-cycle iteration: scaled Float16 `δz` (split R/B layout) + exact Float32 `prol(cx)` on level 1
# (5 post half-sweeps for `TPoisson`, 4 for Biot-Savart `exclb`), Float32 on coarse levels.
function vrb_iter!(p::TPoisson; fix::Bool=false, exclb::Bool=false, adapt::Bool=true)
    vrb_body!(p; fix, exclb)
    top, c2 = p.levels[1], p.levels[2]
    slo, shi = split_range(top.op.g, p.gb)
    red_launch(k_incr_dz_sp2!, slo, shi, p.red, SLOT_R, top.r, top.x, p.ϵb, p.ϵr, p.regb, p.regr, c2.x, c2.op.g, Per(top.c), top.op, p.gb, p.ωd, p.scd, Val(exclb))
    @cuda k_set_scale!(p.scd, p.red.m, Int32(SLOT_R))
    adapt && @cuda k_omega!(p.ωd, p.red.s, fix)
    return nothing
end

# ω update on the device (WaterLily.solver! rule); the previous Σ|r| is the initial one
# (SLOT_R0) on the first iteration
function k_omega!(ωd, sums, first::Bool)
    ω = @inbounds ωd[1]
    r₁ = first ? Float32(@inbounds(sums[SLOT_R0])) : @inbounds(ωd[2])
    rnew = Float32(@inbounds(sums[SLOT_R]))
    @inbounds ωd[1] = rnew ≥ r₁ ? max(0.2f0, 0.9f0ω) : min(1f0, 1.02f0ω)
    @inbounds ωd[2] = rnew
    return nothing
end
function swap_levels!(p::TPoisson)
    p.usevrb && return nothing
    for l in 1:length(p.levels)-1
        lv = p.levels[l]; lv.r, lv.ϵ = lv.ϵ, lv.r
    end
    return nothing
end
# CUDA.jl's kernel compile/load lock (internal to CUDA.jl, so looked up defensively);
# `nothing` if this CUDA.jl version has none under a known name
const CUFUNCTION_LOCK = isdefined(CUDA, :cufunction_lock) ? CUDA.cufunction_lock :
    isdefined(CUDA, :CUDACore) && isdefined(CUDA.CUDACore, :cufunction_lock) ?
    CUDA.CUDACore.cufunction_lock : nothing
const CAPTURE_HAS_MODE = any(m -> :mode in Base.kwarg_decl(m), methods(CUDA.capture, Tuple{Function}))
"""
    graphed!(f, p, key)

Run `f()` (a fixed sequence of launches that swaps the level buffers like one V-cycle)
through a cached CUDA graph: plain execution the first time a (key, buffer state) is
seen, capture on the second, graph replay afterwards. If the capture fails, that
(key, buffer state) keeps running `f()` plainly.
"""
function graphed!(f::F, p::TPoisson, key) where F
    k = (key, objectid(p.levels[1].r), key[4] ? UInt(0) : objectid(p.levels[1].x))
    if haskey(p.graphs, k)
        ex = p.graphs[k]
        if ex === nothing           # the capture failed earlier
            f()
        else
            CUDA.launch(ex); swap_levels!(p)
        end
    elseif k in p.seen
        ex = capture_graph(f, p)    # `f` ran on the host here, so the level buffers are swapped
        p.graphs[k] = ex
        ex === nothing ? f() : CUDA.launch(ex)
    else
        push!(p.seen, k); f()
    end
    return nothing
end
"""
    capture_stream_graph(f)

Capture the launches of `f()` into a CUDA graph on a private non-blocking stream and
return its executable, or `nothing` if capture is not supported or fails.
"""
function capture_stream_graph(f::F) where F
    CUFUNCTION_LOCK === nothing && return nothing
    # Capture on a private non-blocking stream in relaxed mode, so that CUDA calls of
    # other tasks (possibly scheduled on this thread, possibly on the legacy stream)
    # cannot touch or depend on the capturing stream. Nothing runs during a capture;
    # the graph is launched on the task's stream. No GC during the capture: a
    # finalizer freeing GPU memory would be captured too.
    # CUDA.jl's kernel compile/load lock is held too: loading a module while a stream
    # is capturing fails, and CUDA.jl's retry synchronizes the device.
    cs = CuStream(; flags=CUDA.STREAM_NON_BLOCKING)
    gc = GC.enable(false)
    g = try
        lock(CUFUNCTION_LOCK) do
            if CAPTURE_HAS_MODE
                CUDA.capture(f; stream=cs, mode=CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error=false)
            else
                CUDA.stream!(cs) do
                    CUDA.capture(f; flags=CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error=false)
                end
            end
        end
    catch err
        err isa InterruptException && rethrow()
        @debug "TurboLily: CUDA graph capture failed" exception=err
        nothing
    finally
        GC.enable(gc)
    end
    g === nothing && return nothing
    return CUDA.instantiate(g)
end
"""
    capture_graph(f, p)

Capture the launches of `f()` into a CUDA graph and return its executable, or `nothing`
(with the level buffers of `p` as before the call) if the capture is not possible.
"""
function capture_graph(f::F, p::TPoisson) where F
    if CUFUNCTION_LOCK === nothing
        @warn "TurboLily: CUDA.jl's kernel compile lock was not found; the multigrid cycles run without CUDA graphs" maxlog=1
        return nothing
    end
    state = [(lv.r, lv.ϵ) for lv in p.levels]
    ex = capture_stream_graph(f)
    if ex === nothing
        for (lv, (r, ϵ)) in zip(p.levels, state); lv.r, lv.ϵ = r, ϵ; end
    end
    return ex
end
function graphed_seq!(f::F, graphs, seen, key) where F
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
# one multigrid iteration: V-cycle, fine smoothing with norms (Σ|r|, max|r|) into slot 3, ω update
function iteration!(p::TPoisson; fix=false, exclb=false, adapt=true)
    graphed!(p, (fix, exclb, adapt, false)) do
        if p.usevrb
            vrb_iter!(p; fix, exclb, adapt)
        else
            vcycle!(p, 1, fix)
            smooth!(p.levels[1], p.ωd, p.red, true; exclb)
            adapt && @cuda k_omega!(p.ωd, p.red.s, fix)
        end
    end
end

"""
    solve!(p::TPoisson, scale; tol=2e-3, itmx=32)

Multigrid iterations on `A x = z` where the level-1 residual `r` (uncorrected, with its
sum in slot `SLOT_RSUM` of `p.red`) was set by the caller. Convergence is tested on `scale·r`, so a
caller solving for `p = x/Δt` passes `scale = Δt` and WaterLily's tolerances keep their meaning.
"""
function k_init_solve!(fixd, ωd, tiny)
    @inbounds fixd[1] = 0f0; @inbounds fixd[2] = rd_tiny(tiny)
    @inbounds ωd[1] = 1f0; @inbounds ωd[2] = 1f0
    return nothing
end
function k_set_flow_params!(sp, dt_proj::Float32, idt_proj::Float32, dt_full::Float32, tiny::Float32)
    @inbounds sp[1] = dt_proj
    @inbounds sp[2] = idt_proj
    @inbounds sp[3] = dt_full
    @inbounds sp[4] = tiny
    return nothing
end
function solve!(p::TPoisson{T}, scale; tol=2e-3, itmx=32) where T
    top = p.levels[1]
    r₁tol = WaterLily.l1n_tol(p.ml.levels[1], tol)/scale; r∞tol = tol/scale
    @cuda k_init_solve!(p.fixd, p.ωd, Float32(2eps(T)/scale))
    nᵖ = 0
    while nᵖ < itmx
        iteration!(p; fix = nᵖ == 0)
        fetch!(p.red)
        nᵖ == 0 && @log ", 0, $(getmax(p.red,SLOT_R0)*scale), $(getsum(p.red,SLOT_R0)*scale)\n"
        rnew, r∞ = getsum(p.red,SLOT_R), getmax(p.red,SLOT_R); nᵖ += 1
        @log ", $nᵖ, $(r∞*scale), $(rnew*scale)\n"
        (rnew < r₁tol && r∞ < r∞tol) && break
    end
    perBC!(top.x, top.op.g, p.per)
    push!(p.n, nᵖ)
end
function k_residual!(lo, hi, ps, ps2, pm, r, z, x, op::Op)
    I, ok = cellidx(lo, hi)
    s = 0f0
    if ok
        l = lin(op.g, I)
        v = getiD(op, l) == 0 ? 0f0 : @inbounds(z[l]) - mult(op, I, l, x)
        @inbounds r[l] = v
        s = v
    end
    a = abs(s)
    block_partial2!(ps, ps2, pm, s, a, a)
    return nothing
end
function WaterLily.solver!(p::TPoisson; tol=2e-3, itmx=32)
    lv = p.levels[1]; g = lv.op.g; lo, hi = inside_lo(g), inside_hi(g)
    checkcap(p.red, nblocks(lo, hi))
    nb = launch(k_residual!, lo, hi, p.red.ps, p.red.ps2, p.red.pm, lv.r, lv.z, lv.x, lv.op; cap=length(p.red.ps))
    finish2!(p.red, nb, p.red.s, p.red.m, SLOT_RSUM, SLOT_R0)
    solve!(p, 1; tol, itmx)
end

# ---------------------------------------------------------------- projection
# r = iD==0 ? 0 : (div u - δv·div V)/Δt - A p, partial Σr
# The x faces of BC!(u, bc, t; saveexit=exit) on this cell's row, for the cells at x=2 and
# x=n-1, with the values `v` just projected (k_bc!'s expressions for a non-periodic j=1).
# BC! then only needs its y and z passes: those overwrite every x-face value of the ghost
# rows, so the x pass is only needed on the interior rows.
struct XBC{B,T}; bc::B; t::T; exit::Bool; end
@inline projall(u, x, op::Op{3}, l, r, dt) =
    (projv(u, x, op, l, i32, r, dt), projv(u, x, op, l, Int32(2), r, dt), projv(u, x, op, l, Int32(3), r, dt))
@inline projall(u, x, op::Op{2}, l, r, dt) = (projv(u, x, op, l, i32, r, dt), projv(u, x, op, l, Int32(2), r, dt))
# regular flags of the upper neighbours, loaded before the projection that waits on them
@inline upflags(op::Op{3}, l) = (isreg(op, l+op.g.s[1]), isreg(op, l+op.g.s[2]), isreg(op, l+op.g.s[3]))
@inline upflags(op::Op{2}, l) = (isreg(op, l+op.g.s[1]), isreg(op, l+op.g.s[2]))
@inline xfaces!(::Nothing, u, I, l, g, v) = nothing
@inline function xfaces!(f::XBC{B,T}, u, I::NTuple{D,Int32}, l, g::Grid{D}, v) where {B,T,D}
    bc, t = f.bc, f.t
    n1 = g.n[1]
    if I[1] == Int32(2)
        I1 = setj(I, 1, 1)
        @unroll for i in i32:Int32(D)
            ci = (i-i32)*g.nc
            if i == i32
                @inbounds u[l-i32+ci] = bc(i, loc(i,I1,T), t)
                @inbounds u[l+ci] = bc(i, loc(i,I,T), t)
            else
                @inbounds u[l-i32+ci] = bc(i, loc(i,I1,T), t) + v[i] - bc(i, loc(i,I,T), t)
            end
        end
    end
    if I[1] == n1 - i32
        In = setj(I, 1, n1)
        @unroll for i in i32:Int32(D)
            ci = (i-i32)*g.nc
            if i == i32
                f.exit || (@inbounds u[l+i32+ci] = bc(i, loc(i,In,T), t))
            else
                @inbounds u[l+i32+ci] = bc(i, loc(i,In,T), t) + v[i] - bc(i, loc(i,I,T), t)
            end
        end
    end
    return nothing
end
# Face values of u at cell I. With an XBC (BC! not yet applied), the values BC! will leave:
# bc on non-periodic boundary faces, the exit face as it is, the periodic copy of index 2.
@inline ulo(::Nothing, u, I, l, i, g, per) = @inbounds u[l+(i-i32)*g.nc]
@inline uhi(::Nothing, u, I, l, i, g, per) = @inbounds u[l+g.s[i]+(i-i32)*g.nc]
@inline ulo(f::XBC{B,T}, u, I, l, i, g, per) where {B,T} =
    ((I[i] == Int32(2)) & !per[i]) ? f.bc(i, loc(i,I,T), f.t) : @inbounds(u[l+(i-i32)*g.nc])
@inline function uhi(f::XBC{B,T}, u, I, l, i, g, per) where {B,T}
    ci = (i-i32)*g.nc; s = g.s[i]; ni = g.n[i]
    I[i] < ni - i32 && return @inbounds u[l+s+ci]
    per[i] && return @inbounds u[l-(ni-Int32(3))*s+ci]
    (f.exit & (i == i32)) && return @inbounds u[l+s+ci]
    return f.bc(i, loc(i, setj(I, i, ni), T), f.t)
end
@inline uall(u, l, g::Grid{3}) = (@inbounds(u[l]), @inbounds(u[l+g.nc]), @inbounds(u[l+Int32(2)*g.nc]))
@inline uall(u, l, g::Grid{2}) = (@inbounds(u[l]), @inbounds(u[l+g.nc]))
# Solid fraction 1 + D/(2D), except a domain face zeroed by BC! takes the opposite face's value
# (WaterLily.δv).
@inline function calc_δv(op::Op{D}, I::NTuple{D,Int32}, l::Int32) where D
    isreg(op, l) && return 1f0 + op.Dreg / Float32(2D)
    g = op.g
    s = 0f0
    @unroll for i in i32:Int32(D)
        ci = (i - i32) * g.nc
        a = @inbounds op.L[l + ci]
        b = @inbounds op.L[l + g.s[i] + ci]
        bnd = (I[i] == Int32(2)) | (I[i] == g.n[i] - i32)
        s += (bnd & (a * b == 0f0)) ? max(a, b) : 0.5f0 * (a + b)
    end
    return 1f0 - s / Float32(D)
end
# `xf`: an XBC to apply the x faces of BC! here (and read the face values BC! will leave),
# or nothing when BC! was applied before
# Residual z/Δt - A·x of one cell from the preloaded stencil `px` and face sums `du`, `dv`;
# 0 where iD = 0. The callers load x, u and V before the flag test, so a regular cell waits
# for memory once; only irregular cells then load iD and L.
@inline function resid_val(op::Op{D}, I, l, px, du, dv, useV::Bool, idt) where D
    if isreg(op, l)
        op.iDreg == 0f0 && return 0f0
    else
        @inbounds(op.iD[l]) == 0f0 && return 0f0
    end
    z = (useV && dv != 0f0) ? du - calc_δv(op, I, l) * dv : du
    return z*idt - mult_f(op, I, l, px)
end
function k_resid_src!(lo, hi, ps, ps2, pm, r, x, u, V, op::Op{D}, idt, useV::Bool, xf) where D
    I, ok = cellidx(lo, hi)
    s = 0f0
    if ok
        g = op.g; per = op.per
        l = lin(g, I)
        px = Pre(AV(x), op, I, l)
        du = 0f0; dv = 0f0
        @unroll for i in i32:Int32(D)
            ci = (i-i32)*g.nc
            du += uhi(xf, u, I, l, i, g, per) - ulo(xf, u, I, l, i, g, per)
            useV && (@inbounds dv += V[l+g.s[i]+ci] - V[l+ci])
        end
        v = resid_val(op, I, l, px, du, dv, useV, rd_idt(idt))
        @inbounds r[l] = v
        s = v
        xf === nothing || xfaces!(xf, u, I, l, g, uall(u, l, g))
    end
    a = abs(s)
    block_partial2!(ps, ps2, pm, s, a, a)
    return nothing
end
# Residual kernel for Biot-Savart: computes r, reduces Σr into `ps`, and non-boundary
# Σ|r| and max|r| into `ps2` and `pm` so `mom_project!` avoids a full-grid norm scan.
function k_resid_biot!(lo, hi, ps, ps2, pm, r, x, u, V, op::Op{D}, idt, useV::Bool) where D
    I, ok = cellidx(lo, hi)
    s = 0f0; a_in = 0f0; m_in = 0f0
    if ok
        g = op.g
        l = lin(g, I)
        px = Pre(AV(x), op, I, l)
        du = 0f0; dv = 0f0
        @unroll for i in i32:Int32(D)
            ci = (i-i32)*g.nc
            @inbounds du += u[l+g.s[i]+ci] - u[l+ci]
            useV && (@inbounds dv += V[l+g.s[i]+ci] - V[l+ci])
        end
        v = resid_val(op, I, l, px, du, dv, useV, rd_idt(idt))
        @inbounds r[l] = v
        s = v
        edge = false
        @unroll for d in i32:Int32(D)
            edge |= (I[d] == Int32(2)) | (I[d] == g.n[d] - i32)
        end
        if !edge
            a_in = abs(v); m_in = a_in
        end
    end
    block_partial2!(ps, ps2, pm, s, a_in, m_in)
    return nothing
end
# projected u at face (l,i): u - Δt·L·(x[l] - x[l-δᵢ]); `r` is isreg(op, l)
@inline function projv(u, x, op::Op, l, i, r::Bool, dt)
    g = op.g; ci = (i-i32)*g.nc
    L = r ? op.Lreg : @inbounds(op.L[l+ci])
    return @inbounds(u[l+ci]) - dt*L*(@inbounds(x[l])-@inbounds(x[l-g.s[i]]))
end
function k_proj!(lo, hi, u, x, op::Op{D}, dt, xf) where D
    I, ok = cellidx(lo, hi); ok || return
    g = op.g
    l = lin(g, I)
    r = isreg(op, l)
    v = projall(u, x, op, l, r, dt)
    @unroll for i in i32:Int32(D)
        @inbounds u[l+(i-i32)*g.nc] = v[i]
    end
    xfaces!(xf, u, I, l, g, v)
    return nothing
end
# Projection out of place (uold → unew) and the CFL flux Σᵢ max(0,u⁺ᵢ) + max(0,-u⁻ᵢ) of each cell
# (block max in pm), with the face values BC!(u, bc, t; saveexit=exit) leaves after the
# projection: bc values on non-periodic boundary faces, the old exit face, the periodic copy.
# Upper neighbour of cell l along d; its periodic copy at the last cell when `wrap`.
@inline upnb(g::Grid, per, I, l, d, wrap::Bool) =
    (wrap & per[d] & (I[d] == g.n[d] - i32)) ? l - (g.n[d] - Int32(3)) * g.s[d] : l + g.s[d]
# Upper-face neighbour values for the projection of a cell's upper faces, loaded before any store:
# per axis the neighbour index (`upnb`), u and x there, x one cell below it, and its regular flag.
struct UpPre{D}; lu::NTuple{D,Int32}; uu::NTuple{D,Float32}; xu::NTuple{D,Float32}; xum::NTuple{D,Float32}; ru::NTuple{D,Bool}; end
@inline function UpPre(u, x, op::Op{3}, I, l, wrap::Bool)
    g = op.g; per = op.per; nc = g.nc
    lu = (upnb(g, per, I, l, 1, wrap), upnb(g, per, I, l, 2, wrap), upnb(g, per, I, l, 3, wrap))
    return UpPre{3}(lu, (@inbounds(u[lu[1]]), @inbounds(u[lu[2] + nc]), @inbounds(u[lu[3] + Int32(2)*nc])),
        (@inbounds(x[lu[1]]), @inbounds(x[lu[2]]), @inbounds(x[lu[3]])),
        (@inbounds(x[lu[1] - g.s[1]]), @inbounds(x[lu[2] - g.s[2]]), @inbounds(x[lu[3] - g.s[3]])),
        (isreg(op, lu[1]), isreg(op, lu[2]), isreg(op, lu[3])))
end
@inline function UpPre(u, x, op::Op{2}, I, l, wrap::Bool)
    g = op.g; per = op.per; nc = g.nc
    lu = (upnb(g, per, I, l, 1, wrap), upnb(g, per, I, l, 2, wrap))
    return UpPre{2}(lu, (@inbounds(u[lu[1]]), @inbounds(u[lu[2] + nc])), (@inbounds(x[lu[1]]), @inbounds(x[lu[2]])),
        (@inbounds(x[lu[1] - g.s[1]]), @inbounds(x[lu[2] - g.s[2]])), (isreg(op, lu[1]), isreg(op, lu[2])))
end
# `projv` at the upper neighbour of axis i from the preloaded values
@inline function projv_up(op::Op, up::UpPre, i, dt)
    L = up.ru[i] ? op.Lreg : @inbounds(op.L[up.lu[i] + (i-i32)*op.g.nc])
    return up.uu[i] - dt*L*(up.xu[i] - up.xum[i])
end
function k_proj_cfl!(lo, hi, ps, pm, unew, uold, x, op::Op{D}, dt::T, bc::B, t::T, exit::Bool, xf) where {D,T,B}
    I, ok = cellidx(lo, hi)
    m = 0f0
    if ok
        g = op.g; per = op.per
        l = lin(g, I)
        r = isreg(op, l)
        upp = UpPre(uold, x, op, I, l, bc !== nothing)
        vs = projall(uold, x, op, l, r, dt)
        @unroll for i in i32:Int32(D)
            @inbounds unew[l+(i-i32)*g.nc] = vs[i]
        end
        xfaces!(xf, unew, I, l, g, vs)
        @unroll for i in i32:Int32(D)
            ci = (i-i32)*g.nc; s = g.s[i]; Ii = I[i]; ni = g.n[i]
            v = vs[i]
            lw = (bc !== nothing && (Ii == Int32(2)) & !per[i]) ? bc(i, loc(i, I, T), t) : v
            up = if (Ii < ni - i32) | ((bc !== nothing) & per[i])
                projv_up(op, upp, i, dt)
            elseif bc === nothing
                vup = upp.uu[i]
                @inbounds unew[l+s+ci] = vup
                vup
            elseif exit & (i == i32)
                upp.uu[i]
            else
                bc(i, loc(i, setj(I, i, ni), T), t)
            end
            m += max(0f0, up) + max(0f0, -lw)
        end
    end
    block_partial!(ps, pm, 0f0, m)
    return nothing
end
@inline function proj_dx_sp!(uout, uin, I::NTuple{3,Int32}, l, ec::Float32, pe::Pre{3},
                             xold, op::Op{3}, dm::NTuple{3,Float32}, c::Per,
                             ω::Float32, isc::Float32, dt::Float32, xf)
    g = op.g; per = op.per; reg = isreg(op, l)
    dm1 = (c[1] & isodd(I[1])) ? 0f0 : dm[1]
    dm2 = (c[2] & isodd(I[2])) ? 0f0 : dm[2]
    dm3 = (c[3] & isodd(I[3])) ? 0f0 : dm[3]
    @inbounds dx1 = (xold[l] - xold[nbm(g, I, l, 1, per)]) - ω * (dm1 + isc * (pe.m[1] - ec))
    @inbounds dx2 = (xold[l] - xold[nbm(g, I, l, 2, per)]) - ω * (dm2 + isc * (pe.m[2] - ec))
    @inbounds dx3 = (xold[l] - xold[nbm(g, I, l, 3, per)]) - ω * (dm3 + isc * (pe.m[3] - ec))
    L1 = reg ? op.Lreg : @inbounds(op.L[l])
    L2 = reg ? op.Lreg : @inbounds(op.L[l + g.nc])
    L3 = reg ? op.Lreg : @inbounds(op.L[l + Int32(2)*g.nc])
    @inbounds v1 = uin[l] - dt * L1 * dx1
    @inbounds v2 = uin[l + g.nc] - dt * L2 * dx2
    @inbounds v3 = uin[l + Int32(2)*g.nc] - dt * L3 * dx3
    @inbounds uout[l] = v1
    @inbounds uout[l + g.nc] = v2
    @inbounds uout[l + Int32(2)*g.nc] = v3
    xfaces!(xf, uout, I, l, g, (v1, v2, v3))
    return (v1, v2, v3)
end
@inline function incr_proj_cell!(uout, uin, xout, xin, r, I::NTuple{3,Int32}, ec::Float32, pe::Pre{3},
                                 o::Op{3}, cx, gc::Grid{3}, c::Per, ω::Float32, isc::Float32, dt::Float32, xf)
    g = o.g; l = lin(g, I)
    Ic = down(I, c); lc = lin(gc, Ic); cc = @inbounds cx[lc]
    dm, dp = aprol_terms(cx, gc, c, o.per, I, Ic, lc, cc)
    if isreg(o, l)
        az = o.Lreg * (aprol_regsum(dm, dp) + isc * (pre_odsum(pe) - 6f0 * ec))
    else
        az = aprol_irreg(o, I, l, c, dm, dp) + isc * mult_f(o, I, l, pe)
    end
    v = @inbounds(r[l]) - ω * az
    @inbounds xout[l] = @inbounds(xin[l]) + ω * (cc + isc * ec)
    vs = proj_dx_sp!(uout, uin, I, l, ec, pe, xin, o, dm, c, ω, isc, dt, xf)
    return abs(v), vs, dm, dp
end
function k_incr_proj_1c!(lo, hi, ps, pm, r, xout, xin, uout, uin, ϵb, ϵr, regb, regr, cx, gc::Grid{3},
                         c::Per, op::Op{3}, gb::Grid{3}, ωd, scd, dt::Float32, xf)
    I, ok = cellidx(lo, hi)
    ω = @inbounds ωd[1]; isc = @inbounds scd[2]
    a = 0f0
    if ok
        i, j, k = I; iv = i >> 1; q = i & i32
        lb = split_lin(gb, iv, j, k)
        black = iseven(i + j + k)
        ec = Float32(black ? @inbounds(ϵb[lb]) : @inbounds(ϵr[lb]))
        o = withflag(op, black ? @inbounds(regb[lb]) : @inbounds(regr[lb]))
        pe = split_pre(black ? ϵr : ϵb, o, gb, I, iv, q, ec)
        a, _, _, _ = incr_proj_cell!(uout, uin, xout, xin, r, I, ec, pe, o, cx, gc, c, ω, isc, dt, xf)
    end
    block_partial!(ps, pm, a, a)
    return nothing
end
function k_incr_proj_cfl_1c!(lo, hi, ps, pm, pm2, r, xout, xin, uout, uin, ϵb, ϵr, regb, regr, cx, gc::Grid{3},
                             c::Per, op::Op{3}, gb::Grid{3}, ωd, scd, dt::T, bc::B, t::T, exit::Bool, xf) where {T,B}
    I, ok = cellidx(lo, hi)
    ω = @inbounds ωd[1]; isc = @inbounds scd[2]
    a = 0f0; mcfl = 0f0
    if ok
        g = op.g; per = op.per
        i, j, k = I; iv = i >> 1; q = i & i32
        lb = split_lin(gb, iv, j, k)
        black = iseven(i + j + k)
        ec = Float32(black ? @inbounds(ϵb[lb]) : @inbounds(ϵr[lb]))
        o = withflag(op, black ? @inbounds(regb[lb]) : @inbounds(regr[lb]))
        pe = split_pre(black ? ϵr : ϵb, o, gb, I, iv, q, ec)
        l = lin(g, I)
        ru = upflags(op, l)
        a, vs, dm, dp = incr_proj_cell!(uout, uin, xout, xin, r, I, ec, pe, o, cx, gc, c, ω, isc, dt, xf)
        @unroll for d in i32:Int32(3)
            ci = (d - i32) * g.nc; s = g.s[d]; Id = I[d]; nd = g.n[d]
            v = vs[d]
            lw = (bc !== nothing && (Id == Int32(2)) & !per[d]) ? bc(d, loc(d, I, T), t) : v
            up = if Id < nd - i32
                ddp = c[d] ? (isodd(Id) ? dm[d] : 0f0) : dp[d]
                @inbounds dxp = (xin[l + s] - xin[l]) + ω * (ddp + isc * (pe.p[d] - ec))
                L = ru[d] ? op.Lreg : @inbounds(op.L[l + s + ci])
                @inbounds(uin[l + s + ci]) - dt * L * dxp
            elseif bc === nothing
                vup = @inbounds uin[l + s + ci]
                @inbounds uout[l + s + ci] = vup
                vup
            elseif per[d]
                l2 = l - (nd - Int32(3)) * s
                ddp = c[d] ? (isodd(Id) ? dm[d] : 0f0) : dp[d]
                @inbounds dxp = (xin[l2] - xin[l]) + ω * (ddp + isc * (pe.p[d] - ec))
                L = ru[d] ? op.Lreg : @inbounds(op.L[l2 + ci])
                @inbounds(uin[l2 + ci]) - dt * L * dxp
            elseif exit & (d == i32)
                @inbounds uin[l + s + ci]
            else
                bc(d, loc(d, setj(I, d, nd), T), t)
            end
            mcfl += max(0f0, up) + max(0f0, -lw)
        end
    end
    block_partial_sm2!(ps, pm, pm2, a, a, mcfl)
    return nothing
end
# (WaterLily ≥ 1.9.1: domain BCs at t and the convective exit (predictor) are applied here,
# and the step is Δt/w with w=1 in the predictor and w=2 in the corrector)
# `cfl=true`: the CFL flux maximum of the final velocity goes to SLOT_PROJ_CFL of b.red (see `cfl!`),
# from the projection kernel, which then writes to `a.f` (swapped into `a.u`)
# `kwargs` (`tol`, `itmx`) go to `solve!` at scale `Δt/w`, as WaterLily forwards them to `solver!`.
function WaterLily.mom_project!(a::TFlow{D,T}, b::TPoisson, w::Int, t; cfl=false, tol=2e-3, itmx=32) where {D,T}
    # x faces of BC! (non-periodic x) in the residual and projection kernels, the rest of BC! after them
    b.cfl_ready = false
    xf = a.per[1] ? nothing : XBC(a.bc, T(t), a.exitBC)
    xf === nothing && BC!(a, a.u, t)
    w == 1 && a.exitBC && exitBC!(a, a.u, a.u⁰, a.Δt[end], t)
    dt = a.Δt[end]/T(w); g = a.grid; lv = b.levels[1]
    lo, hi = inside_lo(g), inside_hi(g)
    checkcap(b.red, nblocks(lo, hi))
    nb = if use_tiled() && D == 3 && a.Vzero && (xf === nothing || all(d -> hi[d] - lo[d] >= 2, 1:3))
        launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.u, lv.op, inv(dt), xf)
    else
        launch(k_resid_src!, lo, hi, b.red.ps, b.red.ps2, b.red.pm, lv.r, lv.x, a.u, a.V, lv.op, inv(dt), !a.Vzero, xf; cap=length(b.red.ps))
    end
    finish2!(b.red, nb, b.red.s, b.red.m, SLOT_RSUM, SLOT_R0)
    xf === nothing || BC!(a, a.u, t; jfirst=2)
    if (w == 1 ? b.streak1 : b.streak2) >= Int8(3) && D == 3 && b.usevrb && itmx >= 1
        c2 = b.levels[2]
        @cuda k_init_solve!(b.fixd, b.ωd, Float32(2eps(T)/dt))
        graphed!(b, (true, false, false, true)) do
            vrb_body!(b; fix=true, exclb=false)
        end
        if use_tiled()
            nb1 = launch(k_incr_proj_tiled!, lo, hi, b.red.ps, b.red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                         b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                         dt, xf; cap=length(b.red.ps))
            finish!(b.red, nb1, b.red.s, b.red.m, SLOT_R)
            if cfl
                copy_exit!(a, a.f, a.u)
                BC!(a, a.f, t; jfirst = xf === nothing ? 1 : 2)
                cfl_tiled!(lo, hi, b.red, SLOT_PROJ_CFL, a.f, g)
            end
        elseif cfl
            nb1 = launch(k_incr_proj_cfl_1c!, lo, hi, b.red.ps, b.red.pm, b.red.ps2, lv.r, lv.z, lv.x, a.f, a.u,
                         b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                         dt, a.bc, T(t), a.exitBC, xf; cap=length(b.red.ps))
            finish_sm2!(b.red, nb1, b.red.s, b.red.m, SLOT_R, SLOT_PROJ_CFL)
        else
            nb1 = launch(k_incr_proj_1c!, lo, hi, b.red.ps, b.red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                         b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                         dt, xf; cap=length(b.red.ps))
            finish!(b.red, nb1, b.red.s, b.red.m, SLOT_R)
        end
        fetch!(b.red)
        r₁tol = WaterLily.l1n_tol(b.ml.levels[1], tol) / dt; r∞tol = tol / dt
        @log ", 0, $(getmax(b.red,SLOT_R0)*dt), $(getsum(b.red,SLOT_R0)*dt)\n"
        rnew, r∞ = getsum(b.red, SLOT_R), getmax(b.red, SLOT_R)
        @log ", 1, $(r∞*dt), $(rnew*dt)\n"
        if rnew < r₁tol && r∞ < r∞tol
            push!(b.n, 1)
            w == 1 ? (b.streak1 = Int8(3)) : (b.streak2 = Int8(3))
            lv.x, lv.z = lv.z, lv.x
            a.p = lv.x; b.x = lv.x; a.σ = lv.z; b.z = lv.z
            perBC!(lv.x, lv.op.g, b.per)
            cfl && (b.cfl_ready = true)
            if use_tiled() && cfl
                a.u, a.f = a.f, a.u
            else
                copy_exit!(a, a.f, a.u)
                a.u, a.f = a.f, a.u
                BC!(a, a.u, t; jfirst = xf === nothing ? 1 : 2)
            end
            return nothing
        end
        w == 1 ? (b.streak1 = Int8(0)) : (b.streak2 = Int8(0))
        nb = if use_tiled() && D == 3 && a.Vzero
            launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.u, lv.op, inv(dt), nothing)
        else
            launch(k_resid_src!, lo, hi, b.red.ps, b.red.ps2, b.red.pm, lv.r, lv.x, a.u, a.V, lv.op, inv(dt), !a.Vzero, nothing; cap=length(b.red.ps))
        end
        finish2!(b.red, nb, b.red.s, b.red.m, SLOT_RSUM, SLOT_R0)
    end
    solve!(b, dt; tol, itmx)
    s_cur = w == 1 ? b.streak1 : b.streak2
    s_next = (!isempty(b.n) && b.n[end] == 1) ? min(s_cur + Int8(1), Int8(3)) : Int8(0)
    w == 1 ? (b.streak1 = s_next) : (b.streak2 = s_next)
    if cfl
        if use_tiled() && is_sm90() && D == 3
            proj_cfl_tiled!(inside_lo(g), inside_hi(g), b.red, SLOT_PROJ_CFL, a.f, a.u, b.x, lv.op, dt, a.bc, T(t), a.exitBC, xf)
        else
            red_launch(k_proj_cfl!, inside_lo(g), inside_hi(g), b.red, SLOT_PROJ_CFL, a.f, a.u, b.x, lv.op, dt, a.bc, T(t), a.exitBC, xf)
        end
        copy_exit!(a, a.f, a.u)
        a.u, a.f = a.f, a.u
    else
        launch(k_proj!, inside_lo(g), inside_hi(g), a.u, b.x, lv.op, dt, xf)
    end
    BC!(a, a.u, t; jfirst = xf === nothing ? 1 : 2)
end

function mom_halfstep_spec!(a::TFlow{3,T}, b::TPoisson, w::Int, t₀, t₁; cfl=false, tol=2e-3, itmx=32) where T
    dt_full = a.Δt[end]; dt = dt_full / T(w); idt = inv(dt)
    g = a.grid; lv = b.levels[1]; c2 = b.levels[2]
    lo, hi = inside_lo(g), inside_hi(g)
    xf = a.per[1] ? nothing : XBC(a.bc, zero(T), a.exitBC)
    b.cfl_ready = false
    checkcap(b.red, nblocks(lo, hi))
    @cuda k_set_flow_params!(b.sparams, Float32(dt), Float32(idt), Float32(dt_full), Float32(2eps(T) / dt))
    if w == 1
        key = (:step1, objectid(a.u), objectid(a.u⁰), objectid(a.f), objectid(lv.x), objectid(lv.z), objectid(lv.r),
               a.nband, a.nshell, a.exitBC, a.perdir, a.bc)
        graphed_seq!(b.step_graphs, b.step_seen, key) do
            copy_exit!(a, a.u, a.u⁰)
            mom_update!(a, a.u, a.u⁰, zero(T), false, b.sparams)
            xf === nothing && BC!(a, a.u, zero(T))
            a.exitBC && exitBC!(a, a.u, a.u⁰, b.sparams, zero(T))
            nb = launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.u, lv.op, b.sparams, xf)
            finish2!(b.red, nb, b.red.s, b.red.m, SLOT_RSUM, SLOT_R0)
            xf === nothing || BC!(a, a.u, zero(T); jfirst=2)
            @cuda k_init_solve!(b.fixd, b.ωd, b.sparams)
            vrb_body!(b; fix=true, exclb=false)
            nb1 = launch(k_incr_proj_tiled!, lo, hi, b.red.ps, b.red.pm, lv.r, lv.z, lv.x, a.f, a.u,
                         b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                         b.sparams, xf; cap=length(b.red.ps))
            finish!(b.red, nb1, b.red.s, b.red.m, SLOT_R)
            perBC!(lv.z, lv.op.g, b.per)
            copy_exit!(a, a.f, a.u)
            BC!(a, a.f, zero(T); jfirst = xf === nothing ? 1 : 2)
        end
    else
        key = (:step2, cfl, objectid(a.u), objectid(a.f), objectid(lv.x), objectid(lv.z), objectid(lv.r),
               a.nband, a.nshell, a.exitBC, a.perdir, a.bc)
        graphed_seq!(b.step_graphs, b.step_seen, key) do
            mom_update!(a, a.f, a.u, zero(T), true, b.sparams)
            copy_exit!(a, a.f, a.u)
            xf === nothing && BC!(a, a.f, zero(T))
            nb = launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.f, lv.op, b.sparams, xf)
            finish2!(b.red, nb, b.red.s, b.red.m, SLOT_RSUM, SLOT_R0)
            xf === nothing || BC!(a, a.f, zero(T); jfirst=2)
            @cuda k_init_solve!(b.fixd, b.ωd, b.sparams)
            vrb_body!(b; fix=true, exclb=false)
            nb1 = launch(k_incr_proj_tiled!, lo, hi, b.red.ps, b.red.pm, lv.r, lv.z, lv.x, a.u, a.f,
                         b.ϵb, b.ϵr, b.regb, b.regr, c2.x, c2.op.g, Per(lv.c), lv.op, b.gb, b.ωd, b.scd,
                         b.sparams, xf; cap=length(b.red.ps))
            finish!(b.red, nb1, b.red.s, b.red.m, SLOT_R)
            perBC!(lv.z, lv.op.g, b.per)
            copy_exit!(a, a.u, a.f)
            BC!(a, a.u, zero(T); jfirst = xf === nothing ? 1 : 2)
            cfl && cfl_tiled!(lo, hi, b.red, SLOT_PROJ_CFL, a.u, g)
        end
    end
    fetch!(b.red)
    r₁tol = WaterLily.l1n_tol(b.ml.levels[1], tol) / dt; r∞tol = tol / dt
    @log ", 0, $(getmax(b.red,SLOT_R0)*dt), $(getsum(b.red,SLOT_R0)*dt)\n"
    rnew, r∞ = getsum(b.red, SLOT_R), getmax(b.red, SLOT_R)
    @log ", 1, $(r∞*dt), $(rnew*dt)\n"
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
    nb = launch_resid_src_tiled!(b, lo, hi, lv.r, lv.x, a.u, lv.op, idt, nothing)
    finish2!(b.red, nb, b.red.s, b.red.m, SLOT_RSUM, SLOT_R0)
    solve!(b, dt; tol, itmx)
    if cfl
        if is_sm90()
            proj_cfl_tiled!(lo, hi, b.red, SLOT_PROJ_CFL, a.f, a.u, b.x, lv.op, dt, a.bc, zero(T), a.exitBC, xf)
        else
            red_launch(k_proj_cfl!, lo, hi, b.red, SLOT_PROJ_CFL, a.f, a.u, b.x, lv.op, dt, a.bc, zero(T), a.exitBC, xf)
        end
        copy_exit!(a, a.f, a.u)
        a.u, a.f = a.f, a.u
    else
        launch(k_proj!, lo, hi, a.u, b.x, lv.op, dt, xf)
    end
    BC!(a, a.u, zero(T); jfirst = xf === nothing ? 1 : 2)
    return nothing
end
"WaterLily.CFL of the velocity projected by `mom_project!(...; cfl=true)`."
cfl!(a::TFlow, b::TPoisson; Δt_max=10) = (b.cfl_ready || fetch!(b.red); min(Δt_max, inv(getmax(b.red, SLOT_PROJ_CFL) + 5a.ν)))
cfl!(a::TFlow, b::AbstractPoisson; Δt_max=10) = (fetch!(b.red); min(Δt_max, inv(getmax(b.red, SLOT_PROJ_CFL) + 5a.ν)))

# Streaming kernels (no shared-memory sums): 32×8×1 blocks are 3–7 % faster than 32×4×2.
# The Jacobi kernels keep 32×4×2, whose blocks hold whole 2ᵈ coarsening blocks (`FusedR`).
for k in (:k_gs!, :k_incr!, :k_prol_incr!, :k_resid_src!, :k_resid_biot!, :k_proj!, :k_proj_cfl!,
          :k_incr_proj_1c!, :k_incr_proj_cfl_1c!,
          :k_pack_reg!, :k_pre_rb16_sp!, :k_pre_rb32!, :k_restrict_rb!, :k_restrict_rb_sp!,
          :k_prol_dz_sp!, :k_vprol_red!, :k_vprol_add!, :k_vgs_s!, :k_vgs_sp!, :k_vblk_coarse!, :k_incr_dz_sp2!)
    @eval kernel_threads(::typeof($k), ::Val{3}, ext) = ext[1]*ext[2] >= BIG_PLANE ? (32, 8, 1) : threads_for(Val(3))
    @eval shrinkable(::typeof($k)) = true
end
