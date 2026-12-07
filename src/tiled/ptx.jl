# Inline PTX helpers for sm_80+ cache-policy loads/stores and sm_90+ PDL.
# Compile-time `Val` tags fall back to `@inbounds` / no-ops when disabled so older
# architectures (sm_75) compile cleanly without emitting sm_80+/sm_90+ PTX modifiers.

const PTX_GPtr{T} = Core.LLVMPtr{T, CUDA.CUDACore.AS.Global}

# Pure global loads WITHOUT `sideeffect` so LLVM can hoist loads before flag tests.
for (tag, qual) in (
    (:cs,      "cs"),
    (:l2,      "L2::256B"),
    (:last_l2, "L1::evict_last.L2::256B"),
)
    @eval @inline function gload(arr::AbstractArray{Float32}, idx::Integer, ::Val{$(QuoteNode(tag))})
        p = pointer(arr, idx)
        Base.llvmcall(
            $("""%v = call float asm "ld.global.$qual.f32 \$0, [\$1];", "=f,l"(ptr addrspace(1) %0)
                 ret float %v"""),
            Float32, Tuple{PTX_GPtr{Float32}}, p)
    end
end
@inline gload(arr, idx::Integer, ::Val) = @inbounds arr[idx]

@inline function gstore!(arr::AbstractArray{Float32}, idx::Integer, v::Float32, ::Val{:na})
    p = pointer(arr, idx)
    Base.llvmcall(
        """call void asm sideeffect "st.global.L1::no_allocate.f32 [\$0], \$1;", "l,f"(ptr addrspace(1) %0, float %1)
           ret void""",
        Cvoid, Tuple{PTX_GPtr{Float32}, Float32}, p, v)
end
@inline gstore!(arr, idx::Integer, v, ::Val) = (@inbounds arr[idx] = v; nothing)

@inline pdl_wait() = Base.llvmcall(
    """call void asm sideeffect "griddepcontrol.wait;", "~{memory}"()
       ret void""", Cvoid, Tuple{})

@inline pdl_launch_dependents() = Base.llvmcall(
    """call void asm sideeffect "griddepcontrol.launch_dependents;", ""()
       ret void""", Cvoid, Tuple{})
