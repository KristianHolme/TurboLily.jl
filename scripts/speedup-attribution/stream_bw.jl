# Empirical HBM3 memory bandwidth microbenchmark on GH200 (512x256x256 Float32 = 128 MiB/array, > 2.5x 50 MiB L2).
using CUDA, Statistics, Printf

function k_copy!(dst, src, n::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n && (@inbounds dst[i] = src[i])
    return nothing
end

function k_triad!(a, b, c, s::Float32, n::Int32)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n && (@inbounds a[i] = b[i] + s * c[i])
    return nothing
end

function bench_bw(f, bytes; warmup = 10, reps = 30)
    for _ in 1:warmup
        f()
    end
    CUDA.synchronize()
    ts = [Float64(CUDA.@elapsed(f())) for _ in 1:reps] # seconds
    tmin = minimum(ts)
    tmed = median(ts)
    return bytes / tmed / 1e12, bytes / tmin / 1e12, 1e3 * tmed, 1e3 * tmin
end

n = 512 * 256 * 256
n32 = Int32(n)
nb = cld(n, 256)
a = CUDA.rand(Float32, n)
b = CUDA.rand(Float32, n)
c = CUDA.rand(Float32, n)

for (name, f, bytes) in (
    ("copyto! (8 B/elem)", () -> copyto!(a, b), 8.0 * n),
    ("kernel copy (8 B/elem)", () -> @cuda(threads = 256, blocks = nb, k_copy!(a, b, n32)), 8.0 * n),
    ("STREAM triad (12 B/elem)", () -> @cuda(threads = 256, blocks = nb, k_triad!(a, b, c, 2.5f0, n32)), 12.0 * n),
)
    med_tbs, max_tbs, med_ms, min_ms = bench_bw(f, bytes)
    @printf "%-26s  med=%.3f ms (%.3f TB/s)  min=%.3f ms (%.3f TB/s)\n" name med_ms med_tbs min_ms max_tbs
end
