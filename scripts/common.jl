# Shared provenance, manifest capture, timing, and path helpers for benchmark and
# validation scripts.

if !isdefined(@__MODULE__, :_TURBOLILY_SCRIPTS_COMMON)
const _TURBOLILY_SCRIPTS_COMMON = true

using Dates, Statistics, TOML

const REPO_ROOT = abspath(joinpath(@__DIR__, ".."))

default_figdir(sub::AbstractString = joinpath("figures", "v1")) = joinpath(REPO_ROOT, "plots", sub)
default_datadir(sub::AbstractString) = joinpath(REPO_ROOT, "data", sub)

function git_info(repo_dir::AbstractString = REPO_ROOT)
    isdir(joinpath(repo_dir, ".git")) || isfile(joinpath(repo_dir, ".git")) ||
        return (; commit = "", full_commit = "", branch = "", dirty = false)
    commit = try readchomp(`git -C $repo_dir rev-parse --short HEAD`) catch; "" end
    full_commit = try readchomp(`git -C $repo_dir rev-parse HEAD`) catch; "" end
    branch = try readchomp(`git -C $repo_dir rev-parse --abbrev-ref HEAD`) catch; "" end
    dirty = try
        !isempty(readchomp(`git -C $repo_dir status --porcelain --untracked-files=no`))
    catch
        false
    end
    return (; commit, full_commit, branch, dirty)
end

function _find_manifest(env_dir::AbstractString)
    cand = joinpath(env_dir, "Manifest.toml")
    isfile(cand) && return cand
    p = Base.active_project()
    p === nothing && return nothing
    cand2 = joinpath(dirname(p), "Manifest.toml")
    return isfile(cand2) ? cand2 : nothing
end

function pkg_provenance(pkg_name::AbstractString; env_dir::AbstractString = dirname(something(Base.active_project(), joinpath(REPO_ROOT, "Project.toml"))))
    out = Dict{String, Any}()
    mpath = _find_manifest(env_dir)
    mpath === nothing && return out
    manifest = try TOML.parsefile(mpath) catch; return out end
    deps = get(manifest, "deps", nothing)
    deps isa AbstractDict || return out
    entries = get(deps, pkg_name, nothing)
    entries isa AbstractVector && !isempty(entries) || return out
    e = entries[1]
    for k in ("version", "git-tree-sha1", "repo-url", "repo-rev", "path", "uuid")
        haskey(e, k) && (out[replace(k, "-" => "_")] = string(e[k]))
    end
    if haskey(e, "path")
        p = isabspath(e["path"]) ? e["path"] : abspath(joinpath(dirname(mpath), e["path"]))
        gi = git_info(p)
        isempty(gi.full_commit) || (out["git_commit"] = gi.full_commit)
        isempty(gi.commit) || (out["git_short"] = gi.commit)
        out["dirty"] = gi.dirty
    end
    return out
end

function _cuda_provenance()
    out = Dict{String, Any}()
    isdefined(Main, :CUDA) || return out
    cuda = getfield(Main, :CUDA)
    out["package_version"] = try string(pkgversion(cuda)) catch; "" end
    ok = try cuda.functional() catch; false end
    ok || return out
    out["gpu_name"] = try cuda.name(cuda.device()) catch; "" end
    out["vram_gib"] = try round(cuda.total_memory() / 2^30; digits = 2) catch; 0.0 end
    out["driver_version"] = try string(cuda.driver_version()) catch; "" end
    out["runtime_version"] = try string(cuda.runtime_version()) catch; "" end
    return out
end

function provenance_dict(;
    env_dir::AbstractString = dirname(something(Base.active_project(), joinpath(REPO_ROOT, "Project.toml"))),
    repo_dir::AbstractString = REPO_ROOT,
    extra::AbstractDict = Dict{String, Any}(),
)
    tl_git = git_info(repo_dir)
    tl_pkg = pkg_provenance("TurboLily"; env_dir)
    tl = Dict{String, Any}(
        "commit" => tl_git.commit,
        "full_commit" => tl_git.full_commit,
        "branch" => tl_git.branch,
        "dirty" => tl_git.dirty,
    )
    haskey(tl_pkg, "version") && (tl["version"] = tl_pkg["version"])

    wl = pkg_provenance("WaterLily"; env_dir)
    if !haskey(wl, "git_commit") && haskey(wl, "repo_rev")
        wl["git_commit"] = wl["repo_rev"]
    end

    d = Dict{String, Any}(
        "timestamp_utc" => Dates.format(now(UTC), Dates.DateFormat("yyyy-mm-ddTHH:MM:SS")) * "Z",
        "hostname" => gethostname(),
        "julia_version" => string(VERSION),
        "turbolily" => tl,
        "waterlily" => wl,
        "biotsavartbcs" => pkg_provenance("BiotSavartBCs"; env_dir),
    )
    cuda_info = _cuda_provenance()
    isempty(cuda_info) || (d["cuda"] = cuda_info)
    for (k, v) in extra
        d[string(k)] = v
    end
    return d
end

function _atomic_write_text(path::AbstractString, content::AbstractString)
    tmp = path * ".tmp." * string(getpid())
    open(tmp, "w") do io
        write(io, content)
    end
    Base.mv(tmp, path; force = true)
    return path
end

function _copy_if_changed(src::AbstractString, dst::AbstractString)
    isfile(src) || return nothing
    txt = read(src, String)
    if isfile(dst) && read(dst, String) == txt
        return dst
    end
    return _atomic_write_text(dst, txt)
end

function save_provenance(
    outdir::AbstractString;
    prefix::AbstractString = "",
    env_dir::AbstractString = dirname(something(Base.active_project(), joinpath(REPO_ROOT, "Project.toml"))),
    repo_dir::AbstractString = REPO_ROOT,
    extra::AbstractDict = Dict{String, Any}(),
)
    mkpath(outdir)
    meta = provenance_dict(; env_dir, repo_dir, extra)
    mname = isempty(prefix) ? "metadata.toml" : "$(prefix)_metadata.toml"
    buf = IOBuffer()
    TOML.print(buf, meta)
    _atomic_write_text(joinpath(outdir, mname), String(take!(buf)))
    _copy_if_changed(joinpath(env_dir, "Manifest.toml"), joinpath(outdir, "Manifest.toml"))
    _copy_if_changed(joinpath(env_dir, "Project.toml"), joinpath(outdir, "Project.toml"))
    return meta
end

"""
    timed_steps(step!, reset!; warmup_steps=50, warmup_s=2.0, nreps=5, nsteps=25, sync=...)

Warm up for at least `warmup_steps` and `warmup_s` wall-clock seconds, then run `nreps`
repeats of `nsteps` consecutive steps, calling `reset!()` before warmup and before every repeat.
Returns per-step timings in ms: `(; times_ms, median_ms, min_ms, std_ms)`.
"""
function timed_steps(
    step!::Function,
    reset!::Function;
    warmup_steps::Int = 50,
    warmup_s::Real = 2.0,
    nreps::Int = 5,
    nsteps::Int = 25,
    sync::Function = () -> CUDA.synchronize(),
)
    reset!()
    sync()
    t0 = time()
    k = 0
    while k < warmup_steps || (time() - t0) < warmup_s
        step!()
        k += 1
    end
    sync()

    times_ms = Vector{Float64}(undef, nreps)
    for r in 1:nreps
        reset!()
        sync()
        ts = time_ns()
        for _ in 1:nsteps
            step!()
        end
        sync()
        times_ms[r] = (time_ns() - ts) / 1.0e6 / nsteps
    end
    return (; times_ms, median_ms = median(times_ms), min_ms = minimum(times_ms), std_ms = length(times_ms) > 1 ? std(times_ms) : 0.0)
end

end
