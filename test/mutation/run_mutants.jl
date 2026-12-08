# Mutation testing: puts one deliberate bug (a "mutant") at a time into a scratch checkout of
# TurboLily, runs the test suite on it, and records whether the suite fails (the mutant is
# caught) or passes (it survives). A surviving mutant is a bug the suite cannot see.
#
# The mutants are in mutants.toml. Each has an `old` text that occurs once in `file`, its
# replacement `new`, and the backend that executes the code ("generic", "tiled", "both" or
# "sm90"); the run tests only the backends that can reach the mutant.
#
# Usage (on a GPU host; this driver needs no packages, the test runs are child processes):
#
#     git worktree add --detach /path/to/scratch HEAD      # a clean checkout to mutate
#     cp Manifest.toml /path/to/scratch/
#     CUDA_VISIBLE_DEVICES=3 julia test/mutation/run_mutants.jl /path/to/scratch OUTDIR [ids...] [--long] [--timeout=MIN]
#
# Never point it at a checkout with work in progress: it rewrites files in `src/` (and restores
# them after each mutant, also on an error or Ctrl-C). One scratch checkout per concurrent run.
#
# Per mutant it writes OUTDIR/logs/<id>.log and appends one line to OUTDIR/results_<host>_<gpu>.tsv:
# id, backend, status, seconds, first failing test set. Status: `caught` (a test failed or
# errored), `survived` (the suite passed), `timeout`, or `invalid` (the package did not load:
# the mutant is broken, not caught). `--long` also runs test/long_tests.jl (for survivors).
# Summarize with test/mutation/report.jl.
import TOML
using Printf, Dates

const HERE = @__DIR__

function parse_args(args)
    pos = filter(a -> !startswith(a, "--"), args)
    length(pos) >= 2 || error("usage: run_mutants.jl SCRATCH OUTDIR [ids...] [--long] [--timeout=MIN]")
    long = "--long" in args
    tmin = 40.0
    for a in args
        startswith(a, "--timeout=") && (tmin = parse(Float64, split(a, '=')[2]))
    end
    return abspath(pos[1]), abspath(pos[2]), pos[3:end], long, tmin
end

backends_for(b) = b == "generic" ? "generic" : b == "tiled" || b == "sm90" ? "tiled" : "generic,tiled"

# the first failing or erroring test set, from the Test output in the log
function first_failure(log)
    for l in eachline(IOBuffer(log))
        m = match(r"^(.*): (Test Failed|Error During Test) at", l)
        m === nothing || return strip(m[1]) * " (" * m[2] * ")"
    end
    m = match(r"Test Summary:\s*\|.*\n(\S.*?)\s*\|", log)   # fail-fast may print only a summary
    return m === nothing ? "" : strip(m[1])
end

function classify(log, code, timed_out)
    timed_out && return "timeout"
    code == 0 && return "survived"
    occursin(r"Test Failed at|Error During Test at|Some tests did not pass|FailFastError", log) && return "caught"
    return "invalid"   # no test ran to a result: precompile or load failure
end

function run_one(m, scratch, outdir, long, tmin)
    file = joinpath(scratch, m["file"])
    src = read(file, String)
    count(m["old"], src; overlap=false) == 1 ||
        return ("invalid", 0.0, "old text does not occur exactly once")
    logf = joinpath(outdir, "logs", m["id"] * (long ? "_long" : "") * ".log")
    env = Dict("JULIA_TEST_FAILFAST" => "true", "TURBOLILY_TEST_BACKENDS" => backends_for(m["backend"]),
               "TURBOLILY_LONG_TESTS" => long ? "1" : "0")
    cmd = setenv(`julia --project=$scratch -e "using Pkg; Pkg.test()"`, merge(ENV, env); dir=scratch)
    t0 = time(); code = -1; timed_out = false
    try
        write(file, replace(src, m["old"] => m["new"]; count=1))
        open(logf, "w") do io
            println(io, "mutant ", m["id"], ": ", m["what"], "\n", "-"^80)
            p = run(pipeline(cmd; stdout=io, stderr=io); wait=false)
            while process_running(p)
                if time() - t0 > 60tmin
                    timed_out = true; kill(p); sleep(5); process_running(p) && kill(p, Base.SIGKILL)
                end
                sleep(2)
            end
            code = p.exitcode
        end
    finally
        write(file, src)
    end
    log = read(logf, String)
    st = classify(log, code, timed_out)
    return (st, time() - t0, st == "caught" ? first_failure(log) : "")
end

function main(args)
    scratch, outdir, ids, long, tmin = parse_args(args)
    isfile(joinpath(scratch, "Project.toml")) || error("$scratch is not a TurboLily checkout")
    occursin("TurboLily", read(joinpath(scratch, "Project.toml"), String)) || error("$scratch is not TurboLily")
    mutants = TOML.parsefile(joinpath(HERE, "mutants.toml"))["mutant"]
    isempty(ids) || (mutants = filter(m -> m["id"] in ids, mutants))
    mkpath(joinpath(outdir, "logs"))
    gpu = get(ENV, "CUDA_VISIBLE_DEVICES", "all")
    res = joinpath(outdir, "results_$(gethostname())_$(gpu).tsv")
    t0 = time()
    for (k, m) in enumerate(mutants)
        st, sec, failed_at = run_one(m, scratch, outdir, long, tmin)
        open(res, "a") do io
            println(io, join((m["id"] * (long ? " [long]" : ""), m["backend"], st, round(Int, sec), failed_at), '\t'))
        end
        el = time() - t0; eta = el / k * (length(mutants) - k)
        @printf "%s  %d of %d  %-28s %-9s %5.0f s   elapsed %.0f min, about %.0f min left (done ~%s)\n" Dates.format(now(), "HH:MM") k length(mutants) m["id"] st sec el/60 eta/60 Dates.format(now() + Second(round(Int, eta)), "HH:MM")
        flush(stdout)
    end
    println("DONE")
end

main(ARGS)
