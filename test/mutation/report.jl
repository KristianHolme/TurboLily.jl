# Summarizes mutation runs: reads OUTDIR/results_*.tsv (from run_mutants.jl) and mutants.toml,
# and prints a Markdown table with the catch rate. A mutant run with and without `--long` shows
# both results. Usage: julia test/mutation/report.jl OUTDIR > OUTDIR/REPORT.md
import TOML
using Printf

outdir = ARGS[1]
mutants = TOML.parsefile(joinpath(@__DIR__, "mutants.toml"))["mutant"]
res = Dict{String,Vector{String}}()   # "id" or "id [long]" => last result line's fields
for f in filter(f -> startswith(f, "results_") && endswith(f, ".tsv"), readdir(outdir))
    for l in eachline(joinpath(outdir, f))
        p = split(l, '\t'); res[p[1]] = p
    end
end

println("| id | file | backend | default suite | first failing test set | with long tests | bug |")
println("|---|---|---|---|---|---|---|")
n = Dict{String,Int}()
for m in mutants
    r = get(res, m["id"], nothing); rl = get(res, m["id"] * " [long]", nothing)
    st = r === nothing ? "not run" : r[3]
    stl = rl === nothing ? "" : rl[3]
    n[st] = get(n, st, 0) + 1
    final = stl == "caught" ? "caught (long)" : st
    n["final " * final] = get(n, "final " * final, 0) + 1
    failed_at = r === nothing ? "" : replace(get(r, 5, ""), "|" => "\\|")
    @printf "| %s | %s | %s | %s | %s | %s | %s |\n" m["id"] m["file"] m["backend"] st failed_at stl replace(m["what"], "|" => "\\|", "\n" => " ")
end
valid = sum(get(n, k, 0) for k in ("caught", "survived", "timeout"))
println()
@printf "Default suite: %d caught, %d survived, %d timed out, %d invalid, %d not run (%d of %d valid mutants caught, %.0f%%).\n" get(n, "caught", 0) get(n, "survived", 0) get(n, "timeout", 0) get(n, "invalid", 0) get(n, "not run", 0) get(n, "caught", 0) valid 100 * get(n, "caught", 0) / max(valid, 1)
haskey(n, "final caught (long)") && @printf "With the long tests: %d more caught.\n" n["final caught (long)"]
