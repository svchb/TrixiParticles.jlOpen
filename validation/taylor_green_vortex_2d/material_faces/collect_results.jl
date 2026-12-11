# Combine the parallel runs into four small, reviewable CSVs. Require the whole
# run matrix so an interrupted run cannot silently drop a method or resolution.
using CSV: CSV

function collect_results(coupled, frozen, output, grids)
    groups = (; summary=NamedTuple[], history=NamedTuple[], snapshots=NamedTuple[],
              modes=NamedTuple[])
    for n in grids, label in ("lagrangian", "sun", "fixed8", "0.03", "0.003")
        prefix = joinpath(coupled, "$(n)_0.6_$(label)")
        summary = only(CSV.File(prefix * "_summary.csv"))
        history = collect(CSV.File(prefix * "_history.csv"))
        tol = tryparse(Float64, label)
        name = isnothing(tol) ? label : "controlled"
        @assert summary.n == n && summary.method == name && summary.stop == 0.6
        @assert length(history) == 10 && first(history).t == 0 && last(history).t == 0.6
        @assert all(r -> r.n == n && r.method == name && r.seed == summary.seed, history)
        @assert issorted(getproperty.(history, :t)) && allunique(getproperty.(history, :t))
        @assert last(history).pressure_rel == summary.pressure_end
        @assert last(history).velocity_rel == summary.velocity_end
        if !isnothing(tol)
            @assert all(r -> r.tolerance == tol, history) && summary.tolerance == tol
            @assert max(summary.max_closure, summary.max_moment) <= tol
        end
        push!(groups.summary, NamedTuple(summary))
        append!(groups.history, NamedTuple.(history))
    end
    for n in (32, 64), key in (:snapshots, :modes)
        rows = CSV.File(joinpath(frozen, "$(n)_$(key).csv"))
        @assert all(r -> r.n == n, rows) && length(rows) == (key === :snapshots ? 8 : 16)
        append!(groups[key], NamedTuple.(rows))
    end
    mkpath(output)
    for key in keys(groups)
        CSV.write(joinpath(output, "$key.csv"), groups[key])
    end
    return nothing
end

length(ARGS) >= 3 ||
    error("usage: collect_results.jl COUPLED_DIR SNAPSHOT_DIR OUTPUT_DIR [N...]")
collect_results(ARGS[1:3]..., length(ARGS) == 3 ? (16, 32, 64) : parse.(Int, ARGS[4:end]))
