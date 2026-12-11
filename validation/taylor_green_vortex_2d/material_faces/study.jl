module MaterialFaceStudy

using TrixiParticles, OrdinaryDiffEqLowStorageRK
using LinearAlgebra, SparseArrays, Statistics
using CSV: CSV

const TP = TrixiParticles
include(joinpath(examples_dir(), "preprocessing", "relax_periodic_particles.jl"))
include("faces.jl")

const viscosity = 0.01
const decay = 2viscosity * (2pi)^2
function velocity(x, t)
    return exp(-decay * t) * Vec2(-cospi(2x[1]) * sinpi(2x[2]),
                                  sinpi(2x[1]) * cospi(2x[2]))
end
pressure(x, t) = -exp(-2decay * t) * (cospi(4x[1]) + cospi(4x[2])) / 4

function initial_coordinates(n; seed=1234)
    n >= 16 || throw(ArgumentError("use at least 16 particles per axis"))
    dx = 1 / n
    coords = RectangularShape(dx, (n, n), (0.0, 0.0); density=1.0).coordinates
    box = PeriodicBox(min_corner=(0.0, 0.0), max_corner=(1.0, 1.0))
    relax_periodic_particles!(coords, dx, box; seed)
    return coords
end

function problem(coords, stop, method; alpha=0.2, nu=viscosity,
                 initial_p=x -> pressure(x, 0.0), initial_v=x -> velocity(x, 0.0))
    dx = 1 / isqrt(size(coords, 2))
    ic = InitialCondition(; coordinates=copy(coords), density=1.0, mass=dx^2,
                          particle_spacing=dx, pressure=initial_p, velocity=initial_v)
    shift = method === :sun ? ConsistentShiftingSun2019() : nothing
    system = EntropicallyDampedSPHSystem(ic; smoothing_kernel=WendlandC6Kernel{2}(),
                                         smoothing_length=2.5dx, sound_speed=10.0, alpha,
                                         density_calculator=SummationDensity(),
                                         density_correction=ShepardKernelCorrection(),
                                         gradient_correction=GradientCorrection(),
                                         viscosity=iszero(nu) ? nothing :
                                                   ViscosityAdami(; nu),
                                         average_pressure_reduction=true,
                                         shifting_technique=shift)
    box = PeriodicBox(min_corner=(0.0, 0.0), max_corner=(1.0, 1.0))
    search = GridNeighborhoodSearch{2}(; periodic_box=box)
    semi = Semidiscretization(system; parallelization_backend=SerialBackend(),
                              neighborhood_search=search)
    return semidiscretize(semi, (0.0, stop); reset_threads=false)
end

function reconstructed_problem(base, P, dx, tolerance, method)
    function kick_faces!(dv, v, u, p, t)
        TP.kick!(dv, v, u, p, t)
        return apply_faces!(dv, v, u, p, t, P, dx, tolerance, method)
    end
    return TP.DynamicalODEProblem(kick_faces!, TP.drift!, base.u0.x..., base.tspan, base.p)
end

function errors(v, u, semi, t)
    system = only(semi.systems)
    GC.@preserve v u begin
        vf = TP.wrap_v(v, system, semi)
        points = eachcol(TP.current_coordinates(TP.wrap_u(u, system, semi), system))
        exact_p = [pressure(x, t) for x in points]
        exact_v = [velocity(x, t) for x in points]
        vel = [TP.current_velocity(vf, system, i) for i in eachindex(exact_p)]
        p_error = TP.current_pressure(vf, system) - exact_p
        return (; t, velocity_rel=norm(vel - exact_v) / norm(exact_v),
                pressure_rel=norm(p_error .- mean(p_error)) / norm(exact_p))
    end
end

function time_rms(history, field)
    ts = getproperty.(history, :t)
    q = abs2.(getproperty.(history, field))
    return sqrt(dot(diff(ts), q[1:(end - 1)] + q[2:end]) / (2 * last(ts)))
end

function run_case(n, stop, method; tolerance=0.01, seed=1234)
    method in (:lagrangian, :sun, :fixed8, :controlled) ||
        throw(ArgumentError("unknown method: $method"))
    isfinite(tolerance) && tolerance > 0 ||
        throw(ArgumentError("tolerance must be finite and positive"))
    0 < stop <= 0.6 || throw(ArgumentError("set final time in (0, 0.6]"))
    dx = 1 / n
    base = problem(initial_coordinates(n; seed), stop, method)
    P = Projection(n^2)
    use_faces = method in (:controlled, :fixed8)
    ode = use_faces ? reconstructed_problem(base, P, dx, tolerance, method) : base

    # Same fixed steps and output times as the phase-one wide C6 comparison.
    dt_cap = min(dx / 44, dx^2 / (8viscosity))
    dt = 0.2 / (10ceil(Int, 0.2 / (10dt_cap)))
    ts = [t for t in (0.0, 0.1, 0.2, 0.24, 0.28, 0.3, 0.36, 0.4, 0.5) if t < stop]
    push!(ts, stop)
    sol = solve(ode, RDPK3SpFSAL49(); dt, adaptive=false, tstops=ts, saveat=ts,
                save_everystep=false, callback=UpdateCallback())
    sol.retcode == ReturnCode.Success && sol.t ≈ ts ||
        error("incomplete solve: $(sol.retcode)")
    info = (; n, seed, method, tolerance=method === :controlled ? tolerance : missing)
    history = [(; info..., errors(state.x..., ode.p.semi, t)...)
               for (state, t) in zip(sol.u, sol.t)]
    all(row -> isfinite(row.velocity_rel) && isfinite(row.pressure_rel), history) ||
        error("non-finite Taylor–Green error")
    summary = (; info..., stop, dt, steps=sol.stats.naccept,
               velocity_rms=time_rms(history, :velocity_rel),
               pressure_rms=time_rms(history, :pressure_rel),
               velocity_end=last(history).velocity_rel,
               pressure_end=last(history).pressure_rel,
               geometry_evaluations=P.stages, refreshes=P.refreshes,
               factorizations=P.factorizations,
               max_closure=use_faces ? P.peak_closure : missing,
               max_moment=use_faces ? P.peak_moment : missing)
    return summary, history
end

include("snapshot.jl")

function main(args)
    if length(args) == 3 && first(args) == "snapshot"
        return write_snapshots(parse(Int, args[2]), args[3])
    end
    length(args) >= 4 ||
        error("usage: study.jl N T_END OUTPUT_DIR lagrangian|sun|fixed8|TOL [more cases...]")
    n, stop, output = parse(Int, args[1]), parse(Float64, args[2]), args[3]
    mkpath(output)
    for selection in args[4:end]
        tol = tryparse(Float64, selection)
        method = isnothing(tol) ? Symbol(selection) : :controlled
        prefix = joinpath(output, "$(n)_$(stop)_$(selection)")
        paths = (prefix * "_summary.csv", prefix * "_history.csv")
        any(ispath, paths) &&
            error("output already exists: $prefix (use a fresh directory)")
        summary, history = run_case(n, stop, method; tolerance=something(tol, 0.01))
        CSV.write(paths[2], history)
        CSV.write(paths[1], [summary])
        println(summary)
        flush(stdout)
    end
end

end # module MaterialFaceStudy

if abspath(PROGRAM_FILE) == @__FILE__
    MaterialFaceStudy.BLAS.set_num_threads(1)
    MaterialFaceStudy.main(ARGS)
end
