# Advect the material points with the prescribed Taylor–Green field, independently
# of EDAC. Its time dependence factors out in τ=(1-exp(-decay*t))/decay.
function advected_coordinates(n, t; seed=1234)
    coords = initial_coordinates(n; seed)
    t == 0 && return coords
    tau = -expm1(-decay * t) / decay
    steps = ceil(Int, tau / 0.0015)
    step = tau / steps
    for i in axes(coords, 2)
        x = Vec2(view(coords, :, i))
        for _ in 1:steps
            a = velocity(x, 0.0)
            b = velocity(x + step/2 * a, 0.0)
            c = velocity(x + step/2 * b, 0.0)
            d = velocity(x + step * c, 0.0)
            x += step/6 * (a + 2b + 2c + d)
        end
        coords[:, i] .= mod.(x, 1)
    end
    return coords
end

function snapshot(coords, t, method; tolerance=1e-8, shift_p=0.0, boost=Vec2(0, 0),
                  alpha=0.0)
    n = isqrt(size(coords, 2))
    ode = problem(coords, 1.0, :lagrangian; alpha, nu=0.0,
                  initial_p=x -> pressure(x, 0.0) + shift_p,
                  initial_v=x -> velocity(x, t) + boost)
    v, u = ode.u0.x
    dv = zero(v)
    TP.kick!(dv, v, u, ode.p, 0.0)
    P = Projection(n^2)
    if method === :controlled
        apply_faces!(dv, v, u, ode.p, 0.0, P, 1/n, tolerance, method)
    elseif method !== :lagrangian
        throw(ArgumentError("unknown snapshot method: $method"))
    end
    semi = ode.p.semi
    system = only(semi.systems)
    GC.@preserve v dv begin
        vf = TP.wrap_v(v, system, semi)
        df = TP.wrap_v(dv, system, semi)
        acc = [TP.current_velocity(df, system, i) for i in eachindex(system.mass)]
        rate = [TP.current_pressure(df, system, i) for i in eachindex(system.mass)]
        vel = [TP.current_velocity(vf, system, i) for i in eachindex(system.mass)]
        p = TP.current_pressure(vf, system) .- TP.average_pressure(system, 1)
        exact = [-pi * Vec2(sinpi(4x[1]), sinpi(4x[2])) for x in eachcol(coords)]
        work = dot(system.mass, dot.(vel, acc)) +
               dot(system.mass .* p, rate) / system.sound_speed^2
        row = (; n, t, method, force_error=norm(acc - exact) / norm(exact),
               net_force=norm(sum(system.mass .* acc)), pressure_work=work,
               closure=method === :controlled ? P.peak_closure : missing,
               moment=method === :controlled ? P.peak_moment : missing)
        return (; row, acc, rate, projection=P)
    end
end

function pressure_modes(coords, t)
    n = isqrt(size(coords, 2))
    dx = 1/n
    rows = NamedTuple[]
    for mode in (:smooth, :alternating)
        # Alternate *initial particle labels*; the cloud may have since deformed.
        field = mode === :smooth ? [pressure(x, 0.0) for x in eachcol(coords)] :
                [isodd((a-1) % n + (a-1) ÷ n) ? -1.0 : 1.0 for a in axes(coords, 2)]
        field .-= mean(field)
        ode = problem(coords, 1.0, :lagrangian; nu=0.0, initial_p=field,
                      initial_v=x -> zero(Vec2))
        system = only(ode.p.semi.systems)
        v, u = ode.u0.x
        dv = zero(v)
        TP.kick!(dv, v, u, ode.p, 0.0)
        for method in (:lagrangian, :controlled)
            if method === :controlled
                apply_faces!(dv, v, u, ode.p, 0.0, Projection(n^2), dx, 1e-8, method)
            end
            GC.@preserve dv begin
                df = TP.wrap_v(dv, system, ode.p.semi)
                rate = TP.current_pressure(df, system)
                a = [TP.current_velocity(df, system, i) for i in eachindex(field)]
                # With v=0, dp/dt contains only diffusion. Acceleration instead
                # measures how strongly this pressure pattern couples to momentum.
                damping = -dx^2 * dot(field, rate) / (system.nu_edac * sum(abs2, field))
                coupling = dx * norm(a) / norm(field)
                push!(rows, (; n, t, mode, method, damping, coupling))
            end
        end
    end
    return rows
end

function write_snapshots(n, output)
    mkpath(output)
    path = joinpath(output, "$(n)_snapshots.csv")
    mode_path = joinpath(output, "$(n)_modes.csv")
    any(ispath, (path, mode_path)) &&
        error("snapshot output exists (use a fresh directory)")
    rows = NamedTuple[]
    modes = NamedTuple[]
    for t in (0.0, 0.2, 0.3, 0.6)
        coords = advected_coordinates(n, t)
        for method in (:lagrangian, :controlled)
            push!(rows, snapshot(coords, t, method).row)
        end
        append!(modes, pressure_modes(coords, t))
    end
    CSV.write(path, rows)
    CSV.write(mode_path, modes)
    return rows
end
