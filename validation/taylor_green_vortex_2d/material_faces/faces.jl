# Periodic, equal-mass, unit-reference-density EDAC research operator.
const Vec2 = SVector{2, Float64}
const Vec3 = SVector{3, Float64}
const Mat23 = TrixiParticles.SMatrix{2, 3, Float64, 6}
const Mat33 = TrixiParticles.SMatrix{3, 3, Float64, 9}

struct Edge
    i::Int
    j::Int
    offset::Vec2 # (x_j - x_i) / (2Δx), nearest periodic image
    weight::Float64
    native::Vec2
    gi::Vec2 # target-corrected gradients, both in the i-to-j orientation
    gj::Vec2
end

coefficients(e) = (Vec3(1, e.offset...), Vec3(-1, e.offset...))

mutable struct Projection
    edges::Vector{Edge}
    faces::Vector{Vec2}
    potential::Vector{Mat23}
    residual::Vector{Mat23}
    factor::Union{Nothing, SparseArrays.CHOLMOD.Factor{Float64, Int}}
    last_refresh::Float64
    stages::Int
    refreshes::Int
    factorizations::Int
    peak_closure::Float64
    peak_moment::Float64
end

function Projection(particles)
    return Projection(Edge[], Vec2[], zeros(Mat23, particles), zeros(Mat23, particles),
                      nothing, -Inf, 0, 0, 0, 0.0, 0.0)
end

function assemble_edges!(P, semi, system, coordinates, volumes, dx)
    empty!(P.edges)
    h = TP.initial_smoothing_length(system)
    kernel = system.smoothing_kernel
    radius = TP.compact_support(kernel, h)
    TP.foreach_point_neighbor(system, system, coordinates, coordinates, semi) do i, j, d, r
        (i >= j || r >= radius || r <= TP.almostzero(h)) && return
        g = TP.kernel_grad_unsafe(kernel, d, r, h)
        gi, gj = TP.correction_matrix(system, i) * g, TP.correction_matrix(system, j) * g
        scale = volumes[i]^2 + volumes[j]^2
        weight = -scale * dot(g, d) / r^2
        iszero(weight) && return
        weight > 0 && isfinite(weight) || error("invalid face weight on edge ($i, $j)")
        push!(P.edges, Edge(i, j, -d / (2dx), weight, scale / 2 * (gi + gj), gi, gj))
    end
    return P
end

# Evaluate Q A* - b on the faces which will actually be applied. For V₀=Δx²,
# dividing by Δx nondimensionalizes both closure and the scaled moment residual.
function measure!(P, dx)
    fill!(P.residual, Mat23(0, 0, -dx, 0, 0, -dx))
    resize!(P.faces, length(P.edges))
    for (a, e) in pairs(P.edges)
        ci, cj = coefficients(e)
        face = e.native - e.weight * (P.potential[e.i] * ci + P.potential[e.j] * cj)
        P.faces[a] = face
        P.residual[e.i] += face * ci'
        P.residual[e.j] += face * cj'
    end
    closure = maximum(r -> hypot(r[1], r[2]), P.residual) / dx
    moment = maximum(r -> sqrt(r[3]^2 + r[4]^2 + r[5]^2 + r[6]^2), P.residual) / dx
    isfinite(closure) && isfinite(moment) || error("non-finite material-face residual")
    return (; closure, moment)
end

# Q has two endpoints × three constraints per edge. Pin the redundant closure
# equation at particle one; the *full*, unpinned residual is still checked.
function factorize_geometry!(P)
    ne = length(P.edges)
    rows = Vector{Int}(undef, 6ne)
    vals = Vector{Float64}(undef, 6ne)
    for (a, e) in pairs(P.edges)
        ci, cj = coefficients(e)
        for k in 1:3
            rows[6a - 6 + k] = 3 * (e.i - 1) + k
            rows[6a - 3 + k] = 3 * (e.j - 1) + k
            vals[6a - 6 + k] = ci[k]
            vals[6a - 3 + k] = cj[k]
        end
    end
    Q = sparse(rows, repeat(1:ne; inner=6), vals, 3length(P.potential), ne)[2:end, :]
    weights = [e.weight for e in P.edges]
    P.factor = cholesky(Symmetric(Q * Diagonal(weights) * Q'))
    P.factorizations += 1
    return P
end

function correct_potential!(P)
    # Each Cartesian component solves the same scalar geometry system.
    n = length(P.potential)
    rhs = Matrix{Float64}(undef, 3n, 2)
    for i in 1:n
        rhs[(3i - 2):(3i), :] .= P.residual[i]'
    end
    # CHOLMOD takes two contiguous dense columns after dropping the gauge row.
    rhs[2:end, :] = P.factor \ rhs[2:end, :]
    rhs[1, :] .= 0
    for i in 1:n
        P.potential[i] += Mat23(view(rhs, (3i - 2):(3i), :)')
    end
    return P
end

function controlled_faces!(P, dx, tolerance)
    residual = measure!(P, dx)
    maximum(residual) <= tolerance && return residual
    P.refreshes += 1
    # A previous factorization can cheaply correct small geometry changes. Its
    # age is never an acceptance criterion: test both constraints again.
    if !isnothing(P.factor)
        for _ in 1:4
            previous = maximum(residual)
            correct_potential!(P)
            residual = measure!(P, dx)
            maximum(residual) <= tolerance / 2 && return residual
            maximum(residual) > 0.75previous && break
        end
    end
    fill!(P.potential, zero(Mat23))
    measure!(P, dx)
    factorize_geometry!(P)
    correct_potential!(P)
    residual = measure!(P, dx)
    maximum(residual) <= tolerance || error("geometry solve missed $tolerance: $residual")
    return residual
end

# Reproduce the fixed-budget comparator in the #1419 follow-up. Warm start,
# eight damped block-Jacobi sweeps every 0.005, re-evaluating faces at each stage.
function fixed_faces!(P, dx, t)
    residual = measure!(P, dx)
    t < P.last_refresh + 0.005 - 4eps() && return residual
    blocks = zeros(Mat33, length(P.potential))
    for e in P.edges
        ci, cj = coefficients(e)
        blocks[e.i] += e.weight * ci * ci'
        blocks[e.j] += e.weight * cj * cj'
    end
    all(b -> det(b) > 1e-12 * norm(b)^3, blocks) || error("rank-deficient local block")
    blocks .= inv.(blocks)
    for _ in 1:8
        for i in eachindex(blocks)
            P.potential[i] += 0.8 * (P.residual[i] * blocks[i])
        end
        residual = measure!(P, dx)
    end
    P.last_refresh = t
    P.refreshes += 1
    return residual
end

function apply_faces!(dv, v, u, p, t, P, dx, tolerance, method)
    semi = p.semi
    system = only(semi.systems)
    mass = system.mass
    GC.@preserve dv v u begin
        vf = TP.wrap_v(v, system, semi)
        df = TP.wrap_v(dv, system, semi)
        coords = TP.current_coordinates(TP.wrap_u(u, system, semi), system)
        rho, pressure = TP.current_density(vf, system), TP.current_pressure(vf, system)
        volumes = mass ./ rho
        assemble_edges!(P, semi, system, coords, volumes, dx)
        r = method === :fixed8 ? fixed_faces!(P, dx, t) :
            controlled_faces!(P, dx, tolerance)
        P.stages += 1
        P.peak_closure = max(P.peak_closure, r.closure)
        P.peak_moment = max(P.peak_moment, r.moment)

        # Replace just the native pressure force and acoustic compression. The
        # production kick! has already computed viscosity and EDAC diffusion.
        reference = TP.average_pressure(system, 1)
        c2 = system.sound_speed^2
        for (a, e) in pairs(P.edges)
            i, j = e.i, e.j
            p_i, p_j = pressure[i] - reference, pressure[j] - reference
            native_p = (rho[j] * p_i + rho[i] * p_j) / (rho[i] + rho[j])
            force = e.native * native_p - P.faces[a] * ((p_i + p_j) / 2)
            for k in 1:2
                df[k, i] += force[k] / mass[i]
                df[k, j] -= force[k] / mass[j]
            end
            vij = TP.current_velocity(vf, system, i) - TP.current_velocity(vf, system, j)
            work = dot(P.faces[a], vij) / 2
            df[3, i] += c2 * (work / mass[i] - rho[i] * volumes[j] * dot(vij, e.gi))
            df[3, j] += c2 * (work / mass[j] - rho[j] * volumes[i] * dot(vij, e.gj))
        end
    end
    return dv
end
