using LinearAlgebra, Test
include("study.jl")
using .MaterialFaceStudy: MaterialFaceStudy as Study

BLAS.set_num_threads(1)

@testset "Constrained material faces on a deformed cloud" begin
    n = 16
    dx = 1/n
    coords = Study.advected_coordinates(n, 0.3)
    q = Study.snapshot(coords, 0.3, :controlled)
    @test q.row.net_force < 1e-11
    @test abs(q.row.pressure_work) < 1e-11
    @test q.row.force_error < Study.snapshot(coords, 0.3, :lagrangian).row.force_error

    # Independent constant and affine field checks on the applied face vectors.
    # Use local minimum-image displacements, also across the periodic seam.
    closure = zeros(Study.Vec2, n^2)
    slope = zeros(Study.Vec2, n^2)
    gradient = Study.Vec2(0.7, -1.3)
    for (e, face) in zip(q.projection.edges, q.projection.faces)
        s = Study.Vec2(coords[:, e.j] - coords[:, e.i])
        s -= round.(s)
        closure[e.i] += face
        closure[e.j] -= face
        contribution = face * dot(gradient, s) / (2dx^2)
        slope[e.i] += contribution
        slope[e.j] += contribution
    end
    @test maximum(norm, closure) / dx < 1e-8
    @test maximum(g -> norm(g - gradient), slope) < 1e-8 * norm(gradient)

    boosted = Study.snapshot(coords, 0.3, :controlled; shift_p=7.0, boost=Study.Vec2(-3, 2))
    @test boosted.acc ≈ q.acc atol=1e-11
    @test boosted.rate ≈ q.rate atol=1e-11

    # Isolate native diffusion by differencing α on/off. Reconstruction changes
    # only acoustic compression/force, even on moving, nonuniform particles.
    native0 = Study.snapshot(coords, 0.3, :lagrangian).rate
    diffusion = Study.snapshot(coords, 0.3, :lagrangian; alpha=0.2).rate - native0
    @test norm(diffusion) > 1e-3
    @test Study.snapshot(coords, 0.3, :controlled; alpha=0.2).rate - q.rate ≈ diffusion

    modes = Study.pressure_modes(coords, 0.3)
    for mode in (:smooth, :alternating)
        native, controlled = filter(row -> row.mode === mode, modes)
        @test native.damping > 0 && controlled.damping ≈ native.damping
        @test isfinite(controlled.coupling)
    end
    # No force update may be accepted on an infeasible stencil.
    @test_throws PosDefException Study.controlled_faces!(Study.Projection(2), dx, 1e-8)
end

@testset "Residual control during time integration" begin
    for method in (:lagrangian, :sun, :fixed8, :controlled)
        row, history = Study.run_case(16, 0.03, method; tolerance=0.001)
        @test last(history).t == 0.03
        @test isfinite(row.velocity_rms) && isfinite(row.pressure_rms)
        if method === :controlled
            @test row.geometry_evaluations > row.steps > 0
            @test 0 < row.factorizations <= row.refreshes <= row.geometry_evaluations
            @test max(row.max_closure, row.max_moment) <= row.tolerance
        end
    end
end
