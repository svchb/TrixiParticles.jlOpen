# Phase 2: pressure-force reconstruction on moving EDAC particles

Does enforcing the pressure-force constraints to a **measured tolerance at every
Runge–Kutta stage** improve fully Lagrangian EDAC? This is the experiment proposed in the
[#1419 follow-up](https://github.com/trixi-framework/TrixiParticles.jl/pull/1419#issuecomment-7635790211)
to the [#1286 consistency study](https://github.com/trixi-framework/TrixiParticles.jl/pull/1286).
Phase one found that an exact fit gave a much better pressure force on a prescribed
cloud, but a fixed-budget reconstruction lost its early advantage in a coupled vortex.

**First coupled result:** at 32², tightening the maximum residual from `0.03` to
`0.003` changed time-RMS pressure error from **75.6% to 74.7%**. The same cloud with
fixed-budget faces gave 69.7%, native unshifted EDAC 53.8%, and native Sun 11.3%.
The reconstruction was more accurate on the frozen manufactured field: at 64² and
`t=0.3` the relative force error fell from 220.4% to 6.54%. These are different
measurements; the snapshot improvement did not predict the 32² coupled result.

See the [coupled summaries](reference/summary.csv), [histories](reference/history.csv),
[manufactured-force errors](reference/snapshots.csv), and [pressure-mode probes](reference/modes.csv).
The reference runs used the #1293 solver at `c891aabea` (the same `src/` and examples
as #1286 at `995730084`), Julia 1.11.9, PointNeighbors 0.6.9,
OrdinaryDiffEqLowStorageRK 3.4.0, and a single CPU/BLAS thread.

## Reproduce

From the repository root with Julia 1.11 or newer (the project uses this checkout):

```bash
S=validation/taylor_green_vortex_2d/material_faces
julia --project="$S" -e 'using Pkg; Pkg.instantiate()'
julia --project="$S" -t1 --check-bounds=yes "$S/runtests.jl"

# Each numeric argument is a dimensionless constraint tolerance.
for n in 16 32 64; do
    julia --project="$S" -t1 -O2 "$S/study.jl" "$n" 0.6 out/material_faces lagrangian sun fixed8 0.03 0.003
done
for n in 32 64; do
    julia --project="$S" -t1 -O2 "$S/study.jl" snapshot "$n" out/material_faces
done
julia --project="$S" "$S/collect_results.jl" out/material_faces out/material_faces out/material_faces/tables
```

For a quick run use `16 0.03 out/material_faces_smoke 0.001`. The runner writes one
history and summary CSV per completed case, refuses to overwrite output, and throws
if the projection fails or the integrator does not reach the final time. Tight
tolerances at 64² require many sparse factorizations; run cases separately if desired.
The snapshot command also writes a CSV of smooth- and alternating-pressure probes.

## Matched coupled experiment

- 2D periodic Taylor–Green: `L=U=ρ₀=1`, `Re=100`, physical `ν=0.01`, `c=10`.
  Sample initial fields on the same relaxed cloud from #1418, seed `1234`.
- All methods use summation density, Shepard plus gradient correction, Wendland C6
  at `h=2.5Δx`, Adami physical viscosity, and the same shared pressure reference.
  Native EDAC pressure diffusion is `αhc/8` with `α=0.2` in every coupled run.
- `lagrangian` and `sun` use the production solver without and with integrated Sun
  shifting respectively. `fixed8` and the tolerance runs are **unshifted** and use
  the same experimental pressure force and acoustic compression. The only difference
  between these last two methods is the geometry solve.
- All cases use fixed-step `RDPK3SpFSAL49` with the same conservative cap as phase one
  (`min(Δx/44, Δx²/(8ν))`, rounded down to tile `0.2`). Report relative L2 errors of
  physical velocity and pressure at the **current particle positions**. Remove one
  spatially constant offset from the pressure error. Time-RMS is the trapezoidal
  integral of squared relative error on the common sample times `0, .1, .2, .24,
  .28, .3, .36, .4, .5, .6`, normalized by elapsed time, then square-rooted.

## What is constrained?

The native pressure force has antisymmetric pair coefficients, but their sum at a
particle need not vanish. This produces a force term proportional to the local
pressure level relative to the shared reference. It can be large on a deformed
cloud even when every gradient correction matrix is invertible.

For each unordered neighbor pair reconstruct one shared vector `Aᵢⱼ = −Aⱼᵢ`.
It should close the faces around each particle and reproduce a linear pressure:

```math
\sum_j A_{ij}=0,\qquad
\frac12\sum_j A_{ij}(x_j-x_i)^T=V_i^0 I,\qquad V_i^0=m_i/\rho_0=\Delta x^2.
```

Displacements use the nearest periodic image. We minimize the change from the native
pair vectors, `Σ ‖A − A_native‖² / w`, using positive edge weights
`w = −(Vᵢ²+Vⱼ²) W′(r)/r` with current `Vᵢ=mᵢ/ρᵢ`. Scale the first-moment constraints
by `1/Δx`. Writing them together as `Q A = b`, the correction is `−W Qᵀφ` with
`Q W Qᵀ φ = Q A_native − b`. Pin one redundant periodic closure equation per component.
This is a geometry solve, not a pressure Poisson solve. Related construction:
[Trask, Bochev & Perego, JCP (2020)](https://doi.org/10.1016/j.jcp.2019.109187).

**Acceptance:** `max_closure` is the maximum over particles and stages of
`‖Σ Aᵢⱼ‖₂/Δx`; `max_moment` is the corresponding maximum of
`‖½Σ Aᵢⱼ(xⱼ−xᵢ)ᵀ/Vᵢ⁰ − I‖_F`. The controlled run evaluates both on its **applied**
faces, including the pinned node. It reuses the potential only while both pass; it
can reuse the previous Cholesky factor for defect corrections, or refactor on the
current geometry. No silent fallback is counted as a pass. `fixed8` instead makes
eight damped block-Jacobi sweeps every `0.005` time units, matching phase one.

Both reconstructions use the arithmetic mean face pressure (minus the shared reference)
and the same faces for the acoustic compression. Pair forces are equal and opposite,
and the pressure work cancels in `Σ mᵢ(|vᵢ|² + (pᵢ−p*)²/c²)/2` for the semi-discrete
acoustic exchange. These properties alone do not ensure accuracy of the coupled flow.
The experiment is restricted to this equal-mass, unit-reference-density periodic fluid.

## Independent checks

`snapshot.jl` transports the initial points with the prescribed Taylor–Green velocity
using RK4 in the time coordinate `τ=(1−exp(−2νk²t))/(2νk²)`, `k=2π`. It compares
the native and tightly reconstructed (`1e-8`) pressure force with the analytical
gradient, using the same manufactured pressure amplitude for all snapshots. The
mode probes use a stationary fluid with `α=0.2` to separate pressure damping
`−Δx² pᵀṗ/(ν_EDAC pᵀp)` from pressure-to-momentum coupling `Δx‖a‖/‖p‖`.
The alternating signs follow initial lattice labels; they are not an eigenmode of
the deformed cloud. The focused tests also check affine reproduction, net force,
acoustic work, frame and pressure-offset invariance, and unchanged native diffusion.
