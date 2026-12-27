# RadauHP.jl

**hp-adaptive Legendre-Gauss-Radau pseudospectral solver for optimal control, in pure Julia.**

[![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2?logo=julia)](https://julialang.org/)
[![JuMP + Ipopt](https://img.shields.io/badge/NLP-JuMP%20%2B%20Ipopt-0284c7)](https://jump.dev/)
[![CI](https://github.com/cporoske/RadauHP.jl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/cporoske/RadauHP.jl/actions/workflows/ci.yml)
[![Coverage Status](https://coveralls.io/repos/github/cporoske/RadauHP.jl/badge.svg?branch=main)](https://coveralls.io/github/cporoske/RadauHP.jl?branch=main)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

RadauHP solves multiple-phase optimal control problems by direct collocation at
LGR points, with automatic hp mesh refinement. The transcription, automatic scaling,
NLP assembly (JuMP), costate recovery and mesh refinement are all implemented here;
Ipopt does the nonlinear programming.

The problem-definition API follows the GPOPS family conventions so that existing
formulations port over directly. The implementation is independent, and the
26 benchmark problems are drawn from the open literature.

## Quick start

```julia
using RadauHP

# Brachistochrone: minimize tf  s.t.  x' = v sin u, y' = -v cos u, v' = g cos u
dae(sol) = hcat(sol.state[:,3] .* sin.(sol.control[:,1]),
                -sol.state[:,3] .* cos.(sol.control[:,1]),
                10.0 .* cos.(sol.control[:,1]))
cost(sol) = (sol.terminal.time, zeros(size(sol.time)))   # Mayer term, no Lagrange term

limits = PhaseLimits(
    time_min = [0.0, 0.0],  time_max = [0.0, 100.0],
    # each state row is [initial; path; terminal] bound
    state_min = [0.0 -50.0 2.0;  0.0 -50.0 -2.0;  0.0 -50.0 -50.0],
    state_max = [0.0  50.0 2.0;  0.0   0.0 -2.0;  0.0  50.0  50.0],
    control_min = [-pi/2], control_max = [pi/2])

guess = PhaseGuess(time = [0.0, 20.0],
                   state = [0.0 0.0 0.0; 2.0 -2.0 6.0],
                   control = zeros(2, 1))

res = solve(OCPProblem(name = "brachistochrone", funcs = (dae = dae, cost = cost),
                       limits = [limits], guess = [guess], autoscale = true))

res.cost          # 0.81646990  (analytic cycloid)
res.solution[1]   # .time .state .control .costate .Hamiltonian
res.multipliers   # per-phase bound and constraint multipliers
res.mesh_history  # one entry per refinement iteration
```

`state_min` / `state_max` are `nstates × 3` — initial, path and terminal bounds. A
two-row `guess` is enough; it is interpolated onto the collocation points.

## Solver configuration

- `solve(...; tol, max_iter)` controls the Ipopt NLP tolerance and iteration limit.
  Mesh accuracy is controlled separately by `prob.mesh.tolerance` (default `1e-6`).
- `max_mesh_iter` and `mesh_refinement` override `prob.mesh.max_refinements` and
  `prob.mesh.refinement` for one solve.
- Without a phase-specific initial mesh, the solver starts with one interval and
  `prob.mesh.initial_nodes_per_interval` nodes (default 5, below the default
  `max_nodes_per_interval=12` so p-refinement is available). `solve(...; initial_nodes = ...)`
  explicitly overrides this default for debugging or parameter studies.
- `hessian = :exact` (default) uses the exact Hessian; `hessian = :limited_memory`
  selects Ipopt's L-BFGS approximation.
- Extra Ipopt options can be passed as a `NamedTuple`, for example
  `solve(prob; ipopt_options = (mu_strategy = "adaptive", max_cpu_time = 60.0))`.
  `tol`, `max_iter`, `print_level`, `sb`, and `hessian_approximation` are reserved
  for the dedicated solver keywords.
- Each `res.mesh_history` entry records `iterations`, `elapsed_ms`, `nlp_time_ms`,
  `num_variables`, `num_constraints`, and `raw_status` for that mesh.

## PMP sign convention

Costates and Hamiltonians follow the standard minimization convention

```math
H(t,x,u,\lambda)=L(t,x,u)+\lambda^{\mathsf T}f(t,x,u),\qquad \dot x=f(t,x,u).
```

`res.solution[i].costate` is this multiplier $\lambda$, evaluated at the returned
nodes. At the LGR nodes it is recovered from the NLP defect multipliers as
$\lambda_j=\mu_j/w_j$, and at the terminal node as
$\lambda_{N+1}=D_{:,N+1}^{\mathsf T}\mu$. `res.solution[i].Hamiltonian` is the
corresponding $H=L+\lambda^{\mathsf T}f$; Mayer terms enter the boundary and
free-final-time transversality conditions rather than the running value of $H$.

## Constraint multipliers

`res.multipliers` (also available as `res.nlp.multipliers`) contains the remaining
NLP multipliers in physical variable units. Lower and upper multipliers are
nonnegative and are reported separately:

| Field | Per-phase shape | Meaning |
|---|---|---|
| `state.lower`, `state.upper` | `(n+1) × nstates` | state variable bounds, including initial and terminal bounds |
| `control.lower`, `control.upper` | `n × ncontrols` | LGR control bounds; the extrapolated terminal control is not an NLP variable |
| `path.lower`, `path.upper` | `n × npaths` | lower/upper path constraints |
| `time.lower`, `time.upper` | `2` | `t0` and `tf` bounds |
| `parameter.lower`, `parameter.upper` | `nparameters` | static parameter bounds |
| `event.lower`, `event.upper` | `nevents` | initial/terminal event constraints |
| `duration.lower`, `duration.upper` | scalar | phase duration constraints (`0` when no such constraint exists) |
| `linkage.time` | one scalar per linkage pair | signed equality multiplier for the phase time link |
| `linkage.lower`, `linkage.upper` | vectors, one per linkage pair | link-function constraint bounds |

For a bounded quantity $g$ with $g_{\min}\le g\le g_{\max}$, let
$p_{\mathrm{lower}}, p_{\mathrm{upper}}\ge 0$ be the exported multipliers. They
enter stationarity with negative sign on the lower active constraint and positive
sign on the upper active constraint; the signed net multiplier is
$p_{\mathrm{upper}}-p_{\mathrm{lower}}$ and the unnormalised JuMP dual is
$p_{\mathrm{lower}}-p_{\mathrm{upper}}$. If $g_{\min}=g_{\max}$, the split
between the two nonnegative multipliers is not unique; the signed net is the
meaningful quantity. For equalities, `event.lower - event.upper` and
`linkage.lower - linkage.upper` are therefore signed multipliers. The defect
multipliers remain available as `res.nlp.mult_g`; state costates remain in
`res.solution[i].costate`.

## Features

- **Multiple phases** with state/time linkages, path and event constraints, static
  parameters, integral constraints.
- **Automatic scaling** of variables and constraint rows from bounds and from the
  guess-trajectory Jacobian norm (needed for badly scaled DAEs).
- **CommonSolve integration**: `solve` extends `CommonSolve.solve`, so RadauHP can be
  loaded alongside other optimal-control solvers without an ambiguous `solve`.
- **Costate recovery** via the transformed adjoint system; the Hamiltonian is
  available at every node for optimality checks.
- **Structured KKT multipliers** for state, control, path, time, parameter,
  event, duration, and linkage constraints via `res.multipliers`.
- **Seven interchangeable mesh-refinement strategies**, selected by
  `MeshOptions(refinement = ...)`, all sharing one error estimator. Default is
  `:hp_curvature_uniform` (Darby 2011). `:hp_legendre_decay_uniform`
  (Liu–Hager–Rao 2018) also shrinks the mesh by degree reduction and interval merging.
- **26 benchmark problems** under `examples/`, from textbook (brachistochrone,
  Bryson–Denham) to 4-stage launch ascent and 3-D re-entry with heating limits.

## Mesh refinement

| Strategy | Smoothness test | h-refinement | Mesh reduction |
|---|---|---|---|
| `:hp_curvature_uniform` (default) | κ_max / κ̄ < ρ on max-error state | uniform split | — |
| `:hp_curvature_cdf` | same, curvature-density CDF breakpoints | CDF of κ^(1/3) | — |
| `:hp_curvature_cdf_multistate` | curvature over **all** states | CDF on sharpest state | — |
| `:hp_error_peaks` | error-to-mean ratio β < ρ | split at error peaks | — |
| `:p_then_h_log` | try p first | split when predicted order exceeds N_max | — |
| `:hp_legendre_decay_uniform` | Legendre coefficient decay rate σ > σ̄ | uniform | degree ↓, merge |
| `:hp_legendre_decay_cdf` | same | CDF on sharpest state | degree ↓, merge |

The full comparison on 14 problems is in [`docs/mesh_methods.md`](docs/mesh_methods.md).

## Results

Under a uniform mesh tolerance of `1e-8`, 16 examples converge to tolerance, 7 reach
practical accuracy (≤ 1e-7) within the iteration budget, and 3 are flagged:
`catalystMixing` (a singular arc), `infHorizon` (an error-estimate singularity under
the infinite-horizon map, which reports `failed` although its objective is exact),
and `leeBioreactor` (a warning at `1.4e-7`). The singular-arc and estimator-singular
cases are analysed in
[`docs/examples_report.md`](docs/examples_report.md). Timings are in
[`docs/benchmarks.md`](docs/benchmarks.md).

## Installation

```julia
using Pkg
Pkg.add("RadauHP")
```

RadauHP is registered in Julia's General registry.

Requires Julia 1.10+. Ipopt's shared library is fetched by `Ipopt.jl`.

## Repository layout

```
src/
  lgr.jl                LGR nodes, differentiation / integration matrices
  problem.jl            OCPProblem, PhaseLimits, PhaseGuess, MeshOptions
  transcription/        sizes, bounds, guess interpolation, JuMP + Ipopt NLP
  refine.jl             error estimator and the seven mesh strategies
  solver.jl             outer refinement loop, warm start, costate recovery
examples/               26 benchmark problems, each runnable on its own
test/runtests.jl        86 assertions over all examples
bench/                  scripts that regenerate docs/benchmarks.md, examples_report.md, mesh_methods.md
docs/                   generated reports: examples_report.md, benchmarks.md, mesh_methods.md
```

## Regenerating the reports

```bash
julia --project=. bench/generate_reports.jl      # examples_report.md, benchmarks.md
julia --project=. bench/compare_mesh_methods.jl  # mesh_methods.md
```

## References

- Benson, Huntington, Thorvaldsen & Rao (2006). *JGCD* 29(6).
- Garg, Patterson, Hager, Rao, Benson & Huntington (2010). *Automatica* 46(11).
- Darby, Hager & Rao (2011). *Optim. Control Appl. Methods* 32(4).
- Patterson, Hager & Rao (2015). *Optim. Control Appl. Methods* 36(4).
- Liu, Hager & Rao (2018). *IEEE TCST* 26(4).

Benchmark problems are from Betts (2009), Bryson & Ho (1975), Ledzewicz & Schättler
(2008), Jung, Lenhart & Feng (2002) and others; each `examples/*.jl` cites its source.

## AI contribution disclosure

Portions of the source code, examples, tests, benchmarks, and documentation were developed with generative AI assistance. The maintainer has reviewed the project and takes responsibility for its contents.

## License

MIT — see [LICENSE](LICENSE).
