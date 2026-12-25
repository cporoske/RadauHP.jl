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
res.mesh_history  # one entry per refinement iteration
```

`state_min` / `state_max` are `nstates × 3` — initial, path and terminal bounds. A
two-row `guess` is enough; it is interpolated onto the collocation points.

## PMP sign convention

Costates and Hamiltonians follow the standard minimization convention

```math
H(t,x,u,\lambda)=L(t,x,u)+\lambda^{\mathsf T}f(t,x,u),\qquad \dot x=f(t,x,u).
```

`res.solution[i].costate` is this multiplier \(\lambda\), evaluated at the returned
nodes. At the LGR nodes it is recovered from the NLP defect multipliers as
\(\lambda_j=\mu_j/w_j\), and at the terminal node as
\(\lambda_{N+1}=D_{:,N+1}^{\mathsf T}\mu\). `res.solution[i].Hamiltonian` is the
corresponding \(H=L+\lambda^{\mathsf T}f\); Mayer terms enter the boundary and
free-final-time transversality conditions rather than the running value of \(H\).

## Features

- **Multiple phases** with state/time linkages, path and event constraints, static
  parameters, integral constraints.
- **Automatic scaling** of variables and constraint rows from bounds and from the
  guess-trajectory Jacobian norm (needed for badly scaled DAEs).
- **CommonSolve integration**: `solve` extends `CommonSolve.solve`, so RadauHP can be
  loaded alongside other optimal-control solvers without an ambiguous `solve`.
- **Costate recovery** via the transformed adjoint system; the Hamiltonian is
  available at every node for optimality checks.
- **Seven interchangeable mesh-refinement strategies**, selected by
  `MeshOptions(method = ...)`, all sharing one error estimator. Default is
  `:hp_curvature` (Darby 2011). `:hp_legendre_decay` (Liu–Hager–Rao 2018) also
  shrinks the mesh by degree reduction and interval merging.
- **26 benchmark problems** under `examples/`, from textbook (brachistochrone,
  Bryson–Denham) to 4-stage launch ascent and 3-D re-entry with heating limits.

## Mesh refinement

| Method | Smoothness test | h-refinement | Mesh reduction |
|---|---|---|---|
| `:hp_curvature` (default) | κ_max / κ̄ < ρ on max-error state | uniform split | — |
| `:hp_darby2_cdf` | same, curvature-density CDF breakpoints | CDF of κ^(1/3) | — |
| `:hp_darby2_cdf_maxcurv` | curvature over **all** states | CDF on sharpest state | — |
| `:hp_residual_peak` | residual-to-mean ratio β < ρ | split at residual peaks | — |
| `:ph_log` | try p first | split when predicted order exceeds N_max | — |
| `:hp_legendre_decay` | Legendre coefficient decay rate σ > σ̄ | uniform | degree ↓, merge |
| `:hp_legendre_curvature` | same | CDF on sharpest state | degree ↓, merge |

The full comparison on 14 problems is in [`docs/mesh_methods.md`](docs/mesh_methods.md).

## Results

All 26 examples reach `optimal`. Under a uniform mesh tolerance of `1e-8`, 16 converge
to tolerance, 7 reach practical accuracy (≤ 1e-7) within the iteration budget, and 2
are flagged for reasons that are properties of the problem class rather than the
solver — a singular arc (`catalystMixing`) and an error-estimate singularity under the
infinite-horizon map (`infHorizon`). Both are analysed in
[`docs/examples_report.md`](docs/examples_report.md). Timings are in
[`docs/benchmarks.md`](docs/benchmarks.md).

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/cporoske/RadauHP.jl.git")
```

After RadauHP is registered in Julia's General registry, this becomes `Pkg.add("RadauHP")`.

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
