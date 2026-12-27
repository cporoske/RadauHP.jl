"""
    RadauHP

hp-adaptive Legendre-Gauss-Radau (LGR) pseudospectral solver for multiple-phase
optimal control problems, in pure Julia on top of JuMP + Ipopt.

Features
- Multiple-phase transcription with state/time linkages, path and event constraints,
  static parameters, and automatic scaling.
- Costate (covector) recovery and Hamiltonian evaluation via the transformed adjoint system.
- Seven interchangeable mesh-refinement strategies (Darby 2011, Patterson 2015, Liu 2018,
  and hybrids), selected with `MeshOptions(refinement = ...)`.
- 26 benchmark problems under `examples/`.

Quick start
```julia
using RadauHP
prob = OCPProblem(name = "my-ocp", funcs = (dae = my_dae, cost = my_cost),
                  limits = limits, guess = guess)
res = solve(prob)
```

The problem-definition API (`OCPProblem`, `PhaseLimits`, `PhaseGuess`) follows the
conventions of the GPOPS family so that existing formulations port over directly;
the implementation is independent and the example set is drawn from the open literature.
"""
module RadauHP

include("lgr.jl")
include("problem.jl")
include("transcription/sizes.jl")
include("transcription/bounds.jl")
include("transcription/guess.jl")
include("transcription/nlp.jl")
include("refine.jl")
include("solver.jl")

using .LGR
using .Problem: OCPProblem, PhaseLimits, PhaseGuess, MeshOptions, default_mesh,
                ocp_ifelse_lt, ocp_ifelse_ge
using .Sizes: get_sizes, PhaseSizes
using .Bounds: get_bounds, NLPBounds
using .Guess: get_guess
using .NLP: solve_nlp, NLPResult
using .Refine: refine_mesh, solution_error
using .Solver: solve, SolveResult

export OCPProblem, PhaseLimits, PhaseGuess, MeshOptions, default_mesh
export ocp_ifelse_lt, ocp_ifelse_ge
export solve, SolveResult

end # module
