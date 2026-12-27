"""
Bryson-Denham state-constrained problem (GPOPS example, AIAA J. 1963).

  Minimize x₃(tf) = ∫₀¹ ½ u(t)² dt     (tf = 1 fixed)
  subject to
    dx₁/dt = x₂,   dx₂/dt = u,   dx₃/dt = ½ u²
    x₁(0)=0, x₂(0)=1, x₃(0)=0;   x₁(1)=0, x₂(1)=-1, x₃(1) free
    0 <= x₁(t) <= l = 1/9.

Analytic optimum for l = 1/9 <= 1/6 (active state boundary arc on [3l, 1-3l]):
  J* = 4 / (9 * l) = 4.0.
"""
module BrysonDenham

using RadauHP

const L_MAX = 1.0 / 9.0
const ANALYTIC_COST = 4.0 / (9.0 * L_MAX)   # = 4.0

function dae(sol)
    x2 = sol.state[:, 2]
    u = sol.control[:, 1]
    return hcat(x2, u, 0.5 .* u .^ 2)
end

function cost(sol)
    return sol.terminal.state[3], zeros(size(sol.time))
end

function build()
    limits = [PhaseLimits(
        time_min=[0.0, 1.0], time_max=[0.0, 1.0],
        state_min=[0.0   0.0 0.0;  1.0 -10.0 -1.0; 0.0 -10.0 -10.0],
        state_max=[0.0 L_MAX 0.0;  1.0  10.0 -1.0; 0.0  10.0  10.0],
        control_min=[-10.0], control_max=[10.0],
    )]
    guess = [PhaseGuess(
        time=[0.0, 1.0],
        state=[0.0 1.0 0.0; 0.0 -1.0 4.0],
        control=[-6.0; 6.0;;],
    )]
    return OCPProblem(
        name="Bryson-Denham",
        funcs=(dae=dae, cost=cost),
        limits=limits,
        guess=guess,
        mesh=MeshOptions(tolerance=1e-4, max_refinements=8, min_nodes_per_interval=4, max_nodes_per_interval=10),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/bryson_denham.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = BrysonDenham.build()
    res = solve(prob)
    println("="^60)
    println("Example : BrysonDenham")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
