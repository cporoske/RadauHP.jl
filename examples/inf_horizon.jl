"""
Infinite-Horizon Optimal Control Problem (GPOPS example `infHorizon`).
Ref: Garg, Patterson, Hager, Rao, Automatica, Vol. 47, No. 4, 2011, pp. 829-837.

Exact solution:
  t = (1 + tau) / (1 - tau),  x(t) = log(2)*exp(-sqrt(2)*t),
  y(t) = exp(x(t)),           u(t) = -(1 + sqrt(2))*x(t),
  J* = 0.5 * (1 + sqrt(2)) * (log(2))^2 ≈ 0.5800253654.
"""
module InfHorizon

using RadauHP

const EXACT_COST = 0.5 * (1.0 + sqrt(2.0)) * (log(2.0))^2

function dae(sol)
    tau = sol.time
    y = sol.state[:, 1]
    u = sol.control[:, 1]
    dt_dtau = 2.0 ./ (1.0 .- tau) .^ 2
    ydot = y .* log.(y) .+ y .* u
    return reshape(dt_dtau .* ydot, :, 1)
end

function cost(sol)
    tau = sol.time
    y = sol.state[:, 1]
    u = sol.control[:, 1]
    dt_dtau = 2.0 ./ (1.0 .- tau) .^ 2
    return 0.0, 0.5 .* dt_dtau .* (log.(y) .^ 2 .+ u .^ 2)
end

function build()
    y0 = 2.0
    limits = [PhaseLimits(
        meshPoints = [-1.0, 1.0],
        nodesPerInterval = [10],
        time_min = [-1.0, 1.0], time_max = [-1.0, 1.0],
        state_min = [y0 1.0 1.0],
        state_max = [y0 10.0 10.0],
        control_min = [-100.0], control_max = [100.0],
    )]
    guess = [PhaseGuess(
        time = [-1.0, 1.0],
        state = [y0; 1.0;;],
        control = [0.0; 0.0;;],
    )]
    return OCPProblem(
        name = "Infinite-Horizon-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 6, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/inf_horizon.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = InfHorizon.build()
    res = solve(prob)
    println("="^60)
    println("Example : InfHorizon")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
