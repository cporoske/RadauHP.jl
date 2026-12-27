"""
Linear Tangent Steering Problem (GPOPS example `linearTangentSteering`).
"""
module LinearTangentSteering

using RadauHP

const a = 100.0

function dae(sol)
    x = sol.state
    u = sol.control
    x1dot = x[:, 3]
    x2dot = x[:, 4]
    x3dot = a .* u[:, 1]
    x4dot = a .* u[:, 2]
    path  = u[:, 1] .^ 2 .+ u[:, 2] .^ 2
    return hcat(x1dot, x2dot, x3dot, x4dot, path)
end

function cost(sol)
    return sol.terminal.time, zeros(size(sol.time))
end

function build()
    limits = [PhaseLimits(
        time_min = [0.0, 0.05], time_max = [0.0, 100.0],
        state_min = [0.0 -100.0 -100.0; 0.0 -100.0 5.0; 0.0 -100.0 45.0; 0.0 -100.0 0.0],
        state_max = [0.0  100.0  100.0; 0.0  100.0 5.0; 0.0  100.0 45.0; 0.0  100.0 0.0],
        control_min = [-10.0, -10.0], control_max = [10.0, 10.0],
        path_min = [1.0], path_max = [1.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 2.0],
        state = [0.0 0.0 0.0 0.0; 10.0 5.0 45.0 0.0],
        control = [0.8 0.6; 0.8 -0.6],
    )]
    return OCPProblem(
        name = "Linear-Tangent-Steering-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 10, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/linear_tangent_steering.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = LinearTangentSteering.build()
    res = solve(prob)
    println("="^60)
    println("Example : LinearTangentSteering")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
