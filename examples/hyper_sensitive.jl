"""
Hypersensitive Optimal Control Problem (GPOPS example `hyperSensitive`).
Ref: Rao & Mease, Optimal Control Applications and Methods, Vol. 21, 2000, pp. 1-19.
"""
module HyperSensitive

using RadauHP

function dae(sol)
    x = sol.state[:, 1]
    u = sol.control[:, 1]
    return reshape(-x .^ 3 .+ u, :, 1)
end

function cost(sol)
    x = sol.state[:, 1]
    u = sol.control[:, 1]
    return 0.0, 0.5 .* (x .^ 2 .+ u .^ 2)
end

function build(; tf::Float64=5000.0)
    # Use multi-interval initial mesh clustered near boundary layers [-1, -0.95, 0.95, 1]
    limits = [PhaseLimits(
        meshPoints = [-1.0, -0.98, -0.8, 0.8, 0.98, 1.0],
        nodesPerInterval = [8, 6, 6, 6, 8],
        time_min = [0.0, tf], time_max = [0.0, tf],
        state_min = [1.5 -10.0 1.0],
        state_max = [1.5  10.0 1.0],
        control_min = [-10.0], control_max = [10.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, tf],
        state = [1.5; 1.0;;],
        control = [-1.0; 1.0;;],
    )]
    return OCPProblem(
        name = "HyperSensitive-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 6, min_nodes_per_interval = 4, max_nodes_per_interval = 10),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/hyper_sensitive.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = HyperSensitive.build()
    res = solve(prob)
    println("="^60)
    println("Example : HyperSensitive")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
