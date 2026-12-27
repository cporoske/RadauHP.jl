"""
Catalyst Mixing Problem (GPOPS example `catalystMixing`).
"""
module CatalystMixing

using RadauHP

function dae(sol)
    x1 = sol.state[:, 1]
    x2 = sol.state[:, 2]
    u  = sol.control[:, 1]
    x1dot = u .* (10.0 .* x2 .- x1)
    x2dot = u .* (x1 .- 10.0 .* x2) .- (1.0 .- u) .* x2
    return hcat(x1dot, x2dot)
end

function cost(sol)
    return -1.0 + sol.terminal.state[1] + sol.terminal.state[2], zeros(size(sol.time))
end

function build()
    limits = [PhaseLimits(
        time_min = [0.0, 1.0], time_max = [0.0, 1.0],
        state_min = [1.0 0.9 0.80; 0.0 0.0 0.0],
        state_max = [1.0 1.0 0.95; 0.0 0.1 0.1],
        control_min = [0.0], control_max = [1.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 1.0],
        state = [1.0 0.0; 1.0 0.0],
        control = [1.0; 1.0;;],
    )]
    return OCPProblem(
        name = "Catalyst-Mixing-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 10, min_nodes_per_interval = 4, max_nodes_per_interval = 10),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/catalyst_mixing.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = CatalystMixing.build()
    res = solve(prob)
    println("="^60)
    println("Example : CatalystMixing")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
