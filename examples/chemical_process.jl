"""
Chemical Process Problem (GPOPS example `chemicalProcess`).
Ref: Kokotovic, Khalil, O'Reilly, Singular Perturbation Methods in Control, SIAM 1999.
"""
module ChemicalProcess

using RadauHP

function dae(sol)
    x = sol.state[:, 1]
    z = sol.state[:, 2]
    u = sol.control[:, 1]
    xdot = x .* z
    zdot = (-z .+ u) .* 10.0
    return hcat(xdot, zdot)
end

function cost(sol)
    x = sol.state[:, 1]
    z = sol.state[:, 2]
    u = sol.control[:, 1]
    return 0.0, x .^ 4 .+ 0.5 .* z .^ 2 .+ 0.5 .* u .^ 2
end

function build()
    x0 = 1.0 / sqrt(2.0); xf = 0.5; z0 = 0.0; zf = 0.0
    limits = [PhaseLimits(
        time_min = [0.0, 1.0], time_max = [0.0, 1.0],
        state_min = [x0 -3.0 xf; z0 -3.0 zf],
        state_max = [x0  3.0 xf; z0  3.0 zf],
        control_min = [-3.0], control_max = [3.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 1.0],
        state = [x0 z0; x0 z0],
        control = [3.0; 3.0;;],
    )]
    return OCPProblem(
        name = "Chemical-Process-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 10, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/chemical_process.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = ChemicalProcess.build()
    res = solve(prob)
    println("="^60)
    println("Example : ChemicalProcess")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
