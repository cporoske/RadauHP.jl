"""
Lee-Ramirez Bioreactor Problem (GPOPS example `leeBioreactor`).
9 states, 2 controls, fixed terminal time tf = 10.
"""
module LeeBioreactor

using RadauHP

function dae(sol)
    s = sol.state
    u = sol.control
    x1 = s[:, 1]; x2 = s[:, 2]; x3 = s[:, 3]; x4 = s[:, 4]
    x5 = s[:, 5]; x6 = s[:, 6]; x7 = s[:, 7]
    u1 = s[:, 8]; u2 = s[:, 9]

    c1 = 100.0; c2 = 0.51; c3 = 4.0
    t1 = 14.35 .+ x3 .+ (x3 .^ 2 ./ 111.5)
    t2 = 0.22 .+ x5

    g1 = x3 ./ t1 .* (x6 .+ x7 .* (0.22 ./ t2))
    g2 = 0.233 .* x3 ./ t1 .* ((0.0005 .+ x5) ./ (0.022 .+ x5))
    g3 = 0.09 .* x5 ./ (0.034 .+ x5)

    x1dot = u1 .+ u2
    x2dot = g1 .* x2 .- (u1 .+ u2) .* x2 ./ x1
    x3dot = u1 ./ x1 .* c1 .- (u1 .+ u2) .* x3 ./ x1 .- g1 .* x2 ./ c2
    x4dot = g2 .* x2 .- (u1 .+ u2) .* x4 ./ x1
    x5dot = u2 .* c3 ./ x1 .- (u1 .+ u2) .* x5 ./ x1
    x6dot = -g3 .* x6
    x7dot = g3 .* (1.0 .- x7)
    x8dot = u[:, 1]
    x9dot = u[:, 2]
    return hcat(x1dot, x2dot, x3dot, x4dot, x5dot, x6dot, x7dot, x8dot, x9dot)
end

function cost(sol)
    sf = sol.terminal.state
    u1dot = sol.control[:, 1]
    u2dot = sol.control[:, 2]
    f = 0.1 / length(sol.time)
    Mayer = -(sf[4] * sf[1])
    Lagrange = f .* (u1dot .^ 2 .+ u2dot .^ 2)
    return Mayer, Lagrange
end

function build()
    state_min = [
        1.0 0.1 0.1;
        0.1 0.0 0.0;
        40.0 0.0 0.0;
        0.0 0.0 0.0;
        0.0 0.0 0.0;
        1.0 0.0 0.0;
        0.0 0.0 0.0;
        0.0 0.0 0.0;
        0.0 0.0 0.0
    ]
    state_max = [
        1.0 8.0 8.0;
        0.1 8.0 8.0;
        40.0 45.0 45.0;
        0.0 8.0 8.0;
        0.0 8.0 8.0;
        1.0 8.0 8.0;
        0.0 8.0 8.0;
        1.0 1.0 1.0;
        1.0 1.0 1.0
    ]
    limits = [PhaseLimits(
        time_min = [0.0, 10.0], time_max = [0.0, 10.0],
        state_min = state_min, state_max = state_max,
        control_min = [-10.0, -10.0], control_max = [10.0, 10.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 10.0],
        state = [1.0 0.1 40.0 0.0 0.0 1.0 0.0 0.0 0.0;
                 4.0 7.0 40.0 1.0 1.0 1.0 0.0 1.0 1.0],
        control = [0.0 0.0; 0.0 0.0],
    )]
    return OCPProblem(
        name = "Lee-Ramirez-Bioreactor-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 8, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/lee_bioreactor.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = LeeBioreactor.build()
    res = solve(prob)
    println("="^60)
    println("Example : LeeBioreactor")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
