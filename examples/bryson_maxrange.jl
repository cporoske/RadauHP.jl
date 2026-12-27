"""
Bryson Maximum-Range Problem (GPOPS example `brysonMaxrange`).
Ref: Bryson & Ho, Applied Optimal Control, 1975.
"""
module BrysonMaxrange

using RadauHP

const g0 = 1.0

function dae(sol)
    x = sol.state
    u = sol.control
    xdot = x[:, 3] .* u[:, 1]
    ydot = x[:, 3] .* u[:, 2]
    vdot = (g0 / 2.0) .- g0 .* u[:, 2]
    path = u[:, 1] .^ 2 .+ u[:, 2] .^ 2
    return hcat(xdot, ydot, vdot, path)
end

function cost(sol)
    return -sol.terminal.state[1], zeros(size(sol.time))
end

function build()
    x0 = 0.0; y0 = 0.0; v0 = 0.0; yf = 0.1
    xmin = -10.0; xmax = 10.0; ymin = -10.0; ymax = 10.0; vmin = -100.0; vmax = 100.0
    limits = [PhaseLimits(
        meshPoints = [-1.0, 1.0],
        nodesPerInterval = [10],
        time_min = [0.0, 2.0], time_max = [0.0, 2.0],
        state_min = [x0 xmin xmin; y0 ymin yf; v0 vmin vmin],
        state_max = [x0 xmax xmax; y0 ymax yf; v0 vmax vmax],
        control_min = [-10.0, -10.0], control_max = [10.0, 10.0],
        path_min = [1.0], path_max = [1.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 2.0],
        state = [x0 y0 v0; x0 yf v0],
        control = [1.0 0.0; 1.0 0.0],
    )]
    return OCPProblem(
        name = "Bryson-Maxrange",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 10, min_nodes_per_interval = 4, max_nodes_per_interval = 10),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/bryson_maxrange.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = BrysonMaxrange.build()
    res = solve(prob)
    println("="^60)
    println("Example : BrysonMaxrange")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
