"""
Orbit-Raising Minimum Time Problem (GPOPS example `orbitRaisingMinTime`).
"""
module OrbitRaisingMinTime

using RadauHP

const m0   = 1.0
const mdot = 0.0749
const mu   = 1.0
const T    = 0.1405

function dae(sol)
    t = sol.time
    x = sol.state
    u = sol.control
    r      = x[:, 1]
    vr     = x[:, 2]
    vtheta = x[:, 3]
    m      = x[:, 4]
    u1     = u[:, 1]
    u2     = u[:, 2]

    rdot      = vr
    vrdot     = (vtheta .^ 2) ./ r .- mu ./ (r .^ 2) .+ T ./ m .* u1
    vthetadot = -vr .* vtheta ./ r .+ T ./ m .* u2
    mdot_vec  = fill(-mdot, length(t))
    path      = u1 .^ 2 .+ u2 .^ 2
    return hcat(rdot, vrdot, vthetadot, mdot_vec, path)
end

function cost(sol)
    return sol.terminal.time, zeros(size(sol.time))
end

function build()
    r0 = 1.0; rf = 1.5; u0 = 0.0; uf = 0.0; v0 = 1.0; vf = 0.816496581
    limits = [PhaseLimits(
        time_min = [0.0, 0.5], time_max = [0.0, 10.0],
        state_min = [
            r0  1.0  rf;
            u0 -0.1  uf;
            v0  0.5  vf;
            m0  0.5  0.5
        ],
        state_max = [
            r0  2.0  rf;
            u0  0.5  uf;
            v0  1.1  vf;
            m0  1.05 1.05
        ],
        control_min = [-1.0, -1.0], control_max = [1.0, 1.0],
        path_min = [1.0], path_max = [1.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 5.0],
        state = [r0 u0 v0 m0; rf uf vf 0.65],
        control = [0.0 1.0; 0.0 1.0],
    )]
    return OCPProblem(
        name = "Orbit-Raising-Min-Time-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 8, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/orbit_raising_min_time.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = OrbitRaisingMinTime.build()
    res = solve(prob)
    println("="^60)
    println("Example : OrbitRaisingMinTime")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
