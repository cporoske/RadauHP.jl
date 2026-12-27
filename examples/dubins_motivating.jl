"""
Darby Section 6.1 Motivating Example 1 (Minimum-Time Circular Loop).
Ref: Darby, C. L., Ph.D. Dissertation, UF, 2011, Section 3.1 & Section 6.1 (Eqs. 6-1 to 6-4).

  Minimize  J = tf
  subject to
    dx/dt = cos(θ),   dy/dt = sin(θ),   dθ/dt = u,   u ∈ [-2, 1]
    x(0) = 0,  y(0) = 0,  θ(0) = -π
    x(tf) = 0, y(tf) = 0, θ(tf) = +π.

Exact solution:
  x*(t) = -sin(t),  y*(t) = -1 + cos(t),  θ*(t) = t - π,  u*(t) = 1,  tf* = 2π ≈ 6.283185307179586.
"""
module DubinsMotivating

using RadauHP

const EXACT_TF = 2.0 * pi

function dae(sol)
    theta = sol.state[:, 3]
    u     = sol.control[:, 1]
    return hcat(cos.(theta), sin.(theta), u)
end

function cost(sol)
    return sol.terminal.time, zeros(size(sol.time))
end

function build()
    limits = [PhaseLimits(
        meshPoints = [-1.0, 1.0],
        nodesPerInterval = [12],
        time_min = [0.0, 1.0], time_max = [0.0, 20.0],
        state_min = [0.0 -5.0 0.0; 0.0 -5.0 0.0; -pi -2*pi pi],
        state_max = [0.0  5.0 0.0; 0.0  5.0 0.0; -pi  2*pi pi],
        control_min = [-1.0], control_max = [1.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 6.0],
        state = [0.0 0.0 -pi; 0.0 -1.0 0.0; 0.0 0.0 pi],
        control = [1.0; 1.0; 1.0;;],
    )]
    return OCPProblem(
        name = "Darby-6.1-Dubins-Loop",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 4, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = DubinsMotivating.build()
    res  = solve(prob)
    println("="^60)
    println("Example : DubinsMotivating (Section 6.1)")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost, "  (Exact 2π = ", DubinsMotivating.EXACT_TF,
            ", err = ", abs(res.cost - DubinsMotivating.EXACT_TF), ")")
    println("="^60)
end
