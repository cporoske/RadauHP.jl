"""
Free-Flying Space Robot Multi-Thruster Bang-Bang Optimal Control Problem.
Ref: Sakawa, Y., "Trajectory Planning of a Free-Flying Robot by Using the Optimal Control,"
     Optimal Control Applications and Methods, Vol. 20, 1999, pp. 235-248;
     Betts, J. T., Practical Methods for Optimal Control Using Nonlinear Programming, SIAM 2001;
     Patterson, Hager & Rao, OCAM, 2015 (ph-mesh benchmark);
     Liu, Hager & Rao, IEEE TCST, 2018 (Legendre decay rate benchmark).

6 states (planar position x₁, x₂, orientation θ, velocity v₁, v₂, angular rate ω),
4 non-negative thruster controls u₁, u₂, u₃, u₄ ∈ [0, 1] with 2 linear path constraints:
  u₁(t) + u₂(t) <= 1,    u₃(t) + u₄(t) <= 1.
Minimize total fuel:
  J = ∫₀¹² (u₁ + u₂ + u₃ + u₄) dt,     (Benchmark optimum J* ≈ 7.9102).
"""
module FreeFlyingRobot

using RadauHP

const alpha_arm = 0.2
const beta_arm  = 0.2
const tf_fixed  = 12.0

function dae(sol)
    s = sol.state
    u = sol.control
    theta = s[:, 3]
    v1    = s[:, 4]
    v2    = s[:, 5]
    omega = s[:, 6]

    u1 = u[:, 1]; u2 = u[:, 2]; u3 = u[:, 3]; u4 = u[:, 4]
    T1 = u1 .- u2
    T2 = u3 .- u4
    Tsum = T1 .+ T2

    x1dot    = v1
    x2dot    = v2
    thetadot = omega
    v1dot    = Tsum .* cos.(theta)
    v2dot    = Tsum .* sin.(theta)
    omegadot = alpha_arm .* T1 .- beta_arm .* T2

    path1 = u1 .+ u2
    path2 = u3 .+ u4
    return hcat(x1dot, x2dot, thetadot, v1dot, v2dot, omegadot, path1, path2)
end

function cost(sol)
    u = sol.control
    return 0.0, u[:, 1] .+ u[:, 2] .+ u[:, 3] .+ u[:, 4]
end

function build()
    x0 = [-10.0, -10.0, pi / 2.0, 0.0, 0.0, 0.0]
    xf = [  0.0,   0.0, 0.0,      0.0, 0.0, 0.0]
    smin = hcat(x0, fill(-20.0, 6), xf)
    smax = hcat(x0, fill( 20.0, 6), xf)

    limits = [PhaseLimits(
        meshPoints = [-1.0, 1.0],
        nodesPerInterval = [16],
        time_min = [0.0, tf_fixed], time_max = [0.0, tf_fixed],
        state_min = smin, state_max = smax,
        control_min = [0.0, 0.0, 0.0, 0.0],
        control_max = [1.0, 1.0, 1.0, 1.0],
        path_min = [0.0, 0.0], path_max = [1.0, 1.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, tf_fixed],
        state = vcat(x0', xf'),
        control = fill(0.2, 2, 4),
    )]
    return OCPProblem(
        name = "Free-Flying-Robot",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 4, min_nodes_per_interval = 4, max_nodes_per_interval = 10),
    )
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = FreeFlyingRobot.build()
    res  = solve(prob)
    println("="^60)
    println("Example : FreeFlyingRobot (Patterson-Rao 2015 / Liu-Rao 2018 Benchmark)")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost, "  (Literature ref J* ≈ 7.9102)")
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("="^60)
end
