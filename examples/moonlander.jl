"""
Moon Lander problem (GPOPS example, fuel-optimal bang-bang soft landing).

  Minimize ∫₀ᵗᶠ u(t) dt
  subject to
    dh/dt = v
    dv/dt = -g + u,     g = 1.6,   u ∈ [0, 3]
    h(0) = 10, v(0) = -2,   h(tf) = 0, v(tf) = 0,   tf free.

Closed-form bang-bang optimum (u=0 on [0, t_s], u=3 on [t_s, tf]):
  v_s = v0 - g*t_s,   h_s = h0 + v0*t_s - 0.5*g*t_s^2,
  v_s^2 = 2*(u_max - g)*h_s   =>   J* = u_max * (-v_s)/(u_max - g).
"""
module MoonLander

using RadauHP

const g = 1.6

function dae(sol)
    v = sol.state[:, 2]
    u = sol.control[:, 1]
    return hcat(v, -g .+ u)
end

function cost(sol)
    return 0.0, sol.control[:, 1]
end

function analytic_optimum()
    h0 = 10.0; v0 = -2.0; umax = 3.0; a = umax - g
    # (v0 - g*ts)^2 = 2*a*(h0 + v0*ts - 0.5*g*ts^2)
    # (g^2 + a*g)*ts^2 - 2*v0*(g + a)*ts + (v0^2 - 2*a*h0) = 0
    A = g * (g + a)
    B = -2 * v0 * (g + a)
    C = v0^2 - 2 * a * h0
    ts = (-B + sqrt(B^2 - 4*A*C)) / (2*A)
    vs = v0 - g * ts
    tf = ts + (-vs) / a
    J = umax * (tf - ts)
    return (J=J, ts=ts, tf=tf, vs=vs)
end

function build()
    limits = [PhaseLimits(
        time_min=[0.0, 0.1], time_max=[0.0, 100.0],
        state_min=[10.0 -20.0 0.0; -2.0 -20.0 0.0],
        state_max=[10.0  20.0 0.0; -2.0  20.0 0.0],
        control_min=[0.0], control_max=[3.0],
    )]
    guess = [PhaseGuess(
        time=[0.0, 4.0],
        state=[10.0 -2.0; 0.0 0.0],
        control=[1.5; 1.5;;],
    )]
    return OCPProblem(
        name="Moon-Lander",
        funcs=(dae=dae, cost=cost),
        limits=limits,
        guess=guess,
        mesh=MeshOptions(tolerance=1e-4, max_refinements=8, min_nodes_per_interval=4, max_nodes_per_interval=10),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/moonlander.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = MoonLander.build()
    res = solve(prob)
    println("="^60)
    println("Example : MoonLander")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
