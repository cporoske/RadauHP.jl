"""
Brachistochrone problem (GPOPS example).

  Minimize t_f
  subject to
    dx/dt =  v*sin(u)
    dy/dt = -v*cos(u)
    dv/dt =  g*cos(u)
  and boundary conditions
    x(0)=0, y(0)=0, v(0)=0
    x(tf)=2, y(tf)=-2, v(tf)=FREE
  with g = 10.

Analytic optimal t_f = 0.8164698961603185 (cycloid).
"""
module Brachistochrone

using RadauHP

const g = 10.0

function dae(sol)
    v = sol.state[:, 3]
    u = sol.control[:, 1]
    xdot = v .* sin.(u)
    ydot = -v .* cos.(u)
    vdot = g .* cos.(u)
    return hcat(xdot, ydot, vdot)
end

function cost(sol)
    Mayer = sol.terminal.time
    Lagrange = zeros(size(sol.time))
    return Mayer, Lagrange
end

function build()
    # v terminal is FREE: state col3 for v = [-50, 50]
    limits = [PhaseLimits(
        time_min=[0.0, 0.0], time_max=[0.0, 100.0],
        state_min=[0.0 -50.0 2.0; 0.0 -50.0 -2.0; 0.0 -50.0 -50.0],
        state_max=[0.0  50.0 2.0; 0.0   0.0 -2.0; 0.0  50.0  50.0],
        control_min=[-pi/2], control_max=[pi/2],
    )]
    guess = [PhaseGuess(
        time=[0.0, 20.0],
        state=[0.0 0.0 0.0; 2.0 -2.0 6.0],
        control=zeros(2, 1),
    )]
    return OCPProblem(
        name="Brachistochrone",
        funcs=(dae=dae, cost=cost),
        limits=limits,
        guess=guess,
        mesh=MeshOptions(tolerance=1e-6, max_refinements=20, min_nodes_per_interval=4, max_nodes_per_interval=12),
        derivatives=:finite_difference,
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/brachistochrone.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = Brachistochrone.build()
    res = solve(prob)
    println("="^60)
    println("Example : Brachistochrone")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
