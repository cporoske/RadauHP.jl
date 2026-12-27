"""
Orbit-Raising Maximum Radius Problem (GPOPS example `orbitRaisingMaxRadius`).
Ref: Bryson & Ho, Applied Optimal Control, 1975.
Includes static parameter, path constraint (u1^2 + u2^2 == 1), and 2 event constraints.
"""
module OrbitRaisingMaxRadius

using RadauHP

const m0   = 1.0
const T    = 0.1405
const mu   = 1.0
const mdot = 0.0749

function dae(sol)
    t = sol.time
    x = sol.state
    u = sol.control
    r      = x[:, 1]
    theta  = x[:, 2]
    vr     = x[:, 3]
    vtheta = x[:, 4]
    m      = m0 .- mdot .* t
    a      = T ./ m
    rdot      = vr
    thetadot  = vtheta ./ r
    vrdot     = vtheta .^ 2 ./ r .- mu ./ r .^ 2 .+ a .* u[:, 1]
    vthetadot = -vr .* vtheta ./ r .+ a .* u[:, 2]
    path      = u[:, 1] .^ 2 .+ u[:, 2] .^ 2
    return hcat(rdot, thetadot, vrdot, vthetadot, path)
end

function cost(sol)
    return -sol.terminal.state[1], zeros(size(sol.time))
end

function event(solevent)
    t0      = solevent.initial.time
    rf      = solevent.terminal.state[1]
    vthetaf = solevent.terminal.state[4]
    p       = solevent.parameter
    return [sqrt(mu / rf) - vthetaf, p[1] - t0]
end

function build()
    t0 = 0.0; tf = 3.32
    r0 = 1.0; theta0 = 0.0; vr0 = 0.0; vtheta0 = 1.0; vrf = 0.0
    rmin = 0.5; rmax = 2.0; thetamin = 0.0; thetamax = 2*pi
    vrmin = 0.0; vrmax = 1.0; vthetamin = 0.5; vthetamax = 1.5
    limits = [PhaseLimits(
        time_min = [t0, tf], time_max = [t0, tf],
        state_min = [
            r0      rmin      rmin;
            theta0  thetamin  thetamin;
            vr0     vrmin     vrf;
            vtheta0 vthetamin vthetamin
        ],
        state_max = [
            r0      rmax      rmax;
            theta0  thetamax  thetamax;
            vr0     vrmax     vrf;
            vtheta0 vthetamax vthetamax
        ],
        control_min = [-10.0, -10.0], control_max = [10.0, 10.0],
        parameter_min = [-10.0], parameter_max = [10.0],
        path_min = [1.0], path_max = [1.0],
        event_min = [0.0, 0.0], event_max = [0.0, 0.0],
    )]
    guess = [PhaseGuess(
        time = [t0, tf],
        state = [r0 theta0 vr0 vtheta0; rmax thetamax vrf vthetamax],
        control = [1.0 0.0; 1.0 0.0],
        parameter = [0.0],
    )]
    return OCPProblem(
        name = "Orbit-Raising-Maximum-Radius-Problem",
        funcs = (dae = dae, cost = cost, event = event),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 8, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/orbit_raising_max_radius.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = OrbitRaisingMaxRadius.build()
    res = solve(prob)
    println("="^60)
    println("Example : OrbitRaisingMaxRadius")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
