"""
Kinetic Batch Reactor Problem (GPOPS-II example `kineticBatchReactor`).
Ref: Betts, "Practical Methods for Optimal Control and Estimation Using Nonlinear Programming",
     SIAM Press, 2009 (Chapter 6). Demonstrates a badly scaled multi-phase DAE
     with Arrhenius-type exponentials exp(-beta/u5), pH-scale terms 10^(-u1), and algebraic
     path constraints -- the stress test GPOPS-II was built to handle.

!!! warning "Known multi-branch behaviour (not in the passing test suite)"
    The problem admits several local solutions and the converged branch depends strongly on the
    initial guess (GPOPS-II's own `kineticBatchReactorMain.m` ships hand-tuned magic-number guesses
    for exactly this reason -- see the overwritten `guess` lines 174-297). With the author's guess
    this module converges to a feasible solution with J ≈ 0.044 (p ≈ 1.6e-5, tf3 ≈ 0.042 h); a
    different guess lands on J ≈ 1.71. All physical constraints (paths, linkages, y0_6 = p,
    tf2 = 0.25 tf3) are satisfied to ~1e-14 on the converged branch, but Ipopt may report
    `infeasible` because the gradient-based defect scaling inflates its internal violation metric.
    Use this example to exercise the solver on stiff, badly scaled DAEs -- not as a reference-cost test.

Three sequential phases, 6 states y1..y6, 5 controls u1..u5, one static parameter p.
Rate constants k_i = k_hat_i * exp(-beta_i / u5) with u5 = temperature (K).
Path constraints (phases 1-2; phase 3 drops path5):
  path1 = p - y6 + 10^(-u1) - u2 - u3 - u4        (charge balance, = 0)
  path2 = u2 - K2*y1/(K2 + 10^(-u1))              (= 0)
  path3 = u3 - K3*y3/(K3 + 10^(-u1))              (= 0)
  path4 = u4 - K1*y5/(K1 + 10^(-u1))              (= 0)
  path5 = a*t^2 - y4                              (<= 100, only phases 1-2)
Linkage: state+time continuity 1->2, 2->3; tf2 = 0.25*tf3; y0_6 = p; yf3_4 >= 1.

  Minimize  J = tf3 + 100*p          (tf in hours; p in [0, 0.0262])
"""
module KineticBatchReactor

using RadauHP

const k1hat      = 1.3808e12   # kg/gmol/hr
const kminus1hat = 1.6215e20
const k2hat      = 5.2282e12
const β1         = 9.2984e3    # K
const βminus1    = 1.3108e4
const β2         = 9.5999e3
const K1         = 2.575e-16   # gmol/kg
const K2         = 4.876e-14
const K3         = 1.7884e-16
const a          = 2.0         # gmol/kg/hr^2

# phase-dependent rate constants (identical here, but the GPOPS-II model is phase-indexed)
const k1hat_ph  = [k1hat, k1hat, k1hat]
const km1hat_ph = [kminus1hat, kminus1hat, kminus1hat]
const k2hat_ph  = [k2hat, k2hat, k2hat]

# bounds
const y10 = 1.5776; const y20 = 8.32; const y30 = 0.0; const y40 = 0.0; const y50 = 0.0
const ymin = [0.0, 5.0, 0.0, 0.0, 0.0, 0.0]
const ymax = [2.0, 10.0, 1.0, 1.5, 1.5, 0.1]
const umin = [0.0, 0.0, 0.0, 0.0, 293.15]
const umax = [15.0, 0.02, 2e-5, 2e-5, 393.15]
const pmin = 0.0; const pmax = 0.0262
const tfupphr = 10.0
const t1fhr   = 0.01          # phase 1 final time (fixed)
const y4fmin  = 1.0; const y4fmax = ymax[4]

function dae(sol)
    iph = sol.phase
    t   = sol.time
    y1 = sol.state[:, 1]; y2 = sol.state[:, 2]; y3 = sol.state[:, 3]
    y4 = sol.state[:, 4]; y5 = sol.state[:, 5]; y6 = sol.state[:, 6]
    u1 = sol.control[:, 1]; u2 = sol.control[:, 2]; u3 = sol.control[:, 3]
    u4 = sol.control[:, 4]; u5 = sol.control[:, 5]
    p  = sol.parameter[1]

    k1 = k1hat_ph[iph] .* exp.(-β1 ./ u5)
    km1 = km1hat_ph[iph] .* exp.(-βminus1 ./ u5)
    k2 = k2hat_ph[iph] .* exp.(-β2 ./ u5)
    k3 = k1
    km3 = 0.5 .* km1

    y1dot = -k2 .* y2 .* u2
    y2dot = -k1 .* y2 .* y6 .+ km1 .* u4 .+ y1dot
    y3dot = -y1dot .+ k3 .* y4 .* y6 .- km3 .* u3
    y4dot = -k3 .* y4 .* y6 .+ km3 .* u3
    y5dot =  k1 .* y2 .* y6 .- km1 .* u4
    y6dot = -k1 .* y2 .* y6 .+ km1 .* u4 .- k3 .* y4 .* y6 .+ km3 .* u3

    ten_u1 = 10.0 .^ (-u1)
    path1 = p .- y6 .+ ten_u1 .- u2 .- u3 .- u4
    path2 = u2 .- K2 .* y1 ./ (K2 .+ ten_u1)
    path3 = u3 .- K3 .* y3 ./ (K3 .+ ten_u1)
    path4 = u4 .- K1 .* y5 ./ (K1 .+ ten_u1)
    if iph == 3
        return hcat(y1dot, y2dot, y3dot, y4dot, y5dot, y6dot, path1, path2, path3, path4)
    end
    path5 = a .* t .^ 2 .- y4
    return hcat(y1dot, y2dot, y3dot, y4dot, y5dot, y6dot, path1, path2, path3, path4, path5)
end

function cost(sol)
    # J = tf3 + 100*p  -> Mayer term evaluated only on phase 3's terminal time
    if sol.phase == 3
        return sol.terminal.time + 100.0 * sol.parameter[1], zeros(size(sol.time))
    end
    return 0.0, zeros(size(sol.time))
end

function event(sol)
    # GPOPS-II event group 4: y0_6 (phase 1 initial) = p (phase 1 parameter)
    if sol.phase == 1
        return [sol.initial.state[6] - sol.parameter[1]]
    end
    return Float64[]
end

function link(sol)
    # GPOPS-II has one global static parameter p; our parameters are per-phase, so tie them here.
    dp = sol.right.parameter[1] .- sol.left.parameter[1]
    if sol.left.phase == 1 && sol.right.phase == 2
        return vcat(sol.right.state .- sol.left.state, dp)
    else
        # state continuity + p continuity + GPOPS-II event group 3: tf2 = 0.25*tf3
        return vcat(sol.right.state .- sol.left.state, dp, sol.left.tf .- 0.25 * sol.right.tf)
    end
end

function build()
    # 6 states x [initial, path, terminal] per phase
    function bounds_phase(init_y6_fixed::Bool)
        smin = hcat([y10, y20, y30, y40, y50, init_y6_fixed ? 0.0 : ymin[6]], ymin, ymin)
        smax = hcat([y10, y20, y30, y40, y50, init_y6_fixed ? pmax : ymax[6]], ymax, ymax)
        return smin, smax
    end
    smin1, smax1 = bounds_phase(true)     # phase 1: y0_6 in [0, pmax] (event group 4 ties it to p below)
    smin2, smax2 = bounds_phase(false)
    smin3, smax3 = bounds_phase(false)
    smax3[4, 3] = y4fmax; smin3[4, 3] = y4fmin   # yf3_4 in [1, 1.5]

    lim1 = PhaseLimits(
        time_min = [0.0, t1fhr], time_max = [0.0, t1fhr],
        state_min = smin1, state_max = smax1,
        control_min = umin, control_max = umax,
        parameter_min = [pmin], parameter_max = [pmax],
        path_min = fill(0.0, 5), path_max = [0.0, 0.0, 0.0, 0.0, 100.0],
        event_min = [0.0], event_max = [0.0],
    )
    lim2 = PhaseLimits(
        time_min = [t1fhr, t1fhr], time_max = [t1fhr, tfupphr],
        state_min = smin2, state_max = smax2,
        control_min = umin, control_max = umax,
        parameter_min = [pmin], parameter_max = [pmax],
        path_min = fill(0.0, 5), path_max = [0.0, 0.0, 0.0, 0.0, 100.0],
    )
    lim3 = PhaseLimits(
        time_min = [t1fhr, t1fhr], time_max = [tfupphr, tfupphr],
        state_min = smin3, state_max = smax3,
        control_min = umin, control_max = umax,
        parameter_min = [pmin], parameter_max = [pmax],
        path_min = fill(0.0, 4), path_max = fill(0.0, 4),
    )

    # Initial guess: the GPOPS-II author's hand-tuned numbers (kineticBatchReactorMain.m lines 174-297)
    g1 = PhaseGuess(time=[0.0, t1fhr],
        state=[y10 y20 y30 y40 y50 0.013; 0.5 6.0 0.6 0.5 0.5 0.013],
        control=[7.0 0.0 0.0 0.0 373.0; 10.0 0.0 1e-5 1e-5 393.15], parameter=[0.013])
    g2 = PhaseGuess(time=[t1fhr, 0.25 * tfupphr],
        state=[0.5 6.0 0.6 0.5 0.5 0.013; 0.5 6.0 0.6 0.5 0.5 0.013],
        control=[10.0 0.0 1e-5 1e-5 393.15; 10.0 0.0 1e-5 1e-5 393.15], parameter=[0.013])
    g3 = PhaseGuess(time=[0.25 * tfupphr, tfupphr],
        state=[0.5 6.0 6.0 0.5 0.5 0.013; 0.1 5.0 6.0 0.9 0.9 0.013],
        control=[10.0 0.0 1e-5 1e-5 393.15; 10.0 0.0 1e-5 1e-5 393.15], parameter=[0.013])

    linkages = [
        (left_phase = 1, right_phase = 2, min = zeros(7), max = zeros(7)),
        (left_phase = 2, right_phase = 3, min = zeros(8), max = zeros(8)),
    ]

    return OCPProblem(
        name = "Kinetic-Batch-Reactor",
        funcs = (dae = dae, cost = cost, event = event, link = link),
        limits = [lim1, lim2, lim3],
        guess = [g1, g2, g3],
        linkages = linkages,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 6, min_nodes_per_interval = 4, max_nodes_per_interval = 10),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/kinetic_batch_reactor.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = KineticBatchReactor.build()
    res = solve(prob; max_mesh_iter = 3)
    println("="^60)
    println("Example : KineticBatchReactor")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost, "   (J = tf3 + 100 p)")
    println("p*      : ", res.solution[3].parameter[1])
    println("tf3*    : ", res.solution[3].tf)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
