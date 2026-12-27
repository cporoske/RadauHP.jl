"""
Classical Hohmann Transfer Between Two Circular Orbits (GPOPS example `hohmannTransfer`).
6 states (3D ECI position & velocity), 0 controls, 6 static parameters (two impulsive delta-V vectors),
6 event constraints.
"""
module HohmannTransfer

using RadauHP

const mu  = 3.986e14
const R_e = 6378145.0
const h0  = 200000.0
const hf  = 400000.0
const r0  = R_e + h0
const Rf  = R_e + hf
const v0_vec = [0.0, sqrt(mu / r0), 0.0]
const vf_mag = sqrt(mu / Rf)

function dae(sol)
    x = sol.state
    r1 = x[:, 1]; r2 = x[:, 2]; r3 = x[:, 3]
    v1 = x[:, 4]; v2 = x[:, 5]; v3 = x[:, 6]
    rad3 = (r1 .^ 2 .+ r2 .^ 2 .+ r3 .^ 2) .^ 1.5
    return hcat(v1, v2, v3, -mu .* r1 ./ rad3, -mu .* r2 ./ rad3, -mu .* r3 ./ rad3)
end

function cost(sol)
    p = sol.parameter
    Mayer = sum(p[k]^2 for k in 1:6)
    return Mayer, zeros(size(sol.time))
end

function event(sol)
    x0 = sol.initial.state
    xf = sol.terminal.state
    p  = sol.parameter
    v0_plus = x0[4:6]
    dv1 = p[1:3]
    dv2 = p[4:6]
    vf_plus = [xf[4] + dv2[1], xf[5] + dv2[2], xf[6] + dv2[3]]
    radf   = sqrt(xf[1]^2 + xf[2]^2 + xf[3]^2)
    speedf = sqrt(vf_plus[1]^2 + vf_plus[2]^2 + vf_plus[3]^2)
    singf  = (xf[1]*vf_plus[1] + xf[2]*vf_plus[2] + xf[3]*vf_plus[3]) / (radf * speedf)
    return [
        v0_vec[1] + dv1[1] - v0_plus[1],
        v0_vec[2] + dv1[2] - v0_plus[2],
        v0_vec[3] + dv1[3] - v0_plus[3],
        radf,
        speedf,
        singf,
    ]
end

function build()
    xmax = 1.2 * Rf; xmin = -xmax
    ymax = 10.0 * Rf; ymin = -ymax
    vxmax = 10.0 * sqrt(mu / r0); vxmin = -vxmax
    # Analytic Hohmann half-period and transfer orbit guess
    a_trans = 0.5 * (r0 + Rf)
    tf_hoh  = pi * sqrt(a_trans^3 / mu)
    v_perigee = sqrt(mu * (2.0 / r0 - 1.0 / a_trans))
    v_apogee  = sqrt(mu * (2.0 / Rf - 1.0 / a_trans))

    limits = [PhaseLimits(
        time_min = [0.0, 1000.0], time_max = [0.0, 3500.0],
        state_min = [
            r0    xmin  xmin;
            0.0   ymin  ymin;
            0.0   0.0   0.0;
            vxmin vxmin vxmin;
            vxmin vxmin vxmin;
            0.0   0.0   0.0
        ],
        state_max = [
            r0    xmax  xmax;
            0.0   ymax  ymax;
            0.0   0.0   0.0;
            vxmax vxmax vxmax;
            vxmax vxmax vxmax;
            0.0   0.0   0.0
        ],
        control_min = Float64[], control_max = Float64[],
        parameter_min = fill(-1000.0, 6), parameter_max = fill(1000.0, 6),
        event_min = [0.0, 0.0, 0.0, Rf, vf_mag, 0.0],
        event_max = [0.0, 0.0, 0.0, Rf, vf_mag, 0.0],
    )]

    # Multi-point orbital arc initial guess from r0 to -Rf
    N = 20
    theta = collect(range(0.0, pi, length=N))
    t_g = collect(range(0.0, tf_hoh, length=N))
    r_g = 0.5 * (r0 + Rf) .- 0.5 * (Rf - r0) .* cos.(theta)
    v_g = 0.5 * (v_perigee + v_apogee) .+ 0.5 * (v_perigee - v_apogee) .* cos.(theta)
    Xg = hcat(r_g .* cos.(theta), r_g .* sin.(theta), zeros(N),
              -v_g .* sin.(theta), v_g .* cos.(theta), zeros(N))

    guess = [PhaseGuess(
        time = t_g,
        state = Xg,
        control = zeros(N, 0),
        parameter = [0.0, v_perigee - v0_vec[2], 0.0, 0.0, v_apogee - vf_mag, 0.0],
    )]

    return OCPProblem(
        name = "Hohmann-Transfer",
        funcs = (dae = dae, cost = cost, event = event),
        limits = limits,
        guess = guess,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 4, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/hohmann_transfer.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = HohmannTransfer.build()
    res = solve(prob)
    println("="^60)
    println("Example : HohmannTransfer")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
