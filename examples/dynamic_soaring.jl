"""
Dynamic Soaring Problem (GPOPS example `dynamicSoaring`).
Ref: Zhao, Y. J., "Optimal Pattern of Glider Dynamic Soaring," OCAM, Vol. 25, 2004, pp. 67-89.
6 states, 2 controls, 1 static parameter (wind shear gradient beta), 1 path constraint (load factor),
3 periodic boundary event constraints.
"""
module DynamicSoaring

using RadauHP

const rho  = 0.002378
const CD0  = 0.00873
const K    = 0.045
const g    = 32.2
const m    = 5.6
const S    = 45.09703
const W0   = 0.0
const lmin = -2.0
const lmax = 5.0
const ls   = 1.0
const ts   = 1.0
const vs   = 1.0

function dae(sol)
    s = sol.state
    u = sol.control
    p = sol.parameter
    x   = s[:, 1]; y = s[:, 2]; z = s[:, 3]
    v   = s[:, 4]; r = s[:, 5]; psi = s[:, 6]
    CL  = u[:, 1]; phi = u[:, 2]
    beta = p[1]

    sinr = sin.(r); cosr = cos.(r)
    sinpsi = sin.(psi); cospsi = cos.(psi)
    sinphi = sin.(phi); cosphi = cos.(phi)

    wx = (beta .* ls .* z .+ W0) ./ vs
    DWxDt = beta .* vs .* v .* sinr
    vcosr = v .* cosr
    DWxDtsinpsi = DWxDt .* sinpsi

    xdot = vcosr .* sinpsi .+ wx
    ydot = vcosr .* cospsi
    zdot = v .* sinr
    term1 = (rho * S * vs * ts / 2.0 / m)
    term2 = ts / vs
    term3 = g * term2
    CLsq = CL .^ 2
    vsq  = v .^ 2
    vdot = -term1 .* (CD0 .+ K .* CLsq) .* vsq .- term3 .* sinr .- term2 .* DWxDtsinpsi .* cosr
    rdot = term1 .* CL .* v .* cosphi .- term3 .* cosr ./ v .+ term2 .* DWxDtsinpsi .* sinr ./ v
    psidot = (term1 .* CL .* v .* sinphi .- term2 .* DWxDt .* cospsi ./ v) ./ cosr

    ngconstant = 0.5 * rho * S / m / g
    ng = ngconstant .* CL .* (vs .* v) .^ 2
    return hcat(xdot, ydot, zdot, vdot, rdot, psidot, ng)
end

function cost(sol)
    return 7.0 * sol.parameter[1], zeros(size(sol.time))
end

function event(sol)
    x0 = sol.initial.state
    xf = sol.terminal.state
    return [xf[4] - x0[4], xf[5] - x0[5], xf[6] + 2*pi - x0[6]]
end

function build()
    v0 = 100.0
    xmin = -1000.0; xmax = 1000.0; ymin = -1000.0; ymax = 1000.0
    zmin = 0.0; zmax = 1000.0; vmin = 10.0; vmax = 350.0
    rmin = -75.0/90.0*pi/2.0; rmax = 75.0/90.0*pi/2.0
    psimin = -3.0*pi; psimax = 0.5*pi
    CLmin = 0.0; CLmax = 1.5
    Phimin = -75.0/180.0*pi; Phimax = 75.0/180.0*pi

    limits = [PhaseLimits(
        time_min = [0.0, 1.0], time_max = [0.0, 30.0],
        state_min = [
            0.0 xmin 0.0;
            0.0 ymin 0.0;
            0.0 zmin 0.0;
            vmin vmin vmin;
            rmin rmin rmin;
            psimin psimin psimin
        ],
        state_max = [
            0.0 xmax 0.0;
            0.0 ymax 0.0;
            0.0 zmax 0.0;
            vmax vmax vmax;
            rmax rmax rmax;
            psimax psimax psimax
        ],
        control_min = [CLmin, Phimin], control_max = [CLmax, Phimax],
        parameter_min = [0.005], parameter_max = [0.15],
        path_min = [lmin], path_max = [lmax],
        event_min = [0.0, 0.0, 0.0], event_max = [0.0, 0.0, 0.0],
    )]

    N = 100
    basetime = collect(range(0.0, 24.0, length=N))
    xguess   = 500.0 .* cos.(2*pi .* basetime ./ 24.0) .- 500.0
    yguess   = 300.0 .* sin.(2*pi .* basetime ./ 24.0)
    zguess   = -400.0 .* cos.(2*pi .* basetime ./ 24.0) .+ 400.0
    vguess   = 0.8 * v0 .* (1.5 .+ cos.(2*pi .* basetime ./ 24.0))
    rguess   = (pi/6.0) .* sin.(2*pi .* basetime ./ 24.0)
    psiguess = -1.0 .- basetime ./ 4.0
    CLguess  = fill(CLmax / 3.0, N)
    phiguess = fill(-1.0, N)

    guess = [PhaseGuess(
        time = basetime,
        state = hcat(xguess, yguess, zguess, vguess, rguess, psiguess),
        control = hcat(CLguess, phiguess),
        parameter = [0.08],
    )]

    return OCPProblem(
        name = "DynamicSoaring-Problem",
        funcs = (dae = dae, cost = cost, event = event),
        limits = limits,
        guess = guess,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 6, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/dynamic_soaring.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = DynamicSoaring.build()
    res = solve(prob)
    println("="^60)
    println("Example : DynamicSoaring")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
