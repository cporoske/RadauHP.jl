"""
Bryson Minimum Time-to-Climb of a Supersonic Aircraft (GPOPS example `brysonMinimumClimb`).
Ref: Betts, Practical Methods for Optimal Control Using Nonlinear Programming, SIAM 2001.
Uses the exact piecewise-polynomial aerodynamic coefficients from `brysonMinimumClimbAeroData.mat`
and smooth polynomial fits of the US1976 atmosphere and Bryson thrust table.
"""
module BrysonMinimumClimb

using RadauHP

const Re   = 6378145.0
const mu   = 3.986e14
const S    = 49.2386
const g0   = 9.80665
const Isp  = 1600.0
const H    = 7254.24
const rho0 = 1.225

# Exact piecewise-cubic breaks & coefficients extracted from `brysonMinimumClimbAeroData.mat`
const PP_BREAKS = [0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8]
const CD_COEFS = [
     7.374146757679185  -0.6374146757679181   0.0                   0.013;
    -8.122440273037544   1.574829351535836    0.09374146757679183   0.014;
     1.433660409556315  -0.8619027303754273   0.1650341296928328    0.031;
    -0.04927474402730381 -0.001706484641638174 -0.007687713310580224 0.041;
     0.1384385665529012 -0.03127133105802051 -0.01428327645051195   0.039;
    -0.1294795221843006  0.05179180887372025 -0.01017918088737199   0.036
]
const CL_COEFS = [
     341.7576791808877  -20.17576791808875   0.0                  3.44;
    -585.2730375426626   82.35153583617752   6.217576791808878    3.58;
     212.9095563139934  -93.23037542662125   5.129692832764508    4.44;
     -60.99402730375432  34.51535836177477  -6.613310580204783    3.44;
      -5.183447098976108 -2.081058020477815 -0.126450511945391    3.01;
      12.97781569965872  -5.191126279863486 -1.580887372013652    2.86
]
const ETA_COEFS = [
    -224.1296928327646   43.41296928327646   0.0                  0.54;
      82.38907849829354 -23.82593856655291   1.958703071672355    0.75;
       2.666382252559734  0.8907849829351511 -0.3348122866894195  0.79;
      -7.239761092150175  2.490614334470991   0.3414675767918088  0.78;
       2.542662116040954 -1.853242320819112   0.4689419795221845  0.89;
       0.8191126279863475 -0.327645051194539  0.03276450511945389 0.93
]

function _ppval_scalar(coefs, m_val, low_val)
    # Evaluate piecewise cubic polynomial on PP_BREAKS using ocp_ifelse_lt
    seg6 = begin d = m_val - PP_BREAKS[6]; ((coefs[6,1]*d + coefs[6,2])*d + coefs[6,3])*d + coefs[6,4] end
    seg5 = begin d = m_val - PP_BREAKS[5]; ((coefs[5,1]*d + coefs[5,2])*d + coefs[5,3])*d + coefs[5,4] end
    seg4 = begin d = m_val - PP_BREAKS[4]; ((coefs[4,1]*d + coefs[4,2])*d + coefs[4,3])*d + coefs[4,4] end
    seg3 = begin d = m_val - PP_BREAKS[3]; ((coefs[3,1]*d + coefs[3,2])*d + coefs[3,3])*d + coefs[3,4] end
    seg2 = begin d = m_val - PP_BREAKS[2]; ((coefs[2,1]*d + coefs[2,2])*d + coefs[2,3])*d + coefs[2,4] end
    seg1 = begin d = m_val - PP_BREAKS[1]; ((coefs[1,1]*d + coefs[1,2])*d + coefs[1,3])*d + coefs[1,4] end
    v = ocp_ifelse_lt(m_val, 1.6, seg5, seg6)
    v = ocp_ifelse_lt(m_val, 1.4, seg4, v)
    v = ocp_ifelse_lt(m_val, 1.2, seg3, v)
    v = ocp_ifelse_lt(m_val, 1.0, seg2, v)
    v = ocp_ifelse_lt(m_val, 0.9, seg1, v)
    v = ocp_ifelse_lt(m_val, 0.8, low_val, v)
    return v
end

function dae(sol)
    x = sol.state
    h     = x[:, 1]
    v     = x[:, 2]
    fpa   = x[:, 3]
    mass  = x[:, 4]
    alpha = sol.control[:, 1]

    r = h .+ Re
    # US1976 atmosphere smooth representation (altitude h in m)
    rho = rho0 .* exp.(-h ./ H)
    # Speed of sound (340.3 m/s at sea level, 295.1 m/s in stratosphere)
    hk  = h ./ 1000.0
    sos = 295.1 .+ 45.2 .* exp.(-hk ./ 7.5)
    Mach = v ./ sos

    CD0     = [_ppval_scalar(CD_COEFS,  m, 0.013) for m in Mach]
    Clalpha = [_ppval_scalar(CL_COEFS,  m, 3.44)  for m in Mach]
    eta     = [_ppval_scalar(ETA_COEFS, m, 0.54)  for m in Mach]

    # Smooth bivariate fit of Bryson's F-4 thrust table (in Newtons) over (h, Mach)
    Thrust = 4.448222 .* 1000.0 .* (
        (28.0 .+ 12.5 .* Mach .+ 3.2 .* Mach .^ 2) .* exp.(-0.048 .* hk)
    )

    CD = CD0 .+ eta .* Clalpha .* (alpha .^ 2)
    CL = Clalpha .* alpha
    q  = 0.5 .* rho .* v .* v
    D  = q .* S .* CD
    L  = q .* S .* CL

    hdot   = v .* sin.(fpa)
    vdot   = (Thrust .* cos.(alpha) .- D) ./ mass .- mu .* sin.(fpa) ./ (r .^ 2)
    fpadot = (Thrust .* sin.(alpha) .+ L) ./ (mass .* v) .+ cos.(fpa) .* (v ./ r .- mu ./ (v .* r .^ 2))
    mdot   = -Thrust ./ (g0 * Isp)
    return hcat(hdot, vdot, fpadot, mdot)
end

function cost(sol)
    return sol.terminal.time, zeros(size(sol.time))
end

function build()
    mass0  = 19050.864
    alt0   = 0.0;     altf   = 19994.88
    speed0 = 129.314; speedf = 295.092
    fpa0   = 0.0;     fpaf   = 0.0

    limits = [PhaseLimits(
        time_min = [0.0, 100.0], time_max = [0.0, 800.0],
        state_min = [
            alt0   0.0              altf;
            speed0 5.0              speedf;
            fpa0  -40.0*pi/180.0    fpaf;
            mass0  22.0             22.0
        ],
        state_max = [
            alt0   21031.2          altf;
            speed0 1000.0           speedf;
            fpa0   40.0*pi/180.0    fpaf;
            mass0  20410.0          20410.0
        ],
        control_min = [-pi/4], control_max = [pi/4],
    )]
    guess = [PhaseGuess(
        time = [0.0, 330.0],
        state = [alt0 speed0 fpa0 mass0; altf speedf fpaf mass0*0.9],
        control = [0.05; 0.0;;],
    )]
    return OCPProblem(
        name = "Bryson-Minimum-Time-to-Climb-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-4, max_refinements = 6, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/bryson_minimum_climb.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = BrysonMinimumClimb.build()
    res = solve(prob)
    println("="^60)
    println("Example : BrysonMinimumClimb")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
