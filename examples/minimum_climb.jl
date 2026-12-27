"""
Minimum Time-to-Climb Problem (GPOPS example `minimumClimb`).
Ref: Seywald, Cliff, Well, JGCD 1994; Rao, Ph.D. Thesis, Princeton 1996.
"""
module MinimumClimb

using RadauHP

const CoF = [
     2.61059846050e-2 -8.57043966269e-2  1.07863115049e-1 -6.44772018636e-2  1.64933626507e-2  0.0;
     1.37368651246e0  -4.57116286752e0   5.72789877344e0  -3.25219000620e0   7.29821847445e-1  0.0;
     1.23001735612e0  -2.97244144190e0   2.78009092756e0  -1.16227834301e0   1.81868987624e-1  0.0;
     1.42392902737e1  -3.24759126471e1   2.96838643792e1  -1.33316812491e1   2.87165882405e0  -2.27239723756e-1;
     0.11969995703e6  -0.14644656421e5  -0.45534597613e3   0.49544694509e3  -0.46253181596e2   0.12000480258e1;
    -0.35217318620e6   0.51808811078e5   0.23143969006e4  -0.22482310455e4   0.20894683419e3  -0.53807416658e1;
     0.60452159152e6  -0.95597112936e5  -0.38860323817e4   0.39771922607e4  -0.36835984294e3   0.94529288471e1;
    -0.43042985701e6   0.83271826575e5   0.12357128390e4  -0.30734191752e4   0.29388870979e3  -0.76204728620e1;
     0.13656937908e6  -0.32867923740e5   0.55572727442e3   0.10635494768e4  -0.10784916936e3   0.28552696781e1;
    -0.16647992124e5   0.49102536402e4  -0.23591380327e3  -0.13626703723e3   0.14880019422e2  -0.40379767869e0
]

const CoFZ = [-3.48643241e-2, 3.50991865e-3, -8.33000535e-5, 1.15219733e-6]
const g = 9.80665
const m = 37000.0 / 2.2
const S = 60.0
const feettometer = 0.3048

function _eval_row(hi, vi, fpai, ui)
    hbar = hi / 1000.0
    z = ((CoFZ[4]*hbar + CoFZ[3])*hbar + CoFZ[2])*hbar + CoFZ[1]
    z = z * hbar
    r = 1.0228066 * exp(-z)
    y = -0.12122693 * hbar + r - 1.0228055
    rho = 1.225 * exp(y)

    theta = ((3.72e-3 * hbar + 0.193315) * hbar - 8.87743) * hbar + 292.1
    a = 20.0468 * sqrt(theta)
    M = vi / a
    q = 0.5 * rho * vi * vi * S

    numCD0 = (((CoF[1,5]*M + CoF[1,4])*M + CoF[1,3])*M + CoF[1,2])*M + CoF[1,1]
    denCD0 = (((CoF[2,5]*M + CoF[2,4])*M + CoF[2,3])*M + CoF[2,2])*M + CoF[2,1]
    Cd0 = numCD0 / denCD0

    numK = (((CoF[3,5]*M + CoF[3,4])*M + CoF[3,3])*M + CoF[3,2])*M + CoF[3,1]
    denK = ((((CoF[4,6]*M + CoF[4,5])*M + CoF[4,4])*M + CoF[4,3])*M + CoF[4,2])*M + CoF[4,1]
    K = numK / denK

    D = q * (Cd0 + K * ((m^2 * g^2) / (q^2)) * (ui^2))

    T_sum = 0.0
    hbar_p = 1.0
    for j in 1:6
        ej = ((((CoF[10,j]*M + CoF[9,j])*M + CoF[8,j])*M + CoF[7,j])*M + CoF[6,j])*M + CoF[5,j]
        T_sum = T_sum + ej * hbar_p
        hbar_p = hbar_p * hbar
    end
    T = T_sum * 9.80665 / 2.2

    hdot   = vi * sin(fpai)
    vdot   = (T - D) / m - g * sin(fpai)
    fpadot = g * (ui - cos(fpai)) / vi
    return hdot, vdot, fpadot
end

function dae(sol)
    x = sol.state
    u = sol.control[:, 1]
    n = size(x, 1)
    hdot   = Vector{Any}(undef, n)
    vdot   = Vector{Any}(undef, n)
    fpadot = Vector{Any}(undef, n)
    for i in 1:n
        hdot[i], vdot[i], fpadot[i] = _eval_row(x[i, 1], x[i, 2], x[i, 3], u[i])
    end
    return hcat(hdot, vdot, fpadot)
end

function cost(sol)
    return sol.terminal.time, zeros(size(sol.time))
end

function build()
    h0 = 0.0; hf = 65600.0 * feettometer
    v0 = 424.26 * feettometer; vf = 968.148 * feettometer
    fpa0 = 0.0; fpaf = 0.0
    hmin = 0.0; hmax = 69000.0 * feettometer
    vmin = 1.0 * feettometer; vmax = 2000.0 * feettometer
    fpamin = -40.0 / 180.0 * pi; fpamax = 40.0 / 180.0 * pi

    limits = [PhaseLimits(
        time_min = [0.0, 100.0], time_max = [0.0, 350.0],
        state_min = [h0 hmin hf; v0 vmin vf; fpa0 fpamin fpaf],
        state_max = [h0 hmax hf; v0 vmax vf; fpa0 fpamax fpaf],
        control_min = [-10.0], control_max = [10.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 220.0],
        state = [h0 v0 fpa0; hf vf fpaf],
        control = [1.0; 1.0;;],
    )]
    return OCPProblem(
        name = "Minimum-Time-to-Climb-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 6, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/minimum_climb.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = MinimumClimb.build()
    res = solve(prob)
    println("="^60)
    println("Example : MinimumClimb")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
