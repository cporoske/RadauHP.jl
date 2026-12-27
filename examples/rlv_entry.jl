"""
Reusable Launch Vehicle (RLV) Atmospheric Entry Problem (GPOPS example `rlvEntry`).
Ref: Betts, Practical Methods for Optimal Control Using Nonlinear Programming, SIAM 2001.
6 states (radius, longitude, latitude, speed, flight-path angle, azimuth),
2 controls (angle of attack, bank angle), maximize crossrange (latitude at tf).
"""
module RlvEntry

using RadauHP

const Re   = 20902900.0
const S    = 2690.0
const cl1  = -0.2070
const cl2  = 1.6756
const cd1  = 0.0785
const cd2  = -0.3529
const cd3  = 2.0400
const H    = 23800.0
const rho0 = 0.002378
const mu   = 1.4076539e16
const mass = 6309.433

function dae(sol)
    x = sol.state
    u = sol.control
    rad     = x[:, 1]
    lon     = x[:, 2]
    lat     = x[:, 3]
    speed   = x[:, 4]
    fpa     = x[:, 5]
    azimuth = x[:, 6]
    aoa     = u[:, 1]
    bank    = u[:, 2]

    CD = cd1 .+ cd2 .* aoa .+ cd3 .* aoa .^ 2
    altitude = rad .- Re
    rho = rho0 .* exp.(-altitude ./ H)
    CL = cl1 .+ cl2 .* aoa
    gravity = mu ./ (rad .^ 2)
    q = 0.5 .* rho .* (speed .^ 2)
    D = q .* S .* CD ./ mass
    L = q .* S .* CL ./ mass

    clat  = cos.(lat); tlat  = tan.(lat)
    sfpa  = sin.(fpa); cfpa  = cos.(fpa)
    sazi  = sin.(azimuth); cazi = cos.(azimuth)
    cbank = cos.(bank); sbank = sin.(bank)

    raddot   = speed .* sfpa
    londot   = speed .* cfpa .* sazi ./ (rad .* clat)
    latdot   = speed .* cfpa .* cazi ./ rad
    speeddot = -D .- gravity .* sfpa
    fpadot   = (L .* cbank .- cfpa .* (gravity .- (speed .^ 2) ./ rad)) ./ speed
    azidot   = (L .* sbank ./ cfpa .+ (speed .^ 2) .* cfpa .* sazi .* tlat ./ rad) ./ speed
    return hcat(raddot, londot, latdot, speeddot, fpadot, azidot)
end

function cost(sol)
    return -sol.terminal.state[3], zeros(size(sol.time))
end

function build()
    rad0 = 260000.0 + Re; radf = 80000.0 + Re
    lon0 = 0.0; lat0 = 0.0
    speed0 = 25600.0; speedf = 2500.0
    fpa0 = -1.0 * pi / 180.0; fpaf = -5.0 * pi / 180.0
    azi0 = 90.0 * pi / 180.0; azif = -90.0 * pi / 180.0

    limits = [PhaseLimits(
        time_min = [0.0, 100.0], time_max = [0.0, 3000.0],
        state_min = [
            rad0   Re             radf;
            lon0  -pi            -pi;
            lat0  -70.0*pi/180.0 -70.0*pi/180.0;
            speed0 10.0           speedf;
            fpa0  -80.0*pi/180.0  fpaf;
            azi0  -pi            -pi
        ],
        state_max = [
            rad0   rad0           radf;
            lon0   pi             pi;
            lat0   70.0*pi/180.0  70.0*pi/180.0;
            speed0 45000.0        speedf;
            fpa0   80.0*pi/180.0  fpaf;
            azi0   pi             pi
        ],
        control_min = [-90.0*pi/180.0, -90.0*pi/180.0],
        control_max = [ 90.0*pi/180.0,   1.0*pi/180.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 1800.0],
        state = [rad0 lon0 lat0 speed0 fpa0 azi0;
                 radf 1.0  0.5  speedf fpaf 0.0],
        control = [0.3 -0.5; 0.3 0.0],
    )]
    return OCPProblem(
        name = "RLV-Entry",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 6, min_nodes_per_interval = 4, max_nodes_per_interval = 10),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/rlv_entry.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = RlvEntry.build()
    res = solve(prob)
    println("="^60)
    println("Example : RlvEntry")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
