"""
Reusable Launch Vehicle (RLV) 3D Atmospheric Entry with Heating Rate Path Constraint.
Ref: Betts, J. T., Practical Methods for Optimal Control Using Nonlinear Programming, SIAM 2001;
     Patterson & Rao, ACM TOMS, 2014 (GPOPS-II);
     Byczkowski & Rao, OCAM, 2024.

Same 6-state, 2-control 3D Space Shuttle entry dynamics as `rlv_entry.jl`, plus the
stagnation-point aerodynamic heating rate path inequality constraint:
  q(t) = q_r * q_a <= q_max = 70 BTU/ft²/s,
where:
  q_r = 17700 * sqrt(ρ) * (0.0001 * v)^3.07
  q_a = b₁ + b₂ * α_deg + b₃ * α_deg²,    α_deg = (180/π) * α
  b₁  = 0.07854,  b₂ = -0.061592,  b₃ = 0.00621408.

Whereas unconstrained entry reaches φ(tf)* ≈ 34.14° (-0.5959 rad) with peak heating ~105 BTU/ft²/s,
the 70 BTU/ft²/s heating limit forces an active state-control boundary arc and reduces max
crossrange to φ(tf)* ≈ 30.63° (-0.5345 rad).
"""
module RlvEntryHeating

using RadauHP

const Re   = 20902900.0
const S    = 2690.0
const cl1  = -0.2070
const cl2  = 1.6756
const cd1  = 0.0785
const cd2  = -0.3529
const cd3  = 2.0400
const b1   = 0.07854
const b2   = -0.061592
const b3   = 0.00621408
const H    = 23800.0
const rho0 = 0.002378
const mu   = 1.4076539e16
const mass = 6309.433
const Q_MAX = 70.0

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
    q_dyn = 0.5 .* rho .* (speed .^ 2)
    D = q_dyn .* S .* CD ./ mass
    L = q_dyn .* S .* CL ./ mass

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

    # Aerodynamic heating rate q = q_r * q_a (BTU/ft²/s)
    aoa_deg = (180.0 / pi) .* aoa
    q_r  = 17700.0 .* sqrt.(rho) .* ((0.0001 .* speed) .^ 3.07)
    q_a  = b1 .+ b2 .* aoa_deg .+ b3 .* (aoa_deg .^ 2)
    q_heat = q_r .* q_a

    return hcat(raddot, londot, latdot, speeddot, fpadot, azidot, q_heat)
end

function cost(sol)
    return -sol.terminal.state[3], zeros(size(sol.time))
end

function build(; q_max::Float64=Q_MAX)
    rad0 = 260000.0 + Re; radf = 80000.0 + Re
    lon0 = 0.0; lat0 = 0.0
    speed0 = 25600.0; speedf = 2500.0
    fpa0 = -1.0 * pi / 180.0; fpaf = -5.0 * pi / 180.0
    azi0 = 90.0 * pi / 180.0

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
        control_max = [ 40.0*pi/180.0,   1.0*pi/180.0],
        path_min = [0.0], path_max = [q_max],
    )]
    guess = [PhaseGuess(
        time = [0.0, 2000.0],
        state = [rad0 lon0 lat0 speed0 fpa0 azi0;
                 radf 1.0  0.5  speedf fpaf 0.0],
        control = [0.30 -0.5; 0.30 0.0],
    )]
    return OCPProblem(
        name = "RLV-Entry-Constrained-Heating",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 4, min_nodes_per_interval = 4, max_nodes_per_interval = 10),
    )
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = RlvEntryHeating.build()
    res  = solve(prob)
    sol  = res.solution[1]
    println("="^60)
    println("Example : RlvEntryHeating (q <= 70 BTU/ft²/s)")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost, "  (Max latitude = ", round(-res.cost * 180 / pi, digits=3), " deg, Betts ref = 30.63 deg)")
    println("Peak heating rate : ", round(maximum(sol.path[:, 1]), digits=3), " BTU/ft²/s")
    println("="^60)
end
