"""
Two-Strain Tuberculosis Optimal Control Problem (GPOPS-II example `TuberculosisModel`).
Ref: Jung, Lenhart & Feng, "Optimal Control of Treatments in a Two-Strain Tuberculosis Model",
     Discrete and Continuous Dynamical Systems -- Series B, Vol. 2, 2002, pp. 479-482.
     Betts, "Practical Methods for Optimal Control and Estimation Using Nonlinear Programming", SIAM, 2009.

Six epidemiological compartments (population N = 30000):
  S   susceptible, T treated, L1/L2 latently infected (strain 1/2), I1/I2 infectious (strain 1/2)
Two controls: u1 chemoprophylaxis (treatment of latent), u2 post-exposure vaccination (fraction of treated)

  Minimize  J = ∫₀^tf [ L2 + I2 + (B1/2) u1² + (B2/2) u2² ] dt        (tf = 5 h, fixed)
  s.t.      population conservation  S + T + L1 + L2 + I1 + I2 - N = 0   (equality path constraint)
            0.05 <= u1, u2 <= 0.95
"""
module TuberculosisModel

using RadauHP

# Auxiliary data (tuberculosisMain.m)
const β1   = 13.0
const β2   = 13.0
const μ    = 0.0143
const d1   = 0.0
const d2   = 0.0
const k1   = 0.5
const k2   = 1.0
const r1   = 2.0
const r2   = 1.0
const p    = 0.4
const q    = 0.1
const Npop = 30000.0
const βs   = 0.029
const B1   = 50.0
const B2   = 500.0
const λ    = μ * Npop

function dae(sol)
    S  = sol.state[:, 1]
    T  = sol.state[:, 2]
    L1 = sol.state[:, 3]
    L2 = sol.state[:, 4]
    I1 = sol.state[:, 5]
    I2 = sol.state[:, 6]
    u1 = sol.control[:, 1]
    u2 = sol.control[:, 2]

    dS  = λ .- (β1 .* S .* I1 .+ βs .* S .* I2) ./ Npop .- μ .* S
    dT  = u1 .* r1 .* L1 .- μ .* T .+ (1 .- (1 .- u2) .* (p + q)) .* r2 .* I1 .- (β2 .* T .* I1 .+ βs .* T .* I2) ./ Npop
    dL1 = (β1 .* S .* I1 .+ β2 .* T .* I1 .- βs .* L1 .* I2) ./ Npop .- (μ + k1) .* L1 .- u1 .* r1 .* L1 .+ (1 .- u2) .* p .* r2 .* I1
    dL2 = (1 .- u2) .* q .* r2 .* I1 .- (μ + k2) .* L2 .+ βs .* (S .+ L1 .+ T) .* I2 ./ Npop
    dI1 = k1 .* L1 .- (μ + d1) .* I1 .- r2 .* I1
    dI2 = k2 .* L2 .- (μ + d2) .* I2

    # Equality path constraint: total population must equal Npop
    popcons = S .+ T .+ L1 .+ L2 .+ I1 .+ I2 .- Npop
    return hcat(dS, dT, dL1, dL2, dI1, dI2, popcons)
end

function cost(sol)
    u1 = sol.control[:, 1]
    u2 = sol.control[:, 2]
    L2 = sol.state[:, 4]
    I2 = sol.state[:, 6]
    return 0.0, L2 .+ I2 .+ 0.5 .* B1 .* u1 .^ 2 .+ 0.5 .* B2 .* u2 .^ 2
end

function build()
    t0 = 0.0; tf = 5.0
    S0  = 76.0 * Npop / 120.0
    T0  =      Npop / 120.0
    L10 = 36.0 * Npop / 120.0
    L20 =  2.0 * Npop / 120.0
    I10 =  4.0 * Npop / 120.0
    I20 =  1.0 * Npop / 120.0
    Nmin = 0.0; Nmax = Npop

    x0 = [S0, T0, L10, L20, I10, I20]
    # state bounds are nstates × 3 = [initial, path, terminal]
    smin = hcat(x0, fill(Nmin, 6), fill(Nmin, 6))
    smax = hcat(x0, fill(Nmax, 6), fill(Nmax, 6))
    limits = [PhaseLimits(
        time_min = [t0, tf], time_max = [t0, tf],
        state_min = smin,
        state_max = smax,
        control_min = [0.05, 0.05], control_max = [0.95, 0.95],
        path_min = [0.0], path_max = [0.0],
    )]
    guess = [PhaseGuess(
        time = [t0, tf],
        state = [S0 T0 L10 L20 I10 I20; S0 S0 L10 L20 I10 I20],
        control = [0.95 0.95; 0.95 0.95],
    )]
    return OCPProblem(
        name = "Two-Strain-Tuberculosis-Model",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 8, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/tuberculosis_model.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = TuberculosisModel.build()
    res = solve(prob)
    println("="^60)
    println("Example : Two-StrainTuberculosis")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
