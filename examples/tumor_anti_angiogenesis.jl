"""
Tumor Anti-Angiogenesis Problem (GPOPS example `tumorAntiAngiogenesis`).
Ref: Ledzewicz & Schattler, Optimal Control Applications and Methods, Vol. 29, 2008, pp. 41-57.
"""
module TumorAntiAngiogenesis

using RadauHP

const zeta = 0.084
const b    = 5.85
const d    = 0.00873
const G    = 0.15
const mu   = 0.02
const a    = 75.0
const A    = 15.0

function dae(sol)
    p = sol.state[:, 1]
    q = sol.state[:, 2]
    u = sol.control[:, 1]
    pdot = -zeta .* p .* log.(p ./ q)
    qdot = q .* (b .- (mu .+ d .* (p .^ (2.0 / 3.0)) .+ G .* u))
    ydot = u
    return hcat(pdot, qdot, ydot)
end

function cost(sol)
    return sol.terminal.state[1], zeros(size(sol.time))
end

function build()
    pMax = ((b - mu) / d)^(3.0 / 2.0)
    pMin = 0.1; qMax = pMax; qMin = pMin
    p0 = pMax / 2.0; q0 = qMax / 4.0; y0 = 0.0
    limits = [PhaseLimits(
        meshPoints = [-1.0, 1.0],
        nodesPerInterval = [10],
        time_min = [0.0, 0.1], time_max = [0.0, 5.0],
        state_min = [p0 pMin pMin; q0 qMin qMin; y0 0.0 0.0],
        state_max = [p0 pMax pMax; q0 qMax qMax; y0 A   A],
        control_min = [0.0], control_max = [a],
    )]
    guess = [PhaseGuess(
        time = [0.0, 1.2],
        state = [p0 q0 y0; p0*0.8 q0*1.2 A],
        control = [a; a;;],
    )]
    return OCPProblem(
        name = "Tumor-Anti-angiogenesis-Problem",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 6, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/tumor_anti_angiogenesis.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = TumorAntiAngiogenesis.build()
    res = solve(prob)
    println("="^60)
    println("Example : TumorAntiAngiogenesis")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
