"""
Goddard Rocket Maximum-Altitude Problem (GPOPS example `goddardRocket`).
Ref: Bryson & Ho, Applied Optimal Control, 1975.
3 phases (Phase 1: maximum thrust -> Phase 2: singular thrust arc with path & event constraint ->
Phase 3: zero-thrust coast to apogee), linked by state & time continuity.
"""
module GoddardRocket

using RadauHP

const h0    = 0.0
const v0    = 0.0
const m0    = 3.0
const mf    = 1.0
const g0    = 32.174
const rho0  = 0.002378
const H     = 23800.0
const csqrd = 3.264 * g0 * H
const c     = sqrt(csqrd)
const Tmax  = 2.0 * m0 * g0
const dragk = 0.7110 * Tmax / csqrd

function dae(sol)
    t = sol.time
    x = sol.state
    h = x[:, 1]
    v = x[:, 2]
    m = x[:, 3]
    T = sol.control[:, 1]
    D = dragk .* (v .^ 2) .* exp.(-h ./ H)
    hdot = v
    vdot = (T .- D) ./ m .- g0
    mdot = -T ./ c
    if sol.phase == 2
        voverc = v ./ c
        xmg    = m .* g0
        term1  = (c^2) .* (1.0 .+ voverc) ./ (H * g0) .- 1.0 .- 2.0 ./ voverc
        term2  = xmg ./ (1.0 .+ 4.0 ./ voverc .+ 2.0 ./ (voverc .^ 2))
        path   = T .- D .- xmg .- term1 .* term2
        return hcat(hdot, vdot, mdot, path)
    else
        return hcat(hdot, vdot, mdot)
    end
end

function cost(sol)
    if sol.phase == 3
        return -sol.terminal.state[1], zeros(size(sol.time))
    else
        return 0.0, zeros(size(sol.time))
    end
end

function event(sol)
    if sol.phase == 2
        xf = sol.terminal.state
        h  = xf[1]; v = xf[2]; m = xf[3]
        D  = dragk * (v^2) * exp(-h / H)
        return [m * g0 - (1.0 + v / c) * D]
    else
        return Float64[]
    end
end

function link(sol)
    return sol.right.state .- sol.left.state
end

function build()
    hmin = 0.0; hmax = 30000.0
    vmin = 1.0; vmax = 1500.0   # v >= 1 in singular phase 2 avoids voverc == 0 division
    mmin = 0.2 * m0; mmax = m0
    tfMin = 0.0; tfMax = 500.0

    lim1 = PhaseLimits(
        time_min = [0.0, 1.0], time_max = [0.0, tfMax],
        state_min = [h0 hmin hmin; v0 0.0 vmin; m0 mmin mmin],
        state_max = [h0 hmax hmax; v0 vmax vmax; m0 mmax mmax],
        control_min = [Tmax], control_max = [Tmax],
        duration_min = 1.0, duration_max = 1000.0,
    )
    lim2 = PhaseLimits(
        time_min = [1.0, 2.0], time_max = [tfMax, tfMax],
        state_min = [hmin hmin hmin; vmin vmin vmin; mmin mmin mmin],
        state_max = [hmax hmax hmax; vmax vmax vmax; mmax mmax mmax],
        control_min = [0.0], control_max = [Tmax],
        path_min = [0.0], path_max = [0.0],
        event_min = [0.0], event_max = [0.0],
        duration_min = 1.0, duration_max = 1000.0,
    )
    lim3 = PhaseLimits(
        time_min = [2.0, 3.0], time_max = [tfMax, tfMax],
        state_min = [hmin hmin hmin; 0.0 0.0 0.0; mmin mmin mf],
        state_max = [hmax hmax hmax; vmax vmax vmax; mmax mmax mf],
        control_min = [0.0], control_max = [0.0],
        duration_min = 1.0, duration_max = 1000.0,
    )

    g1 = PhaseGuess(time=[0.0, 15.0],  state=[h0 v0 m0; 6000.0 800.0 1.8],    control=[Tmax; Tmax;;])
    g2 = PhaseGuess(time=[15.0, 35.0], state=[6000.0 800.0 1.8; 16000.0 700.0 mf], control=[Tmax/2; Tmax/3;;])
    g3 = PhaseGuess(time=[35.0, 65.0], state=[16000.0 700.0 mf; 24000.0 0.0 mf],   control=[0.0; 0.0;;])

    linkages = [
        (left_phase = 1, right_phase = 2, min = [0.0, 0.0, 0.0], max = [0.0, 0.0, 0.0]),
        (left_phase = 2, right_phase = 3, min = [0.0, 0.0, 0.0], max = [0.0, 0.0, 0.0]),
    ]

    return OCPProblem(
        name = "Goddard-Rocket",
        funcs = (dae = dae, cost = cost, event = event, link = link),
        limits = [lim1, lim2, lim3],
        guess = [g1, g2, g3],
        linkages = linkages,
        autoscale = true,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 6, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/goddard_rocket.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = GoddardRocket.build()
    res = solve(prob)
    println("="^60)
    println("Example : GoddardRocket")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
