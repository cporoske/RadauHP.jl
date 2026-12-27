"""
Multiple-Stage Launch Vehicle Ascent Problem (GPOPS example `launch`, Delta III).
Ref: Rao, Benson, Darby, Patterson, Francolin, Sanders, Huntington,
     ACM TOMS, Vol. 37, No. 2, Article 22, 2010 (Algorithm 902: GPOPS).

4 phases (SRB 1-6 + First Stage -> SRB 7-9 + First Stage -> First Stage -> Second Stage),
7 states per phase (3D ECI position r, velocity v, mass m), 3 controls (unit thrust direction u),
1 path constraint per phase (u'u == 1), 3 stage-jettison linkage constraints,
and 5 terminal orbital-element event constraints in Phase 4.
"""
module Launch

using RadauHP
using LinearAlgebra

const earthRadius        = 6378145.0
const gravParam          = 3.986012e14
const initialMass        = 301454.0
const earthRotRate       = 7.29211585e-5
const seaLevelDensity    = 1.225
const densityScaleHeight = 7200.0
const g0_si              = 9.80665

# Canonical scales (verbatim from launchMain.m)
const scale_length = earthRadius
const scale_speed  = sqrt(gravParam / scale_length)
const scale_time   = scale_length / scale_speed
const scale_acc    = scale_speed / scale_time
const scale_mass   = initialMass
const scale_force  = scale_mass * scale_acc
const scale_area   = scale_length^2
const scale_volume = scale_area * scale_length
const scale_dens   = scale_mass / scale_volume
const scale_mu     = scale_acc * scale_length^2

const omega = earthRotRate * scale_time
const omega_matrix = omega .* [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0]
const mu   = gravParam / scale_mu
const cd   = 0.5
const sa   = 4.0 * pi / scale_area
const rho0 = seaLevelDensity / scale_dens
const H    = densityScaleHeight / scale_length
const Re   = earthRadius / scale_length
const g0   = g0_si / scale_acc

const bt_srb    = 75.2 / scale_time
const bt_first  = 261.0 / scale_time
const bt_second = 700.0 / scale_time

const t0 = 0.0 / scale_time
const t1 = 75.2 / scale_time
const t2 = 150.4 / scale_time
const t3 = 261.0 / scale_time
const t4 = 961.0 / scale_time

const m_tot_srb     = 19290.0 / scale_mass
const m_prop_srb    = 17010.0 / scale_mass
const m_dry_srb     = m_tot_srb - m_prop_srb
const m_tot_first   = 104380.0 / scale_mass
const m_prop_first  = 95550.0 / scale_mass
const m_dry_first   = m_tot_first - m_prop_first
const m_tot_second  = 19300.0 / scale_mass
const m_prop_second = 16820.0 / scale_mass
const m_dry_second  = m_tot_second - m_prop_second
const m_payload     = 4164.0 / scale_mass

const thrust_srb    = 628500.0 / scale_force
const thrust_first  = 1083100.0 / scale_force
const thrust_second = 110094.0 / scale_force
const mdot_srb      = m_prop_srb / bt_srb
const ISP_srb       = thrust_srb / (g0 * mdot_srb)
const mdot_first    = m_prop_first / bt_first
const ISP_first     = thrust_first / (g0 * mdot_first)
const mdot_second   = m_prop_second / bt_second
const ISP_second    = thrust_second / (g0 * mdot_second)

const m10 = m_payload + m_tot_second + m_tot_first + 9 * m_tot_srb
const m1f = m10 - (6 * mdot_srb + mdot_first) * t1
const m20 = m1f - 6 * m_dry_srb
const m2f = m20 - (3 * mdot_srb + mdot_first) * (t2 - t1)
const m30 = m2f - 3 * m_dry_srb
const m3f = m30 - mdot_first * (t3 - t2)
const m40 = m3f - m_dry_first
const m4f = m_payload

const af   = 24361140.0 / scale_length
const ef   = 0.7308
const incf = 28.5 * pi / 180.0
const Omf  = 269.8 * pi / 180.0
const omf  = 130.5 * pi / 180.0

function launchoe2rv(oe, mu_val)
    a, e, inc, Om, om, nu = oe
    p = a * (1.0 - e * e)
    r = p / (1.0 + e * cos(nu))
    rv = [r * cos(nu), r * sin(nu), 0.0]
    vv = sqrt(mu_val / p) .* [-sin(nu), e + cos(nu), 0.0]
    cO = cos(Om); sO = sin(Om)
    co = cos(om); so = sin(om)
    ci = cos(inc); si = sin(inc)
    R = [
        cO*co - sO*so*ci  -cO*so - sO*co*ci   sO*si;
        sO*co + cO*so*ci  -sO*so + cO*co*ci  -cO*si;
        so*si              co*si              ci
    ]
    return R * rv, R * vv
end

function launchrv2oe(rv, vv, mu_val)
    rx, ry, rz = rv[1], rv[2], rv[3]
    vx, vy, vz = vv[1], vv[2], vv[3]
    # h = r x v
    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    # n = K x h = [-hy, hx, 0]
    nx = -hy
    ny = hx
    n  = sqrt(nx^2 + ny^2 + 1e-16)
    h2 = hx^2 + hy^2 + hz^2
    hm = sqrt(h2 + 1e-16)
    v2 = vx^2 + vy^2 + vz^2
    r  = sqrt(rx^2 + ry^2 + rz^2)
    rdotv = rx*vx + ry*vy + rz*vz
    ex = (1.0 / mu_val) * ((v2 - mu_val / r) * rx - rdotv * vx)
    ey = (1.0 / mu_val) * ((v2 - mu_val / r) * ry - rdotv * vy)
    ez = (1.0 / mu_val) * ((v2 - mu_val / r) * rz - rdotv * vz)
    p  = h2 / mu_val
    e  = sqrt(ex^2 + ey^2 + ez^2 + 1e-16)
    a  = p / (1.0 - e * e)
    inc = atan(sqrt(hx^2 + hy^2 + 1e-16), hz)
    Om  = 1.5 * pi + atan(nx, -ny)
    e_par  = (nx * ex + ny * ey) / n
    e_perp = ((-hz * hx) * ex + (-hz * hy) * ey + (hx^2 + hy^2) * ez) / (hm * n)
    om = atan(e_perp, e_par)
    return [a, e, inc, Om, om]
end

function dae(sol)
    t = sol.time
    x = sol.state
    u = sol.control
    iphase = sol.phase

    r1 = x[:, 1]; r2 = x[:, 2]; r3 = x[:, 3]
    v1 = x[:, 4]; v2 = x[:, 5]; v3 = x[:, 6]
    m  = x[:, 7]

    rad = sqrt.(r1 .^ 2 .+ r2 .^ 2 .+ r3 .^ 2)
    # omegacrossr = [-omega*r2, omega*r1, 0]
    vrel1 = v1 .+ omega .* r2
    vrel2 = v2 .- omega .* r1
    vrel3 = v3
    speedrel = sqrt.(vrel1 .^ 2 .+ vrel2 .^ 2 .+ vrel3 .^ 2 .+ 1e-16)

    altitude = rad .- Re
    alt_pos = [ocp_ifelse_lt(a_val, 0.0, 0.0, a_val) for a_val in altitude]
    rho = rho0 .* exp.(-alt_pos ./ H)
    bcspeed = (rho ./ (2.0 .* m)) .* (sa * cd) .* speedrel

    Drag1 = -bcspeed .* vrel1
    Drag2 = -bcspeed .* vrel2
    Drag3 = -bcspeed .* vrel3

    muoverradcubed = mu ./ (rad .^ 3)
    grav1 = -muoverradcubed .* r1
    grav2 = -muoverradcubed .* r2
    grav3 = -muoverradcubed .* r3

    if iphase == 1
        T_srb = 6.0 * thrust_srb
        T_tot = T_srb + thrust_first
        mdot_val = -(T_srb / (g0 * ISP_srb) + thrust_first / (g0 * ISP_first))
    elseif iphase == 2
        T_srb = 3.0 * thrust_srb
        T_tot = T_srb + thrust_first
        mdot_val = -(T_srb / (g0 * ISP_srb) + thrust_first / (g0 * ISP_first))
    elseif iphase == 3
        T_tot = thrust_first
        mdot_val = -thrust_first / (g0 * ISP_first)
    else
        T_tot = thrust_second
        mdot_val = -thrust_second / (g0 * ISP_second)
    end

    Toverm = T_tot ./ m
    vdot1 = Toverm .* u[:, 1] .+ Drag1 .+ grav1
    vdot2 = Toverm .* u[:, 2] .+ Drag2 .+ grav2
    vdot3 = Toverm .* u[:, 3] .+ Drag3 .+ grav3
    mdot_vec = fill(mdot_val, length(t))
    path = u[:, 1] .^ 2 .+ u[:, 2] .^ 2 .+ u[:, 3] .^ 2
    return hcat(v1, v2, v3, vdot1, vdot2, vdot3, mdot_vec, path)
end

function cost(sol)
    if sol.phase == 4
        return -sol.terminal.state[7], zeros(size(sol.time))
    else
        return 0.0, zeros(size(sol.time))
    end
end

function event(sol)
    if sol.phase == 4
        xf = sol.terminal.state
        return launchrv2oe(xf[1:3], xf[4:6], mu)
    else
        return Float64[]
    end
end

function link(sol)
    return sol.right.state .- sol.left.state
end

function build()
    lat0 = 28.5 * pi / 180.0
    r0 = [Re * cos(lat0), 0.0, Re * sin(lat0)]
    v0 = omega_matrix * r0
    rout, vout = launchoe2rv([af, ef, incf, Omf, omf, 0.0], mu)

    rmin = -2.0 * Re; rmax = 2.0 * Re
    vmin = -10000.0 / scale_speed; vmax = -vmin

    function phase_lim(t_a, t_b, t_b_max, s1_0, m_lo, m_hi, is_p1, is_p4)
        smin = [
            (is_p1 ? r0[1] : rmin) rmin rmin;
            (is_p1 ? r0[2] : rmin) rmin rmin;
            (is_p1 ? r0[3] : rmin) rmin rmin;
            (is_p1 ? v0[1] : vmin) vmin vmin;
            (is_p1 ? v0[2] : vmin) vmin vmin;
            (is_p1 ? v0[3] : vmin) vmin vmin;
            (is_p1 ? m10   : m_lo) m_lo m_lo
        ]
        smax = [
            (is_p1 ? r0[1] : rmax) rmax rmax;
            (is_p1 ? r0[2] : rmax) rmax rmax;
            (is_p1 ? r0[3] : rmax) rmax rmax;
            (is_p1 ? v0[1] : vmax) vmax vmax;
            (is_p1 ? v0[2] : vmax) vmax vmax;
            (is_p1 ? v0[3] : vmax) vmax vmax;
            (is_p1 ? m10   : m_hi) m_hi m_hi
        ]
        return PhaseLimits(
            meshPoints = [-1.0, 1.0],
            nodesPerInterval = [8],
            time_min = [t_a, t_b], time_max = [t_a, t_b_max],
            state_min = smin, state_max = smax,
            control_min = [-1.0, -1.0, -1.0], control_max = [1.0, 1.0, 1.0],
            path_min = [1.0], path_max = [1.0],
            event_min = is_p4 ? [af, ef, incf, Omf, omf] : Float64[],
            event_max = is_p4 ? [af, ef, incf, Omf, omf] : Float64[],
        )
    end

    lim1 = phase_lim(t0, t1, t1, r0, m1f, m10, true,  false)
    lim2 = phase_lim(t1, t2, t2, r0, m2f, m20, false, false)
    lim3 = phase_lim(t2, t3, t3, rout, m3f, m30, false, false)
    lim4 = phase_lim(t3, t3, t4, rout, m4f, m40, false, true)

    # Exact initial guess from launchMain.m (constant r0,v0 in phases 1-2, rout,vout in phases 3-4)
    g1 = PhaseGuess(time=[t0, t1],
        state=vcat(hcat(r0', v0', m10), hcat(r0', v0', m1f)),
        control=[0.0 1.0 0.0; 0.0 1.0 0.0])
    g2 = PhaseGuess(time=[t1, t2],
        state=vcat(hcat(r0', v0', m20), hcat(r0', v0', m2f)),
        control=[0.0 1.0 0.0; 0.0 1.0 0.0])
    g3 = PhaseGuess(time=[t2, t3],
        state=vcat(hcat(rout', vout', m30), hcat(rout', vout', m3f)),
        control=[0.0 1.0 0.0; 0.0 1.0 0.0])
    g4 = PhaseGuess(time=[t3, t4],
        state=vcat(hcat(rout', vout', m40), hcat(rout', vout', m4f)),
        control=[0.0 1.0 0.0; 0.0 1.0 0.0])

    linkages = [
        (left_phase = 1, right_phase = 2, min = [0.0,0.0,0.0,0.0,0.0,0.0,-6*m_dry_srb], max = [0.0,0.0,0.0,0.0,0.0,0.0,-6*m_dry_srb]),
        (left_phase = 2, right_phase = 3, min = [0.0,0.0,0.0,0.0,0.0,0.0,-3*m_dry_srb], max = [0.0,0.0,0.0,0.0,0.0,0.0,-3*m_dry_srb]),
        (left_phase = 3, right_phase = 4, min = [0.0,0.0,0.0,0.0,0.0,0.0,-m_dry_first], max = [0.0,0.0,0.0,0.0,0.0,0.0,-m_dry_first]),
    ]

    return OCPProblem(
        name = "Launch-Vehicle-Ascent",
        funcs = (dae = dae, cost = cost, event = event, link = link),
        limits = [lim1, lim2, lim3, lim4],
        guess = [g1, g2, g3, g4],
        linkages = linkages,
        mesh = MeshOptions(tolerance = 1e-5, max_refinements = 4, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/launch.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = Launch.build()
    res = solve(prob)
    println("="^60)
    println("Example : Launch")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
