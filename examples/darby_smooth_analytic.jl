"""
Darby Section 4.4.1 Smooth Nonlinear Problem with Closed-Form State, Control, and Costate.
Ref: Darby, C. L., Ph.D. Dissertation, UF, 2011, Section 4.4.1 (Eqs. 4-120 to 4-132);
     Garg et al., Automatica, Vol. 46, No. 11, 2010.

  Minimize  J = 0.5 * ∫₀ᵗᶠ (y(t) + u(t)²) dt,    tf = 5
  subject to
    dy/dt = 2*y + 2*u*sqrt(y)
    y(0) = 2,   y(tf) = 1.

Closed-form exact solution via y(t) = x(t)²:
  [x(t); λ_x(t)] = exp(A*t) * [x0; λ_x0],   A = [1 -1; -1 -1]
  y*(t)   = x(t)²
  λ_y*(t) = λ_x(t) / (2 * x(t))
  u*(t)   = -2 * λ_y*(t) * sqrt(y*(t)) = -λ_x(t).
"""
module DarbySmoothAnalytic

using RadauHP
using LinearAlgebra

const tf_fixed = 5.0
const y0_val   = 2.0
const yf_val   = 1.0

function exact_solution(t_vec::AbstractVector{Float64})
    A   = [1.0 -1.0; -1.0 -1.0]
    B   = exp(A * tf_fixed)
    x0  = sqrt(y0_val)
    xf  = sqrt(yf_val)
    lx0 = (xf - B[1, 1] * x0) / B[1, 2]

    n = length(t_vec)
    y_ex   = zeros(n)
    u_ex   = zeros(n)
    lam_ex = zeros(n)
    for (k, t) in enumerate(t_vec)
        v = exp(A * t) * [x0, lx0]
        xt = v[1]; lxt = v[2]
        y_ex[k]   = xt^2
        u_ex[k]   = -lxt
        lam_ex[k] = lxt / (2.0 * xt)
    end
    vf = exp(A * tf_fixed) * [x0, lx0]
    # Exact optimal cost J* = -0.5 * (x(tf)*λ_x(tf) - x(0)*λ_x(0))
    J_ex = -0.5 * (vf[1] * vf[2] - x0 * lx0)
    return (y = y_ex, u = u_ex, costate = lam_ex, J = J_ex)
end

function dae(sol)
    y = sol.state[:, 1]
    u = sol.control[:, 1]
    ydot = 2.0 .* y .+ 2.0 .* u .* sqrt.(y)
    return reshape(ydot, :, 1)
end

function cost(sol)
    y = sol.state[:, 1]
    u = sol.control[:, 1]
    return 0.0, 0.5 .* (y .+ u .^ 2)
end

function build()
    limits = [PhaseLimits(
        meshPoints = [-1.0, 1.0],
        nodesPerInterval = [16],
        time_min = [0.0, tf_fixed], time_max = [0.0, tf_fixed],
        state_min = [y0_val 1e-6 yf_val],
        state_max = [y0_val 10.0 yf_val],
        control_min = [-10.0], control_max = [10.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, tf_fixed],
        state = [y0_val; yf_val;;],
        control = [-1.0; -1.0;;],
    )]
    return OCPProblem(
        name = "Darby-4.4.1-Smooth-Analytic",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-7, max_refinements = 4, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = DarbySmoothAnalytic.build()
    res  = solve(prob)
    sol  = res.solution[1]
    ex   = DarbySmoothAnalytic.exact_solution(sol.time)
    println("="^60)
    println("Example : DarbySmoothAnalytic (Section 4.4.1)")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost, "  (Exact J* = ", ex.J, ", err = ", abs(res.cost - ex.J), ")")
    println("Max state err   : ", maximum(abs.(sol.state[:, 1] .- ex.y)))
    println("Max control err : ", maximum(abs.(sol.control[1:end-1, 1] .- ex.u[1:end-1])))
    println("Max costate err : ", maximum(abs.(sol.costate[:, 1] .- ex.costate)))
    println("="^60)
end
