"""
    guess.jl

Interpolate the user's initial guess onto the LGR points of the current mesh.
Initial-guess interpolation onto the LGR nodes (after GPOPS gpopsGetGuess.m).

Guess is defined on a coarse time grid; we map to reference time τ ∈ [-1,1]
and spline-interpolate states to (nodes+1) LGR points and controls to `nodes`
LGR points.
"""
module Guess

using ..Problem: OCPProblem
using ..Sizes: PhaseSizes
using ..LGR: rpm

export get_guess

"""
    nlpGuess = get_guess(prob, ps, ps_rpm)

Returns a flat vector of length `numvars` (same layout as Bounds) with the
interpolated initial guess.
"""
function get_guess(prob::OCPProblem, ps::PhaseSizes, rpm_data=ps.rpm_data)
    np = ps.numphases
    chunks = Vector{Vector{Float64}}(undef, np)
    for i in 1:np
        g = prob.guess[i]
        ns = ps.nstates[i]
        nc = ps.ncontrols[i]
        npar = ps.nparameters[i]
        n = ps.nodes[i]
        psd = rpm_data[i]

        tGuess = g.time
        xGuess = g.state
        uGuess = g.control
        pGuess = g.parameter

        t0g = tGuess[1]
        tfg = tGuess[end]
        # reference-time coordinates of the guess points
        tauGuess = (tfg - t0g) == 0 ? collect(range(-1, 1, length=length(tGuess))) :
                   2 .* (tGuess .- t0g) ./ (tfg - t0g) .- 1

        # LGR points in reference time (physical == reference within [-1,1] interval)
        tau_pts = psd.Points
        tau_plus_ends = [tau_pts; 1.0]

        xinterp = ns > 0 ? _interp(tauGuess, xGuess, tau_plus_ends) : zeros(0, ns)
        uinterp = nc > 0 ? _interp(tauGuess, uGuess, tau_pts) : zeros(0, nc)

        chunk = vcat(vec(xinterp), vec(uinterp), t0g, tfg, pGuess)
        chunks[i] = chunk
    end
    return reduce(vcat, chunks)
end

# Column-wise spline interpolation (linear fallback for extrapolation).
function _interp(tx::Vector{Float64}, Y::AbstractMatrix, tq::Vector{Float64})
    m = size(Y, 2)
    out = zeros(length(tq), m)
    for j in 1:m
        out[:, j] = _interp1(tx, Y[:, j], tq)
    end
    return out
end

function _interp1(tx::Vector{Float64}, y::Vector{Float64}, tq::Vector{Float64})
    if length(tx) == 1
        return fill(y[1], length(tq))
    end
    # Use cubic (Catmull-Rom-like) via DataInterpolations-free implementation:
    # simple natural cubic spline through (tx, y), linear extrapolation.
    return _spline_eval(tx, y, tq)
end

# Natural cubic spline with linear extrapolation (self-contained).
function _spline_eval(x::Vector{Float64}, y::Vector{Float64}, tq::Vector{Float64})
    n = length(x)
    if n == 2
        # linear
        return [y[1] + (y[2]-y[1])/(x[2]-x[1])*(t-x[1]) for t in tq]
    end
    h = diff(x)
    # solve tridiagonal for second derivatives (natural BC)
    a = zeros(n); b = ones(n); c = zeros(n); d = zeros(n)
    for i in 2:n-1
        a[i] = h[i-1]
        b[i] = 2*(h[i-1]+h[i])
        c[i] = h[i]
        d[i] = 6*((y[i+1]-y[i])/h[i] - (y[i]-y[i-1])/h[i-1])
    end
    M = _thomas(a, b, c, d)
    out = zeros(length(tq))
    for (k, t) in enumerate(tq)
        if t <= x[1]
            out[k] = y[1] + (y[2]-y[1])/h[1]*(t-x[1])
        elseif t >= x[n]
            out[k] = y[n] + (y[n]-y[n-1])/h[n-1]*(t-x[n])
        else
            # find interval
            i = searchsortedlast(x, t)
            i = clamp(i, 1, n-1)
            hi = h[i]
            A = (x[i+1]-t)/hi
            B = (t-x[i])/hi
            out[k] = A*y[i] + B*y[i+1] +
                     ((A^3-A)*M[i] + (B^3-B)*M[i+1])*hi^2/6
        end
    end
    return out
end

function _thomas(a, b, c, d)
    n = length(d)
    cp = zeros(n); dp = zeros(n); x = zeros(n)
    cp[1] = c[1]/b[1]; dp[1] = d[1]/b[1]
    for i in 2:n
        m = b[i] - a[i]*cp[i-1]
        cp[i] = c[i]/m
        dp[i] = (d[i]-a[i]*dp[i-1])/m
    end
    x[n] = dp[n]
    for i in n-1:-1:1
        x[i] = dp[i] - cp[i]*x[i+1]
    end
    return x
end

end # module
