"""
    nlp.jl

Assemble and solve the transcribed NLP on a fixed mesh using JuMP + Ipopt.
Single-pass transcription per phase (evaluates `dae`, `cost`, `event` once per phase)
and reuses precomputed `ps.rpm_data`.
"""
module NLP

using JuMP
import Ipopt
import MathOptInterface as MOI
using LinearAlgebra
using SparseArrays
using ForwardDiff

using ..Problem: OCPProblem
using ..Sizes: PhaseSizes
using ..Bounds: NLPBounds

export solve_nlp, NLPResult

const _HESSIAN_APPROXIMATIONS = Dict{Symbol,String}(
    :exact => "exact",
    :limited_memory => "limited-memory",
)
const _RESERVED_IPOPT_OPTIONS = (:tol, :max_iter, :print_level, :sb,
                                 :hessian_approximation)

function _validate_hessian(hessian::Symbol)
    haskey(_HESSIAN_APPROXIMATIONS, hessian) ||
        throw(ArgumentError("unknown hessian setting :$hessian; expected :exact or :limited_memory"))
    return hessian
end

function _validate_ipopt_options(ipopt_options::NamedTuple)
    for key in keys(ipopt_options)
        key in _RESERVED_IPOPT_OPTIONS &&
            throw(ArgumentError("ipopt_options cannot set `$key`; use the dedicated solver keyword"))
    end
    return ipopt_options
end

struct NLPResult
    status::Symbol
    objective::Float64
    x::Vector{Float64}             # unscaled decision variables (NLP layout)
    mult_g::Vector{Float64}        # unscaled multipliers on defect constraints
    iterations::Int
    constraint_violation::Float64
    raw_status::String
    num_variables::Int
    num_constraints::Int
    solve_time_ms::Float64
    multipliers::Union{Nothing,NamedTuple}  # grouped lower/upper duals, physical units
end

function _bound_duals(model, x_tilde, col_scale)
    n = length(x_tilde)
    lower = zeros(n)
    upper = zeros(n)
    @inbounds for k in 1:n
        variable = x_tilde[k]
        scale = col_scale[k]
        if has_lower_bound(variable)
            lower[k] = max(Float64(dual(LowerBoundRef(variable))) / scale, 0.0)
        end
        if has_upper_bound(variable)
            upper[k] = max(-Float64(dual(UpperBoundRef(variable))) / scale, 0.0)
        end
    end
    return lower, upper
end

function _interval_duals(model, constraint, scale::Real=1.0)
    d = Float64(dual(constraint)) / scale
    return max(d, 0.0), max(-d, 0.0)
end

function _extract_multipliers(model, ps::PhaseSizes, bounds::NLPBounds,
                              x_tilde, col_scale, path_cons, path_scales,
                              event_cons, event_scales, duration_lower_cons,
                              duration_upper_cons, link_time_cons, link_cons)
    np = ps.numphases
    variable_lower, variable_upper = _bound_duals(model, x_tilde, col_scale)

    state_lower = Vector{Matrix{Float64}}(undef, np)
    state_upper = Vector{Matrix{Float64}}(undef, np)
    control_lower = Vector{Matrix{Float64}}(undef, np)
    control_upper = Vector{Matrix{Float64}}(undef, np)
    path_lower = Vector{Matrix{Float64}}(undef, np)
    path_upper = Vector{Matrix{Float64}}(undef, np)
    time_lower = Vector{Vector{Float64}}(undef, np)
    time_upper = Vector{Vector{Float64}}(undef, np)
    parameter_lower = Vector{Vector{Float64}}(undef, np)
    parameter_upper = Vector{Vector{Float64}}(undef, np)
    event_lower = Vector{Vector{Float64}}(undef, np)
    event_upper = Vector{Vector{Float64}}(undef, np)
    duration_lower = zeros(np)
    duration_upper = zeros(np)

    for i in 1:np
        idx = bounds.indices[i]
        n = ps.nodes[i]
        ns = ps.nstates[i]
        nc = ps.ncontrols[i]
        npar = ps.nparameters[i]
        npath = ps.npaths[i]
        nev = ps.nevents[i]

        state_lower[i] = copy(reshape(variable_lower[idx.state], n + 1, ns))
        state_upper[i] = copy(reshape(variable_upper[idx.state], n + 1, ns))
        control_lower[i] = nc > 0 ? copy(reshape(variable_lower[idx.control], n, nc)) :
                                     zeros(n, 0)
        control_upper[i] = nc > 0 ? copy(reshape(variable_upper[idx.control], n, nc)) :
                                     zeros(n, 0)
        time_lower[i] = variable_lower[idx.time]
        time_upper[i] = variable_upper[idx.time]
        parameter_lower[i] = variable_lower[idx.parameter]
        parameter_upper[i] = variable_upper[idx.parameter]

        phase_path_lower = zeros(n, npath)
        phase_path_upper = zeros(n, npath)
        for j in 1:npath, k in 1:n
            phase_path_lower[k, j], phase_path_upper[k, j] =
                _interval_duals(model, path_cons[i][k, j], path_scales[i][j])
        end
        path_lower[i] = phase_path_lower
        path_upper[i] = phase_path_upper

        phase_event_lower = zeros(nev)
        phase_event_upper = zeros(nev)
        for j in 1:nev
            phase_event_lower[j], phase_event_upper[j] =
                _interval_duals(model, event_cons[i][j], event_scales[i][j])
        end
        event_lower[i] = phase_event_lower
        event_upper[i] = phase_event_upper

        if duration_lower_cons[i] !== nothing
            duration_lower[i], _ =
                _interval_duals(model, duration_lower_cons[i])
        end
        if duration_upper_cons[i] !== nothing
            _, duration_upper[i] =
                _interval_duals(model, duration_upper_cons[i])
        end
    end

    link_time = zeros(ps.numlinkpairs)
    link_lower = Vector{Vector{Float64}}(undef, ps.numlinkpairs)
    link_upper = Vector{Vector{Float64}}(undef, ps.numlinkpairs)
    for ipair in 1:ps.numlinkpairs
        if link_time_cons[ipair] !== nothing
            link_time[ipair] = Float64(dual(link_time_cons[ipair]))
        end
        count = length(link_cons[ipair])
        lower = zeros(count)
        upper = zeros(count)
        for j in 1:count
            lower[j], upper[j] = _interval_duals(model, link_cons[ipair][j])
        end
        link_lower[ipair] = lower
        link_upper[ipair] = upper
    end

    return (
        state=(lower=state_lower, upper=state_upper),
        control=(lower=control_lower, upper=control_upper),
        path=(lower=path_lower, upper=path_upper),
        time=(lower=time_lower, upper=time_upper),
        parameter=(lower=parameter_lower, upper=parameter_upper),
        event=(lower=event_lower, upper=event_upper),
        duration=(lower=duration_lower, upper=duration_upper),
        linkage=(time=link_time, lower=link_lower, upper=link_upper),
    )
end

"""
    res = solve_nlp(prob, ps, bounds, x0; tol=1e-8, max_iter=3000, print_level=0,
                    hessian=:exact, ipopt_options=NamedTuple())

Build and solve the transcribed NLP on the mesh described by `ps`.
"""
function solve_nlp(prob::OCPProblem, ps::PhaseSizes, bounds::NLPBounds, x0::Vector{Float64};
                   tol::Float64=1e-8, max_iter::Int=3000, print_level::Int=0,
                   hessian::Symbol=:exact,
                   ipopt_options::NamedTuple=NamedTuple())
    _validate_hessian(hessian)
    _validate_ipopt_options(ipopt_options)
    np = ps.numphases
    model = Model(Ipopt.Optimizer)
    set_optimizer_attribute(model, "tol", tol)
    set_optimizer_attribute(model, "max_iter", max_iter)
    set_optimizer_attribute(model, "print_level", print_level)
    set_optimizer_attribute(model, "sb", "yes")
    set_optimizer_attribute(model, "hessian_approximation", _HESSIAN_APPROXIMATIONS[hessian])
    for (key, value) in pairs(ipopt_options)
        set_optimizer_attribute(model, String(key), value)
    end

    # --- Scaling helpers (GPOPS-II gpopsScalesFromBounds.m / gpopsRandomGrd.m) ---
# For a path or event constraint written as c(x,u) <= 0 (lower == upper == 0) the bound-based scale
# degenerates to 1. GPOPS-II instead normalizes such rows by the mean gradient 2-norm sampled on the
# guess trajectory. We evaluate the same row-norm once at the guess midpoint (deterministic, cheap).
function _path_row_scales(prob::OCPProblem, i::Int, X0::AbstractMatrix, U0::AbstractMatrix,
                          t0::Float64, tf::Float64, p::AbstractVector, npath::Int)
    ns = size(X0, 2); nc = size(U0, 2)
    scales = ones(npath)
    npath == 0 && return scales
    L = prob.limits[i]
    kmid = max(1, cld(size(X0, 1), 2))   # midpoint of the guess trajectory as the deterministic sample
    for j in 1:npath
        lo = L.path_min[j]; hi = L.path_max[j]
        bounds_based = max(1.0, isfinite(hi) ? abs(hi) : 0.0, isfinite(lo) ? abs(lo) : 0.0)
        if bounds_based > 1.0 || (isfinite(lo) && lo != 0.0) || (isfinite(hi) && hi != 0.0)
            scales[j] = bounds_based
            continue
        end
        xk = X0[kmid, :]; uk = nc > 0 ? U0[min(kmid, size(U0, 1)), :] : zeros(0)
        tk = t0 + 0.5 * (tf - t0)
        path_j = function (z)
            Xz = reshape(@view(z[1:ns]), 1, ns)
            Uz = nc > 0 ? reshape(@view(z[(ns + 1):(ns + nc)]), 1, nc) : zeros(1, 0)
            out = prob.funcs.dae((time=[tk], state=Xz, control=Uz, parameter=copy(p), phase=i))
            return out[1, ns + j]
        end
        g = try ForwardDiff.gradient(path_j, nc > 0 ? vcat(xk, uk) : vcat(xk)) catch; zeros(ns + nc) end
        nr = norm(g)
        scales[j] = isfinite(nr) && nr > 1e-12 ? 1.0 / nr : 1.0
    end
    return scales
end

function _event_row_scales(prob::OCPProblem, i::Int, x0v::AbstractVector, xfv::AbstractVector,
                           t0::Float64, tf::Float64, p::AbstractVector, nev::Int)
    scales = ones(nev)
    nev == 0 && return scales
    L = prob.limits[i]
    ns = length(x0v)
    for j in 1:nev
        lo = L.event_min[j]; hi = L.event_max[j]
        bounds_based = max(1.0, isfinite(hi) ? abs(hi) : 0.0, isfinite(lo) ? abs(lo) : 0.0)
        if bounds_based > 1.0 || (isfinite(lo) && lo != 0.0) || (isfinite(hi) && hi != 0.0)
            scales[j] = bounds_based
            continue
        end
        event_j = function (z)
            xi = @view(z[1:ns]); xf = @view(z[(ns + 1):(2 * ns)])
            ev = prob.funcs.event((initial=(time=t0, state=xi), terminal=(time=tf, state=xf),
                                  parameter=copy(p), phase=i))
            return ev[j]
        end
        g = try ForwardDiff.gradient(event_j, vcat(x0v, xfv)) catch; zeros(2 * ns) end
        nr = norm(g)
        scales[j] = isfinite(nr) && nr > 1e-12 ? 1.0 / nr : 1.0
    end
    return scales
end

    col_scale = ones(bounds.numvars)
    state_scales = [ones(ps.nstates[i]) for i in 1:np]
    if prob.autoscale
        for i in 1:np
            idx = bounds.indices[i]
            ns = ps.nstates[i]; nc = ps.ncontrols[i]; n = ps.nodes[i]
            X0 = reshape(@view(x0[idx.state]), n + 1, ns)
            for s in 1:ns
                sc = maximum(abs.(@view X0[:, s]))
                if !(isfinite(sc) && sc > 1e-3)
                    span = prob.limits[i].state_max[s, 2] - prob.limits[i].state_min[s, 2]
                    sc = isfinite(span) && span > 0 ? 0.5 * span : 1.0
                end
                sc = clamp(sc, 1e-2, 1e9)
                state_scales[i][s] = sc
                col_scale[(idx.state.start + (s - 1) * (n + 1)):(idx.state.start + s * (n + 1) - 1)] .= sc
            end
            if nc > 0
                U0 = reshape(@view(x0[idx.control]), n, nc)
                for c in 1:nc
                    span = prob.limits[i].control_max[c] - prob.limits[i].control_min[c]
                    sc = max(maximum(abs.(@view U0[:, c])), isfinite(span) && span > 0 ? 0.5 * span : 1.0)
                    sc = clamp(sc, 1e-2, 1e9)
                    col_scale[(idx.control.start + (c - 1) * n):(idx.control.start + c * n - 1)] .= sc
                end
            end
            tsc = clamp(abs(x0[idx.time[2]] - x0[idx.time[1]]), 1.0, 1e7)
            col_scale[idx.time[1]] = tsc
            col_scale[idx.time[2]] = tsc

            # Defect-row scaling (GPOPS-II gpopsScalesFromBounds.m, the commented-out
            # "mean norm of the dynamics gradient" alternative). The state-magnitude scale alone
            # fails when the dynamics contain large rate constants that cancel a small state
            # (e.g. kineticBatchReactor: km1 ~ 5e5 while y5 ~ 1). Take the max of the state scale
            # and the mean Jacobian row-norm of f_s w.r.t. (x,u) sampled on the guess trajectory.
            if nc >= 0 && ns > 0
                U0 = nc > 0 ? reshape(@view(x0[idx.control]), n, nc) : zeros(0, 0)
                t0g = x0[idx.time[1]]; tfg = x0[idx.time[2]]
                pg  = ps.nparameters[i] > 0 ? @view(x0[idx.parameter]) : Float64[]
                for s in 1:ns
                    fscale = state_scales[i][s]
                    for k in 1:n
                        xk = X0[k, :]; uk = nc > 0 ? U0[k, :] : zeros(0); tk = t0g + 0.5 * (tfg - t0g)
                        dyn_s = function (z)
                            Xz = reshape(@view(z[1:ns]), 1, ns)
                            Uz = nc > 0 ? reshape(@view(z[(ns + 1):(ns + nc)]), 1, nc) : zeros(1, 0)
                            out = prob.funcs.dae((time=[tk], state=Xz, control=Uz, parameter=copy(pg), phase=i))
                            return out[1, s]
                        end
                        g = try
                            ForwardDiff.gradient(dyn_s, nc > 0 ? vcat(xk, uk) : vcat(xk))
                        catch
                            # guess point may sit outside the dynamics' domain (e.g. log(p/q) with p/q < 0);
                            # fall back to the state-magnitude scale for this row.
                            zeros(ns + nc)
                        end
                        nr = norm(g)
                        if isfinite(nr) && nr > 0.0
                            fscale = max(fscale, nr)
                        end
                    end
                    state_scales[i][s] = clamp(fscale, 1e-2, 1e9)
                end
            end
        end
    end

    # --- Scaled decision variables in Ipopt, physical expressions for callbacks ---
    @variable(model, x_tilde[1:bounds.numvars])
    @inbounds for k in 1:bounds.numvars
        sc = col_scale[k]
        lb = bounds.var_min[k] / sc
        ub = bounds.var_max[k] / sc
        set_lower_bound(x_tilde[k], lb)
        set_upper_bound(x_tilde[k], ub)
        set_start_value(x_tilde[k], clamp(x0[k] / sc, lb, ub))
    end
    x = [col_scale[k] * x_tilde[k] for k in 1:bounds.numvars]

    # --- Single-pass per-phase transcription (defects + paths + events + cost) ---
    cost_expr = 0.0
    defect_cons   = Any[]
    defect_scales = Float64[]
    path_cons     = Vector{Matrix{Any}}(undef, np)
    path_scales   = Vector{Vector{Float64}}(undef, np)
    event_cons    = Vector{Vector{Any}}(undef, np)
    event_scales  = Vector{Vector{Float64}}(undef, np)
    duration_lower_cons = Any[nothing for _ in 1:np]
    duration_upper_cons = Any[nothing for _ in 1:np]

    for i in 1:np
        idx   = bounds.indices[i]
        L     = prob.limits[i]
        ns    = ps.nstates[i]
        nc    = ps.ncontrols[i]
        npar  = ps.nparameters[i]
        npath = ps.npaths[i]
        nev   = ps.nevents[i]
        n     = ps.nodes[i]
        psd   = ps.rpm_data[i]

        X  = reshape(x[idx.state], n + 1, ns)
        U  = nc > 0 ? reshape(x[idx.control], n, nc) : zeros(0, nc)
        t0 = x[idx.time[1]]
        tf = x[idx.time[2]]
        p  = npar > 0 ? x[idx.parameter] : Float64[]

        # Phase duration constraint (skip if both t0 and tf are fixed)
        t0_fixed = bounds.var_min[idx.time[1]] == bounds.var_max[idx.time[1]]
        tf_fixed = bounds.var_min[idx.time[2]] == bounds.var_max[idx.time[2]]
        if !(t0_fixed && tf_fixed)
            dmin = L.duration_min === nothing ? 0.0 : L.duration_min
            duration_lower_cons[i] = @constraint(model, tf - t0 >= dmin)
            if L.duration_max !== nothing && isfinite(L.duration_max)
                duration_upper_cons[i] = @constraint(model, tf - t0 <= L.duration_max)
            end
        end

        tspan   = tf - t0
        t_radau = tspan .* (psd.Points .+ 1.0) ./ 2.0 .+ t0
        Xr      = X[1:n, :]

        # Evaluate user DAE once for both dynamics and path constraints
        dae_out = prob.funcs.dae((time=t_radau, state=Xr, control=U, parameter=p, phase=i))
        f  = @view dae_out[:, 1:ns]
        DX = psd.D * X

        # 1. Collocation defect constraints
        for s in 1:ns
            sc_s = state_scales[i][s]
            for k in 1:n
                push!(defect_cons, @constraint(model, (DX[k, s] - 0.5 * tspan * f[k, s]) / sc_s == 0.0))
                push!(defect_scales, sc_s)
            end
        end

        # 2. Path constraints (reuse dae_out[:, ns+1:ns+npath])
        path_refs = Matrix{Any}(undef, n, npath)
        psc_vec = ones(npath)
        if npath > 0
            # GPOPS-II: rows with zero bounds are scaled by the guess-trajectory gradient row-norm
            X0g = reshape(@view(x0[idx.state]), n + 1, ns)
            U0g = nc > 0 ? reshape(@view(x0[idx.control]), n, nc) : zeros(0, nc)
            t0g = x0[idx.time[1]]; tfg = x0[idx.time[2]]
            pg  = npar > 0 ? @view(x0[idx.parameter]) : Float64[]
            psc_vec = prob.autoscale ? _path_row_scales(prob, i, X0g, U0g, t0g, tfg, pg, npath) : ones(npath)
            for j in 1:npath
                lo  = L.path_min[j]
                hi  = L.path_max[j]
                psc = psc_vec[j]
                for k in 1:n
                    path_refs[k, j] = @constraint(model,
                        (lo / psc) <= (dae_out[k, ns + j] / psc) <= (hi / psc))
                end
            end
        end
        path_cons[i] = path_refs
        path_scales[i] = psc_vec

        x0v = X[1, :]
        xfv = X[n + 1, :]

        # 3. Boundary event constraints
        event_refs = Vector{Any}(undef, nev)
        esc_vec = ones(nev)
        if nev > 0
            ev = prob.funcs.event((initial=(time=t0, state=x0v), terminal=(time=tf, state=xfv),
                                   parameter=p, phase=i))
            # GPOPS-II: rows with zero bounds are scaled by the guess-trajectory gradient row-norm
            x0g = @view x0[idx.state][1:ns]
            xfg = @view x0[idx.state][(n * ns + 1):((n + 1) * ns)]
            t0g = x0[idx.time[1]]; tfg = x0[idx.time[2]]
            pg  = npar > 0 ? @view(x0[idx.parameter]) : Float64[]
            esc_vec = prob.autoscale ? _event_row_scales(prob, i, x0g, xfg, t0g, tfg, pg, nev) : ones(nev)
            for j in 1:nev
                lo  = L.event_min[j]
                hi  = L.event_max[j]
                esc = esc_vec[j]
                event_refs[j] = @constraint(model,
                    (lo / esc) <= (ev[j] / esc) <= (hi / esc))
            end
        end
        event_cons[i] = event_refs
        event_scales[i] = esc_vec

        # 4. Phase Mayer + Lagrange objective contribution
        Mayer, Lagrange = prob.funcs.cost((
            time=t_radau, state=Xr, control=U, parameter=p, phase=i,
            initial=(time=t0, state=x0v), terminal=(time=tf, state=xfv),
        ))
        cost_expr += Mayer + 0.5 * tspan * sum(psd.Weights .* Lagrange)
    end

    # --- Multi-phase linkage constraints ---
    link_time_cons = Any[nothing for _ in 1:ps.numlinkpairs]
    link_cons = [Any[] for _ in 1:ps.numlinkpairs]
    for ipair in 1:ps.numlinkpairs
        lk = prob.linkages[ipair]
        lp = haskey(lk, :left_phase) ? lk.left_phase : lk.left.phase
        rp = haskey(lk, :right_phase) ? lk.right_phase : lk.right.phase
        idx_l = bounds.indices[lp]
        idx_r = bounds.indices[rp]

        tf_l_fixed = bounds.var_min[idx_l.time[2]] == bounds.var_max[idx_l.time[2]]
        t0_r_fixed = bounds.var_min[idx_r.time[1]] == bounds.var_max[idx_r.time[1]]
        if !(tf_l_fixed && t0_r_fixed)
            link_time_cons[ipair] = @constraint(model,
                x[idx_l.time[2]] - x[idx_r.time[1]] == 0.0)
        end

        if haskey(prob.funcs, :link) && prob.funcs.link !== nothing
            nl = ps.nodes[lp]; nsl = ps.nstates[lp]; npar_l = ps.nparameters[lp]
            nr = ps.nodes[rp]; nsr = ps.nstates[rp]; npar_r = ps.nparameters[rp]
            Xl = reshape(x[idx_l.state], nl + 1, nsl)
            Xr = reshape(x[idx_r.state], nr + 1, nsr)
            sollink = (
                left  = (state = Xl[nl + 1, :], parameter = (npar_l > 0 ? x[idx_l.parameter] : Float64[]),
                         t0 = x[idx_l.time[1]], tf = x[idx_l.time[2]], phase = lp),
                right = (state = Xr[1, :],      parameter = (npar_r > 0 ? x[idx_r.parameter] : Float64[]),
                         t0 = x[idx_r.time[1]], tf = x[idx_r.time[2]], phase = rp),
            )
            lout = prob.funcs.link(sollink)
            for j in eachindex(lk.min)
                push!(link_cons[ipair],
                      @constraint(model, lk.min[j] <= lout[j] <= lk.max[j]))
            end
        end
    end

    @objective(model, Min, cost_expr)
    optimize_start = time_ns()
    optimize!(model)
    solve_time_ms = (time_ns() - optimize_start) / 1e6

    status = _map_status(termination_status(model))
    xval   = value.(x)
    obj    = has_values(model) ? objective_value(model) : NaN
    iters  = try MOI.get(model, MOI.BarrierIterations()) catch; -1 end
    viol   = _constraint_violation(prob, ps, bounds, xval)
    dual_available = has_duals(model)
    mult_g = dual_available ? [dual(defect_cons[k]) / defect_scales[k] for k in eachindex(defect_cons)] : Float64[]
    multipliers = dual_available ?
        _extract_multipliers(model, ps, bounds, x_tilde, col_scale,
                             path_cons, path_scales, event_cons, event_scales,
                             duration_lower_cons, duration_upper_cons,
                             link_time_cons, link_cons) : nothing
    num_constraints = JuMP.num_constraints(model; count_variable_in_set_constraints=false)

    return NLPResult(status, obj, xval, mult_g, iters, viol,
                     string(termination_status(model)), bounds.numvars,
                     num_constraints, solve_time_ms, multipliers)
end

function _map_status(ts)
    s = string(ts)
    # ALMOST_LOCALLY_SOLVED: Ipopt converged to its acceptable_tol (not the tighter tol) -- a
    # perfectly usable solution (constraint violation ~1e-9), common on the last warm-started mesh.
    if s == "LOCALLY_SOLVED" || s == "OPTIMAL" || s == "ALMOST_LOCALLY_SOLVED"
        return :optimal
    elseif s == "LOCALLY_INFEASIBLE" || s == "INFEASIBLE"
        return :infeasible
    elseif s == "ITERATION_LIMIT"
        return :iteration_limit
    else
        return :failed
    end
end

function _constraint_violation(prob, ps, bounds, xval)
    maxv = 0.0
    for i in 1:ps.numphases
        idx  = bounds.indices[i]
        ns   = ps.nstates[i]; nc = ps.ncontrols[i]; npar = ps.nparameters[i]
        n    = ps.nodes[i]
        psd  = ps.rpm_data[i]
        X    = reshape(@view(xval[idx.state]), n + 1, ns)
        U    = nc > 0 ? reshape(@view(xval[idx.control]), n, nc) : zeros(0, nc)
        t0   = xval[idx.time[1]]; tf = xval[idx.time[2]]
        p    = npar > 0 ? xval[idx.parameter] : Float64[]
        tspan = tf - t0
        t_radau = tspan .* (psd.Points .+ 1.0) ./ 2.0 .+ t0
        dae_out = prob.funcs.dae((time=t_radau, state=@view(X[1:n, :]), control=U, parameter=p, phase=i))
        DX = psd.D * X
        @inbounds for s in 1:ns, k in 1:n
            maxv = max(maxv, abs(DX[k, s] - 0.5 * tspan * dae_out[k, s]))
        end
    end
    return maxv
end

end # module
