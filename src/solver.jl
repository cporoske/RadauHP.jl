"""
    solver.jl

High-level solve driver: build initial mesh, transcribe, solve NLP,
run hp-adaptive mesh refinement with warm-starting, and recover PMP costates & Hamiltonian.
"""
module Solver

import CommonSolve: solve

using ..Problem: OCPProblem, PhaseGuess, validate_refinement
using ..Sizes: PhaseSizes, get_sizes
using ..Bounds: NLPBounds, get_bounds
using ..Guess: get_guess
using ..NLP: solve_nlp, NLPResult
using ..Refine: refine_mesh, solution_error

export solve, SolveResult

struct SolveResult
    status::Symbol
    cost::Float64
    solution::Vector{NamedTuple}
    nlp::NLPResult
    mesh_history::Vector{NamedTuple}
    num_meshes::Int
    converged::Bool
end

function _default_mesh(prob::OCPProblem)
    np = length(prob.limits)
    nodesPerInterval = Vector{Vector{Int}}(undef, np)
    meshPoints       = Vector{Vector{Float64}}(undef, np)
    for i in 1:np
        L = prob.limits[i]
        if !isempty(L.meshPoints) && !isempty(L.nodesPerInterval)
            meshPoints[i]       = copy(L.meshPoints)
            nodesPerInterval[i] = copy(L.nodesPerInterval)
        elseif !isempty(L.nodesPerInterval)
            nodesPerInterval[i] = copy(L.nodesPerInterval)
            meshPoints[i]       = collect(range(-1.0, 1.0, length=length(L.nodesPerInterval) + 1))
        elseif !isempty(L.meshPoints)
            meshPoints[i]       = copy(L.meshPoints)
            nodesPerInterval[i] = fill(20, length(L.meshPoints) - 1)
        else
            meshPoints[i]       = [-1.0, 1.0]
            nodesPerInterval[i] = [20]
        end
    end
    return nodesPerInterval, meshPoints
end

"""
    res = solve(prob; tol=1e-8, max_iter=3000, verbose=false,
                max_mesh_iter=nothing, initial_nodes=nothing, warm_start=nothing,
                mesh_refinement=nothing)

Solve the optimal control problem `prob` with hp-adaptive mesh refinement.
This method extends `CommonSolve.solve`.

The returned `costate` is the PMP multiplier λ for the minimization
convention `H = L + λᵀf`, and `Hamiltonian` is that `H`.
At the LGR nodes `λ_j = μ_j / w_j`, where `w_j` are the Radau weights
and `μ_j` are the defect multipliers.
"""
function solve(prob::OCPProblem; tol::Float64=1e-8, max_iter::Int=3000,
               verbose::Bool=false, max_mesh_iter::Union{Nothing,Int}=nothing,
               initial_nodes::Union{Nothing,Int}=nothing,
               warm_start::Any=nothing,
               mesh_refinement::Union{Nothing,Symbol}=nothing)
    nodesPerInterval, meshPoints = _default_mesh(prob)
    if initial_nodes !== nothing
        for i in eachindex(nodesPerInterval)
            nodesPerInterval[i] = [initial_nodes]
            meshPoints[i]       = [-1.0, 1.0]
        end
    end
    meshTol  = prob.mesh.tolerance
    meshIter = max_mesh_iter === nothing ? prob.mesh.max_refinements : max_mesh_iter
    refinement = validate_refinement(
        mesh_refinement === nothing ? prob.mesh.refinement : mesh_refinement)

    cur_prob = warm_start === nothing ? prob : _prob_with_solution_guess(prob, warm_start)
    history  = NamedTuple[]
    igrid    = 1

    ps     = get_sizes(cur_prob, nodesPerInterval, meshPoints)
    bounds = get_bounds(cur_prob, ps)
    res    = _solve_with_ps(cur_prob, ps, bounds; tol=tol, max_iter=max_iter, verbose=verbose)
    push!(history, (iter=igrid, nodes=copy(ps.nodes), intervals=length.(nodesPerInterval),
                    npi=deepcopy(nodesPerInterval), mesh_points=deepcopy(meshPoints),
                    status=res.status, cost=res.cost, maxerr=_mesh_maxerr(cur_prob, ps, res)))
    mesh_converged = false

    while !mesh_converged && igrid <= meshIter
        newNodes, newMesh, phase_converged =
            refine_mesh(cur_prob, ps, bounds, res.solution, meshTol; refinement=refinement)
        mesh_converged = all(phase_converged)
        if sum(sum.(newNodes)) > 2000
            @warn "Mesh refinement hit node cap (2000); stopping"
            break
        end
        if !mesh_converged
            igrid += 1
            nodesPerInterval = newNodes
            meshPoints       = newMesh
            if res.status == :optimal
                cur_prob = _prob_with_solution_guess(cur_prob, res.solution)
            end
            ps     = get_sizes(cur_prob, nodesPerInterval, meshPoints)
            bounds = get_bounds(cur_prob, ps)
            res    = _solve_with_ps(cur_prob, ps, bounds; tol=tol, max_iter=max_iter, verbose=verbose)
            push!(history, (iter=igrid, nodes=copy(ps.nodes), intervals=length.(nodesPerInterval),
                            npi=deepcopy(nodesPerInterval), mesh_points=deepcopy(meshPoints),
                            status=res.status, cost=res.cost, maxerr=_mesh_maxerr(cur_prob, ps, res)))
        end
    end

    return SolveResult(res.status, res.cost, res.solution, res.nlp, history, igrid, mesh_converged)
end

function _solve_with_ps(prob::OCPProblem, ps::PhaseSizes, bounds::NLPBounds;
                        tol::Float64, max_iter::Int, verbose::Bool)
    x0  = get_guess(prob, ps)
    res = solve_nlp(prob, ps, bounds, x0; tol=tol, max_iter=max_iter,
                    print_level=verbose ? 5 : 0)
    sol = _extract_solution(prob, ps, bounds, res)
    return SolveResult(res.status, res.objective, sol, res, NamedTuple[], 1, res.status == :optimal)
end

function _prob_with_solution_guess(prob::OCPProblem, sol_or_res)
    sol_vec = sol_or_res isa SolveResult ? sol_or_res.solution : sol_or_res
    new_guess = [
        PhaseGuess(
            time      = collect(Float64, s.time),
            state     = Matrix{Float64}(s.state),
            control   = Matrix{Float64}(s.control),
            parameter = collect(Float64, s.parameter),
        )
        for s in sol_vec
    ]
    return OCPProblem(
        name        = prob.name,
        funcs       = prob.funcs,
        limits      = prob.limits,
        guess       = new_guess,
        mesh        = prob.mesh,
        derivatives = prob.derivatives,
        autoscale   = prob.autoscale,
        linkages    = prob.linkages,
    )
end

function _mesh_maxerr(prob::OCPProblem, ps::PhaseSizes, res::SolveResult)
    try
        return maximum(maximum(solution_error(prob, ps, res.solution, i)) for i in 1:ps.numphases)
    catch
        return res.nlp.constraint_violation
    end
end

function _extract_solution(prob::OCPProblem, ps::PhaseSizes, bounds::NLPBounds, res::NLPResult)
    np   = ps.numphases
    out  = Vector{NamedTuple}(undef, np)
    x    = res.x
    mult = res.mult_g
    mshift = 0

    for i in 1:np
        idx  = bounds.indices[i]
        ns   = ps.nstates[i]; nc = ps.ncontrols[i]; npar = ps.nparameters[i]; n = ps.nodes[i]
        psd  = ps.rpm_data[i]
        X    = reshape(@view(x[idx.state]), n + 1, ns)
        U    = nc > 0 ? reshape(@view(x[idx.control]), n, nc) : zeros(0, nc)
        t0   = x[idx.time[1]]; tf = x[idx.time[2]]
        p    = npar > 0 ? x[idx.parameter] : Float64[]
        t_all = (tf - t0) .* ([psd.Points; 1.0] .+ 1.0) ./ 2.0 .+ t0
        # Terminal control at τ=+1 is NOT an NLP variable (non-collocated point). A zero-order
        # hold of the last LGR value is wrong whenever the final interval straddles
        # a switch. Following GPOPS-II (gpopsSolutionRPMD.m) we instead
        # extrapolate the final interval's own N_k LGR points to τ=+1 and clamp to the control bounds
        # so the reported value can never overshoot the physical limits (Runge overshoot guard).
        if nc > 0
            nlast  = ps.nodesPerInterval[i][end]
            r_last = psd.seg_row_ranges[end]
            tau_last = @view psd.Points[r_last]
            u_end = zeros(1, nc)
            for c in 1:nc
                # Lagrange basis evaluated at τ=+1 on the final interval's N_k LGR points (barycentric-free form)
                num = 0.0
                for (k, r) in enumerate(r_last)
                    w = 1.0
                    for (l, rl) in enumerate(r_last)
                        l == k && continue
                        w *= (1.0 - tau_last[l]) / (tau_last[k] - tau_last[l])
                    end
                    num += w * U[r, c]
                end
                lo = prob.limits[i].control_min[c]; hi = prob.limits[i].control_max[c]
                u_end[1, c] = isfinite(lo) || isfinite(hi) ? clamp(num, lo, hi) : num
            end
            Utot = vcat(U, u_end)
        else
            Utot = zeros(0, nc)
        end

        # PMP Costate recovery at LGR nodes & terminal boundary
        costate = zeros(n + 1, ns)
        if length(mult) >= mshift + n * ns
            multiplier_block = reshape(@view(mult[(mshift + 1):(mshift + n * ns)]), n, ns)
            mshift += n * ns
            costate_nodes    = (1.0 ./ psd.Weights) .* multiplier_block
            costate_terminal = reshape(Vector(psd.D[:, end])' * multiplier_block, 1, ns)
            costate          = vcat(costate_nodes, costate_terminal)
        end

        # Evaluate cost & DAE on LGR nodes to compute Hamiltonian & path trajectories
        solcost_r = (time=@view(t_all[1:n]), state=@view(X[1:n, :]), control=U, parameter=p, phase=i,
                     initial=(time=t_all[1], state=X[1, :]),
                     terminal=(time=t_all[end], state=X[end, :]))
        Mayer, Lag_r = prob.funcs.cost(solcost_r)
        Lagrange     = vcat(Vector{Float64}(Lag_r), Float64(Lag_r[end]))
        dae_r        = prob.funcs.dae((time=@view(t_all[1:n]), state=@view(X[1:n, :]),
                                       control=U, parameter=p, phase=i))
        dae_out      = vcat(Matrix{Float64}(dae_r), Matrix{Float64}(@view dae_r[end:end, :]))
        f            = @view dae_out[:, 1:ns]
        npath        = ps.npaths[i]
        path_traj    = npath > 0 ? Matrix{Float64}(@view dae_out[:, (ns + 1):(ns + npath)]) : zeros(n + 1, 0)
        Hamiltonian  = Lagrange .+ vec(sum(costate .* f, dims=2))

        out[i] = (time=t_all, state=Matrix{Float64}(X), control=Utot, path=path_traj,
                  parameter=Vector{Float64}(p), t0=t0, tf=tf,
                  costate=costate, Hamiltonian=Hamiltonian, Mayer=Float64(Mayer))
    end
    return out
end

end # module
