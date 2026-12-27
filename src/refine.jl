"""
    refine.jl

Multi-strategy hp-adaptive mesh refinement engine. Seven strategies share one error
estimator (the `(N_k+1)`-point LGR integration residual) and one p/h decision site; they
differ only in how they (a) decide smooth vs. nonsmooth and (b) place breakpoints when
splitting. Strategy names are validated by `Problem.validate_refinement`.

1. `:hp_curvature_uniform` (default):
   Darby (2011) Sec. 5.3 curvature-ratio p/h criterion (`r_k = κ_max / κ_mean < 2.0`)
   with uniform interval subdivision.
2. `:hp_curvature_cdf`:
   Darby Section 5.3: curvature ratio of the single state `whichstate` with largest
   error, combined with Section 5.3.3 curvature-density CDF breakpoint placement
   (`ρ(τ) = c κ(τ)^(1/3)`, `F(τ_i) = (i-1)/n_k`, Eqs. 5-14 & 5-15).
3. `:hp_curvature_cdf_multistate`:
   Evaluates curvature ratio across ALL state components in the interval and uses
   the state with `max_s (κ_max^(s) / κ_mean^(s))` to drive the p/h decision and CDF
   breakpoint placement. This captures C⁰ velocity/rate corners in cascaded dynamics
   `ḣ = v, v̇ = a(u)`, where position `h` is C¹ smooth and damped by `(1 + v²)^1.5`.
4. `:hp_error_peaks`:
   Darby (2011) Sec. 5.2 Algorithm 1: evaluates both state errors `A^(k)` and path constraint
   violations `B^(k)` (Eq. 5-3) on the finer mesh; uses error-to-mean ratio
   `β_i = e_i / ē < ρ` (Eqs. 5-7 & 5-8) for p/h decision, and subdivides at local
   maxima of `β_i >= ρ` (or at the point of maximum path constraint violation).
5. `:p_then_h_log`:
   Patterson, Hager & Rao (2015), p-then-h adaptive mesh refinement:
   `P_q = ceil(log_{N_q}(e_max/ϵ))`, `Ñ_q = N_q + P_q` (Eq. 4-34); if `Ñ_q <= N_max`,
   p-refine to `Ñ_q`, else split uniformly into `B_q = max(ceil(Ñ_q / N_min), 2)`
   subintervals each with `N_min` collocation points (Eq. 4-35).
6. `:hp_legendre_decay_uniform`:
   Liu, Hager & Rao (2018, IEEE TCST) hp-Legendre adaptive mesh refinement:
   transforms state Lagrange interpolant to orthogonal Legendre basis `P_0...P_{N_k}` (Eq. 13),
   fits exponential decay rate `|â_i| ≈ c 10^(-σ i)` via least squares (Eq. 8); if `σ > σ̄`
   (default `σ̄ = 0.5`), p-refines via `N_k^(M+1) = ceil(N_k + log10(e_k/ϵ)/σ)` (Eq. 33),
   else h-refines into `H_k = ceil(Ñ_k / N_k)` uniform subintervals where
   `Ñ_k = N_k + log10(e_k/ϵ)/σ̄` (Eqs. 34-35), plus Mesh Size Reduction (degree
   reduction & adjacent interval merging) on intervals satisfying `e_k <= ϵ`
   (Section V-C / Fig. 4).
7. `:hp_legendre_decay_cdf`:
   The Liu et al. decay-rate criterion with multi-state max-curvature-density CDF
   breakpoint placement, plus the same degree reduction and interval merging.
"""
module Refine

using LinearAlgebra
using SparseArrays
using ..Problem: OCPProblem, MeshOptions, validate_refinement

using ..Problem: OCPProblem
using ..Sizes: PhaseSizes
using ..Bounds: NLPBounds
using ..LGR: RPMPhaseData, rpm

export refine_mesh, solution_error

"""
    (nodesPerInterval_new, meshPoints_new, phase_converged) =
        refine_mesh(prob, ps, bounds, sol, tol; refinement=prob.mesh.refinement)

Evaluate per-interval errors across all phases and return the updated mesh
`(newNodes, newMesh, phase_converged)` where `phase_converged[i]::Bool` is `true`
when all intervals in phase `i` satisfy `tol`.
"""
function refine_mesh(prob::OCPProblem, ps::PhaseSizes, bounds::NLPBounds,
                     sol::Vector{NamedTuple}, tol::Float64;
                     refinement::Symbol=prob.mesh.refinement)
    strategy = validate_refinement(refinement)
    np = ps.numphases
    newNodes        = Vector{Vector{Int}}(undef, np)
    newMesh         = Vector{Vector{Float64}}(undef, np)
    phase_converged = Vector{Bool}(undef, np)
    for i in 1:np
        newNodes[i], newMesh[i], phase_converged[i] =
            _refine_phase(prob, ps, sol, i, tol, strategy)
    end
    return newNodes, newMesh, phase_converged
end

function _refine_phase(prob::OCPProblem, ps::PhaseSizes, sol::Vector{NamedTuple},
                       iphase::Int, tol::Float64, strategy::Symbol)
    m         = prob.mesh
    nodesMin  = m.min_nodes_per_interval
    nodesMax  = m.max_nodes_per_interval
    split_factor = m.split_factor
    ratio_threshold = m.ratio_threshold

    nodesPerInterval = ps.nodesPerInterval[iphase]
    meshPoints       = ps.meshPoints[iphase]
    numseg           = length(nodesPerInterval)

    relerr, patherr, psd_plus = _solution_and_path_error(prob, ps, sol, iphase)
    s_fine_all = [psd_plus.Points; 1.0]

    newNodes     = Int[]
    newMeshPts   = Float64[-1.0]
    seg_conv_idx = Int[]      # original seg index for each newly pushed interval (0 if refined)
    modified     = false
    state_beta   = 1.0 .+ vec(maximum(abs.(sol[iphase].state), dims=1))

    for seg in 1:numseg
        s_range     = psd_plus.seg_state_ranges[seg]
        r_range     = psd_plus.seg_row_ranges[seg]
        intervalErr = @view relerr[s_range, :]
        segPathErr  = size(patherr, 2) > 0 ? @view(patherr[r_range, :]) : zeros(0, 0)

        nodesCurr = nodesPerInterval[seg]
        s0        = meshPoints[seg]
        sf        = meshPoints[seg + 1]

        max_state_err = maximum(intervalErr)
        max_path_err  = isempty(segPathErr) ? 0.0 : maximum(segPathErr)
        # Darby Algorithm 1 (Section 5.2) checks both state and path constraint errors;
        # Section 5.3 algorithms check state integration errors.
        maxerr = (strategy == :hp_error_peaks) ? max(max_state_err, max_path_err) : max_state_err

        if maxerr <= tol
            if (strategy == :hp_legendre_decay_uniform ||
                strategy == :hp_legendre_decay_cdf) && modified
                cur_s_range = ps.rpm_data[iphase].seg_state_ranges[seg]
                t_seg = @view sol[iphase].time[cur_s_range]
                Y_seg = @view sol[iphase].state[cur_s_range, :]
                red_nodes = _legendre_reduce_degree(t_seg, Y_seg, state_beta, tol, nodesMin, nodesCurr)
                push!(newNodes, red_nodes)
                push!(newMeshPts, sf)
                push!(seg_conv_idx, seg)
            else
                push!(newNodes, nodesCurr)
                push!(newMeshPts, sf)
                push!(seg_conv_idx, seg)
            end
            continue
        end

        modified = true
        if !isfinite(maxerr) || maxerr <= 0.0
            maxerr = 10.0 * tol
        end
        logdiff     = max(0, ceil(Int, log10(maxerr / tol)))
        numbreaks   = max(2, ceil(Int, split_factor * logdiff))
        globalnodes = clamp(nodesCurr + logdiff, nodesMin, nodesMax)

        if strategy == :hp_legendre_decay_uniform || strategy == :hp_legendre_decay_cdf
            # ---- Liu, Hager & Rao (2018, IEEE TCST) Section V: hp-Legendre (+ optional CDF) ----
            cur_s_range = ps.rpm_data[iphase].seg_state_ranges[seg]
            t_seg       = @view sol[iphase].time[cur_s_range]
            Y_seg       = @view sol[iphase].state[cur_s_range, :]
            U_seg       = @view sol[iphase].control[ps.rpm_data[iphase].seg_row_ranges[seg], :]
            whichstate  = argmax(vec(maximum(intervalErr, dims=1)))
            sigma_bar   = 0.50
            sigma       = _legendre_decay_rate(t_seg, Y_seg, whichstate, state_beta, tol,
                                              m.legendre_control_decay ? U_seg : zeros(0, 0))
            log10_ratio = log10(maxerr / tol)

            if sigma > sigma_bar && nodesCurr < nodesMax
                # Section V-A Eq. (33): smooth -> p-refinement
                N_next = ceil(Int, nodesCurr + log10_ratio / sigma)
                if N_next <= nodesMax
                    push!(newNodes, clamp(N_next, nodesCurr + 1, nodesMax))
                    push!(newMeshPts, sf)
                    push!(seg_conv_idx, 0)
                else
                    Hk = max(2, ceil(Int, N_next / nodesCurr))
                    sub_breaks = collect(range(s0, sf, length=Hk + 1))
                    for k in 1:Hk
                        push!(newNodes, nodesCurr)
                        push!(newMeshPts, sub_breaks[k + 1])
                        push!(seg_conv_idx, 0)
                    end
                end
            else
                # Section V-B Eqs. (34)-(35): nonsmooth -> h-refinement
                N_tilde = nodesCurr + log10_ratio / sigma_bar
                Hk      = max(2, ceil(Int, N_tilde / nodesCurr))
                if strategy == :hp_legendre_decay_cdf
                    # Hybrid: use multi-state max curvature-ratio CDF to place the Hk breakpoints
                    curv, tau_grid, kappa_vec = _curvature_profile(t_seg, @view(Y_seg[:, whichstate]))
                    for s_idx in 1:size(Y_seg, 2)
                        c_s, tg_s, kv_s = _curvature_profile(t_seg, @view(Y_seg[:, s_idx]))
                        if c_s > curv
                            curv = c_s; tau_grid = tg_s; kappa_vec = kv_s
                        end
                    end
                    sub_breaks = _curvature_cdf_breaks(s0, sf, tau_grid, kappa_vec, Hk)
                else
                    sub_breaks = collect(range(s0, sf, length=Hk + 1))
                end
                for k in 1:Hk
                    push!(newNodes, nodesCurr)
                    push!(newMeshPts, sub_breaks[k + 1])
                    push!(seg_conv_idx, 0)
                end
            end
        elseif strategy == :p_then_h_log
            # ---- Patterson, Hager & Rao (2015): p-then-h Adaptive Mesh Refinement ----
            Pq = max(1, ceil(Int, log(maxerr / tol) / log(max(nodesCurr, 2))))   # Eq. (4-34)
            N_tilde = nodesCurr + Pq
            if N_tilde <= nodesMax
                # p-refinement: increase polynomial degree within current interval
                push!(newNodes, N_tilde)
                push!(newMeshPts, sf)
            else
                # h-refinement: split into Bq subintervals of degree N_min (Eq. 4-35)
                Bq = max(ceil(Int, N_tilde / nodesMin), 2)
                sub_breaks = collect(range(s0, sf, length=Bq + 1))
                for k in 1:Bq
                    push!(newNodes, nodesMin)
                    push!(newMeshPts, sub_breaks[k + 1])
                end
            end
        elseif strategy == :hp_error_peaks
            # ---- Section 5.2: hp-Mesh Refinement Algorithm 1 ----
            # If path constraint violation dominates, subdivide at max path violation point
            if max_path_err > tol && max_path_err >= max_state_err
                which_p  = argmax(vec(maximum(segPathErr, dims=1)))
                p_col    = @view segPathErr[:, which_p]
                s_seg_r  = @view psd_plus.Points[r_range]
                sub_breaks = _error_peak_breaks(s0, sf, s_seg_r, p_col, ratio_threshold)
                nb = length(sub_breaks) - 1
                sub_nodes = clamp(max(nodesMin, ceil(Int, nodesCurr / nb)), nodesMin, nodesMax)
                for k in 1:nb
                    push!(newNodes, sub_nodes)
                    push!(newMeshPts, sub_breaks[k + 1])
                end
            else
                # State error dominates: compute β_i = e_i / ē (Eqs. 5-6 to 5-8)
                whichstate = argmax(vec(maximum(intervalErr, dims=1)))
                e_col      = @view intervalErr[:, whichstate]
                e_mean     = sum(e_col) / max(length(e_col), 1)
                beta_max   = e_mean > 1e-15 ? (maximum(e_col) / e_mean) : 1.0

                if nodesCurr < nodesMax && (beta_max < ratio_threshold || nodesCurr <= nodesMin)
                    # All β_i < ρ -> p-refinement: increase polynomial degree
                    push!(newNodes, globalnodes)
                    push!(newMeshPts, sf)
                else
                    # Some β_i >= ρ or at nodesMax -> h-refinement at local maxima of β >= ρ
                    s_seg = @view s_fine_all[s_range]
                    sub_breaks = _error_peak_breaks(s0, sf, s_seg, e_col, ratio_threshold)
                    nb = length(sub_breaks) - 1
                    sub_nodes = clamp(max(nodesMin, ceil(Int, nodesCurr / nb)), nodesMin, nodesMax)
                    for k in 1:nb
                        push!(newNodes, sub_nodes)
                        push!(newMeshPts, sub_breaks[k + 1])
                    end
                end
            end
        else
            # ---- Section 5.3: hp-Mesh Refinement Algorithm 2 ----
            whichstate  = argmax(vec(maximum(intervalErr, dims=1)))
            cur_s_range = ps.rpm_data[iphase].seg_state_ranges[seg]
            t_seg       = @view sol[iphase].time[cur_s_range]
            x_seg       = @view sol[iphase].state[cur_s_range, whichstate]
            curv, tau_grid, kappa_vec = _curvature_profile(t_seg, x_seg)
            if strategy == :hp_curvature_cdf_multistate
                # Enhanced: scan all state components so C⁰ velocity/rate corners are captured
                # even when integral error is largest on the C¹ position state.
                for s_idx in 1:size(sol[iphase].state, 2)
                    c_s, tg_s, kv_s = _curvature_profile(t_seg, @view(sol[iphase].state[cur_s_range, s_idx]))
                    if c_s > curv
                        curv = c_s; tau_grid = tg_s; kappa_vec = kv_s
                    end
                end
            end

            if nodesCurr < nodesMax && (curv < ratio_threshold || nodesCurr <= nodesMin)
                # p-refinement: increase polynomial degree in this interval
                push!(newNodes, globalnodes)
                push!(newMeshPts, sf)
            else
                # h-refinement: uniform curvature-ratio strategy vs curvature-density CDF
                sub_breaks = (strategy == :hp_curvature_cdf ||
                              strategy == :hp_curvature_cdf_multistate) ?
                    _curvature_cdf_breaks(s0, sf, tau_grid, kappa_vec, numbreaks) :
                    collect(range(s0, sf, length=numbreaks + 1))
                sub_nodes = clamp(max(nodesMin, ceil(Int, nodesCurr / numbreaks)), nodesMin, nodesMax)
                for k in 1:numbreaks
                    push!(newNodes, sub_nodes)
                    push!(newMeshPts, sub_breaks[k + 1])
                end
            end
        end
    end

    if !modified
        return copy(nodesPerInterval), copy(meshPoints), true
    else
        if strategy == :hp_legendre_decay_uniform || strategy == :hp_legendre_decay_cdf
            newNodes, newMeshPts = _legendre_merge_intervals(
                newNodes, newMeshPts, seg_conv_idx, ps, sol, iphase, state_beta, tol, nodesMin
            )
        end
        return newNodes, newMeshPts, false
    end
end

"""
    relerr = solution_error(prob, ps, sol, iphase)

Estimate relative state approximation error on a validation mesh with `nodesPerInterval .+ 1`
LGR points per interval using segment-wise barycentric interpolation and integration.
"""
function solution_error(prob::OCPProblem, ps::PhaseSizes, sol::Vector{NamedTuple}, iphase::Int)
    relerr, _, _ = _solution_and_path_error(prob, ps, sol, iphase)
    return relerr
end

function _solution_and_path_error(prob::OCPProblem, ps::PhaseSizes,
                                  sol::Vector{NamedTuple}, iphase::Int)
    i     = iphase
    ns    = ps.nstates[i]
    nc    = ps.ncontrols[i]
    npath = ps.npaths[i]
    psd   = ps.rpm_data[i]

    nodesPlus = ps.nodesPerInterval[i] .+ 1
    psd_plus  = rpm(nodesPlus, ps.meshPoints[i])
    npts_fine = length(psd_plus.Points)

    t0    = sol[i].t0
    tf    = sol[i].tf
    tspan = tf - t0

    t_cur = sol[i].time
    X_cur = sol[i].state
    U_cur = sol[i].control

    t_fine = tspan .* ([psd_plus.Points; 1.0] .+ 1.0) ./ 2.0 .+ t0
    X_fine = zeros(npts_fine + 1, ns)
    U_fine = zeros(npts_fine, nc)

    # Segment-wise barycentric interpolation
    numseg = length(ps.nodesPerInterval[i])
    for seg in 1:numseg
        sr_cur  = psd.seg_state_ranges[seg]
        rr_cur  = psd.seg_row_ranges[seg]
        sr_fine = psd_plus.seg_state_ranges[seg]
        rr_fine = psd_plus.seg_row_ranges[seg]

        # State: N_k+1 support points (the shared breakpoint IS a state variable) -> N_k-degree interpolant.
        t_seg_s = @view t_cur[sr_cur]
        t_q_s   = @view t_fine[sr_fine]
        for s in 1:ns
            _barylag!(view(X_fine, sr_fine, s), t_seg_s, @view(X_cur[sr_cur, s]), t_q_s)
        end

        # Control: ONLY the N_k real LGR points of this interval (seg_row_ranges = rows 1:N_k, no τ=+1
        # row). This matches Patterson Eq. (4-27) and GPOPS-II gpopsMeshAnalysisHP1.m line 97 and keeps
        # the (N_k+1)-point error estimate free of any terminal-control extrapolation error. Do not
        # extend this to include the breakpoint control value.
        t_seg_u = @view t_cur[rr_cur]
        t_q_u   = @view t_fine[rr_fine]
        for c in 1:nc
            _barylag!(view(U_fine, rr_fine, c), t_seg_u, @view(U_cur[rr_cur, c]), t_q_u)
        end
    end

    # Evaluate DAE at the npts_fine LGR points
    solnew  = (time=@view(t_fine[1:npts_fine]), state=@view(X_fine[1:npts_fine, :]),
               control=U_fine, parameter=sol[i].parameter, phase=i)
    dae_out = prob.funcs.dae(solnew)
    oderhs  = (0.5 * tspan) .* @view(dae_out[:, 1:ns])

    # Segment-wise integration: X_int = X_seg_start + A_seg * oderhs_seg
    A_int = psd_plus.A * oderhs
    integratedRHS = similar(X_fine)
    integratedRHS[1, :] = @view X_fine[1, :]
    for seg in 1:numseg
        rr = psd_plus.seg_row_ranges[seg]
        x0_seg_row = rr.start
        @inbounds for s in 1:ns
            x0_val = X_fine[x0_seg_row, s]
            for r in rr
                integratedRHS[r + 1, s] = x0_val + A_int[r, s]
            end
        end
    end

    unscaled   = abs.(integratedRHS .- X_fine)
    stateScale = vec(maximum(abs.(X_cur), dims=1))
    relerr     = unscaled ./ (1.0 .+ stateScale')

    # Path constraint violation B^(k) on finer mesh points (Darby Section 5.1 Eq. 5-3)
    patherr = zeros(npts_fine, npath)
    if npath > 0
        L = prob.limits[i]
        @inbounds for j in 1:npath
            lo = L.path_min[j]
            hi = L.path_max[j]
            psc = 1.0 + max(isfinite(lo) ? abs(lo) : 0.0, isfinite(hi) ? abs(hi) : 0.0)
            for r in 1:npts_fine
                val = dae_out[r, ns + j]
                viol = val > hi ? (val - hi) : (val < lo ? (lo - val) : 0.0)
                patherr[r, j] = viol / psc
            end
        end
    end

    return relerr, patherr, psd_plus
end

# Darby Section 5.2.2 (Fig. 5-1): subdivide at local maxima of β >= ρ (with minimum spacing guard)
function _error_peak_breaks(s0::Float64, sf::Float64, s_pts::AbstractVector{Float64},
                            e_vec::AbstractVector{Float64}, ratio_threshold::Float64)
    L = length(e_vec)
    e_mean = sum(e_vec) / max(L, 1)
    if L < 3 || e_mean <= 1e-15
        return [s0, 0.5 * (s0 + sf), sf]
    end
    min_gap = 0.20 * (sf - s0)
    peaks = Float64[]

    for k in 2:(L - 1)
        beta_k = e_vec[k] / e_mean
        if beta_k >= ratio_threshold && e_vec[k] >= e_vec[k - 1] && e_vec[k] >= e_vec[k + 1]
            cand = s_pts[k]
            if (cand - s0 >= min_gap) && (sf - cand >= min_gap)
                if isempty(peaks) || (cand - peaks[end] >= min_gap)
                    push!(peaks, cand)
                end
            end
        end
    end

    # If no interior peak satisfied spacing (e.g. peak at boundary or reached nodesMax), split at max interior point or midpoint
    if isempty(peaks)
        k_max = argmax(e_vec)
        cand  = clamp(s_pts[k_max], s0 + min_gap, sf - min_gap)
        push!(peaks, cand)
    end
    return vcat(s0, peaks, sf)
end

# Curvature profile κ(τ) and ratio max(κ)/mean(κ) on a 200-point grid (Darby Eq. 5-10 & 5-11)
function _curvature_profile(t::AbstractVector{Float64}, x::AbstractVector{Float64})
    n = length(t)
    if n < 3 || t[end] <= t[1]
        return 0.0, [-1.0, 1.0], [1.0, 1.0]
    end
    Nfine  = 200
    t_grid = collect(range(t[1], t[end], length=Nfine + 1))
    h_step = (t[end] - t[1]) / Nfine
    x_step = Vector{Float64}(undef, Nfine + 1)
    _barylag!(x_step, t, x, t_grid)

    kappa = Vector{Float64}(undef, Nfine - 1)
    @inbounds for k in 2:Nfine
        dx  = (x_step[k + 1] - x_step[k - 1]) / (2.0 * h_step)
        ddx = (x_step[k + 1] - 2.0 * x_step[k] + x_step[k - 1]) / (h_step * h_step)
        kappa[k - 1] = abs(ddx) / (1.0 + dx * dx)^1.5
    end
    mean_k = sum(kappa) / length(kappa)
    ratio  = mean_k < 1e-14 ? 0.0 : (maximum(kappa) / mean_k)
    tau_k  = collect(range(-1.0, 1.0, length=Nfine - 1))
    return ratio, tau_k, kappa
end

# Curvature-density CDF breakpoint placement F(τ_i) = (i-1)/numbreaks (Darby Section 5.3.3 Eqs. 5-14 & 5-15)
# Blended with a 40% uniform density floor so every subinterval has width >= 40% of uniform width.
function _curvature_cdf_breaks(s0::Float64, sf::Float64, tau_k::Vector{Float64},
                               kappa::Vector{Float64}, numbreaks::Int)
    m = length(kappa)
    if m < 4 || maximum(kappa) < 1e-14
        return collect(range(s0, sf, length=numbreaks + 1))
    end
    rho = kappa .^ (1.0 / 3.0)
    rho_mean = sum(rho) / m
    rho = 0.60 .* rho .+ 0.40 * rho_mean

    cdf = zeros(m)
    @inbounds for i in 2:m
        cdf[i] = cdf[i - 1] + 0.5 * (rho[i - 1] + rho[i]) * (tau_k[i] - tau_k[i - 1])
    end
    total = cdf[end]
    if total <= 0.0
        return collect(range(s0, sf, length=numbreaks + 1))
    end
    cdf ./= total

    breaks = Vector{Float64}(undef, numbreaks + 1)
    breaks[1]   = s0
    breaks[end] = sf
    for k in 1:(numbreaks - 1)
        target = k / numbreaks
        idx = clamp(searchsortedlast(cdf, target), 1, m - 1)
        denom = cdf[idx + 1] - cdf[idx]
        frac  = denom > 1e-14 ? (target - cdf[idx]) / denom : 0.0
        tau_val = tau_k[idx] + frac * (tau_k[idx + 1] - tau_k[idx])
        breaks[k + 1] = 0.5 * (sf - s0) * (tau_val + 1.0) + s0
    end
    return breaks
end

# In-place 1D barycentric Lagrange interpolation
function _barylag!(out::AbstractVector{Float64}, t::AbstractVector{Float64},
                   y::AbstractVector{Float64}, tq::AbstractVector{Float64})
    M = length(t)
    w = ones(M)
    @inbounds for i in 1:M
        ti = t[i]
        p = 1.0
        for j in 1:M
            if j != i
                p *= (ti - t[j])
            end
        end
        w[i] = 1.0 / p
    end

    @inbounds for k in eachindex(tq)
        x = tq[k]
        hit = 0
        for i in 1:M
            if abs(x - t[i]) <= 2 * eps(max(1.0, abs(x)))
                hit = i
                break
            end
        end
        if hit != 0
            out[k] = y[hit]
        else
            num = 0.0
            den = 0.0
            for i in 1:M
                c = w[i] / (x - t[i])
                num += c * y[i]
                den += c
            end
            out[k] = num / den
        end
    end
    return out
end

# ---------------------------------------------------------------------------
# Liu, Hager & Rao (2018, IEEE TCST) hp-Legendre Mesh Refinement Helpers
# ---------------------------------------------------------------------------

# Evaluate (N+1)×(N+1) Legendre polynomial matrix P_{m, j+1} = P_j(ξ_m) on ξ ∈ [-1, 1]
function _legendre_matrix(xi::AbstractVector{Float64})
    M = length(xi)
    N = M - 1
    P = ones(Float64, M, M)
    if N >= 1
        @inbounds for m in 1:M
            P[m, 2] = xi[m]
        end
    end
    @inbounds for j in 1:(N - 1)
        inv_jp1 = 1.0 / (j + 1)
        two_jp1 = 2 * j + 1
        for m in 1:M
            P[m, j + 2] = ((two_jp1 * xi[m]) * P[m, j + 1] - j * P[m, j]) * inv_jp1
        end
    end
    return P
end

# Least-squares slope of log10(|a_i|/β) vs index i over the UPPER-HALF spectrum i ∈ [⌈N/2⌉, N].
# PSOPT hp_refine.cxx: fitting only the asymptotic high-frequency tail avoids biasing σ by the
# low-order coefficients that carry the macroscopic shape (and by even/odd alternating zeros).
function _legendre_tail_slope(A_col::AbstractVector, beta::Float64, N::Int)
    # Upper-half spectrum needs >= 3 tail points for a meaningful slope; below that fall back to the
    # full spectrum i ∈ [1, N] (which is the original Liu 2018 fit). Without this guard a perfectly
    # smooth cycloid at N=4 (2 tail points) gets misclassified as nonsmooth and is wrongly split.
    k0 = N >= 6 ? cld(N, 2) : 1
    n  = N - k0 + 1
    n < 2 && return 1.0
    i_mean = k0 - 1 + 0.5 * (n + 1)          # mean of k0..N
    denom = 0.0
    for i in k0:N
        d = i - i_mean; denom += d * d
    end
    denom <= 0.0 && return 1.0
    y_log = Vector{Float64}(undef, n)
    for (q, i) in enumerate(k0:N)
        y_log[q] = log10(max(abs(A_col[i + 1]) / beta, 1e-16))
    end
    y_mean = sum(y_log) / n
    numer = 0.0
    for (q, i) in enumerate(k0:N)
        numer += (i - i_mean) * (y_log[q] - y_mean)
    end
    return max(0.0, -numer / denom)
end

# Compute Legendre coefficient exponential decay rate σ (Eqs. 8 & 13 of Liu, Hager & Rao 2018).
# PSOPT hp_refine.cxx enhancement: the CONTROL must be examined too. When the Hamiltonian is linear
# in u the solution is bang-bang and the states (being integrals of the control) read as smooth over a
# short interval while the control jumps; judging from the states alone p-refines a switching interval
# and the error stalls. We return min(σ_states, σ_controls).
function _legendre_decay_rate(t_seg::AbstractVector{Float64}, Y_seg::AbstractMatrix{Float64},
                              whichstate::Int, state_beta::Vector{Float64}, tol::Float64,
                              U_seg::AbstractMatrix{Float64})
    M = length(t_seg)
    N = M - 1
    if N < 2 || t_seg[end] <= t_seg[1]
        return 0.0
    end
    xi = @. 2.0 * (t_seg - t_seg[1]) / (t_seg[end] - t_seg[1]) - 1.0
    P  = _legendre_matrix(xi)
    A_hat = P \ Y_seg   # (N+1) × ny matrix of Legendre coefficients (Eq. 13)

    sigma_min = Inf
    ny = size(Y_seg, 2)
    for s in 1:ny
        beta_s = state_beta[s]
        # Skip state components that are constant to within tolerance on this interval
        max_nonconst = maximum(abs, @view A_hat[2:end, s]) / beta_s
        if max_nonconst <= 0.1 * tol
            continue
        end
        sigma_s = _legendre_tail_slope(@view(A_hat[:, s]), beta_s, N)
        if sigma_s < sigma_min
            sigma_min = sigma_s
        end
    end

    # Control decay rate on the N_k LGR points (no terminal point; control is not collocated at τ=+1)
    nc = size(U_seg, 2)
    if nc > 0 && size(U_seg, 1) == N
        xi_u = @. 2.0 * (t_seg[1:end-1] - t_seg[1]) / (t_seg[end] - t_seg[1]) - 1.0
        P_u  = _legendre_matrix(xi_u)
        A_u  = P_u \ U_seg             # N × nc
        for c in 1:nc
            beta_c = 1.0 + maximum(abs, @view U_seg[:, c])
            max_nonconst = maximum(abs, @view A_u[2:end, c]) / beta_c
            if max_nonconst <= 0.1 * tol
                continue
            end
            sigma_c = _legendre_tail_slope(@view(A_u[:, c]), beta_c, N - 1)
            if sigma_c < sigma_min
                sigma_min = sigma_c
            end
        end
    end

    return isfinite(sigma_min) ? sigma_min : 1.0
end

# Section V-C (Liu 2015 Section 4.3.4 Eqs. 37-38): Reduce polynomial degree when high-order terms <= tol
function _legendre_reduce_degree(t_seg::AbstractVector{Float64}, Y_seg::AbstractMatrix{Float64},
                                 state_beta::Vector{Float64}, tol::Float64,
                                 nodesMin::Int, nodesCurr::Int)
    M = length(t_seg)
    N = M - 1
    if nodesCurr <= nodesMin || t_seg[end] <= t_seg[1]
        return nodesCurr
    end
    xi = @. 2.0 * (t_seg - t_seg[1]) / (t_seg[end] - t_seg[1]) - 1.0
    V0 = [xi[m]^l for m in 1:M, l in 0:N]
    B  = V0 \ Y_seg   # (N+1) × ny power series coefficients around midpoint (Eq. 37)

    ny = size(Y_seg, 2)
    req_deg = nodesMin
    for s in 1:ny
        beta_s = state_beta[s]
        deg_s  = nodesMin
        for l in N:-1:nodesMin
            if abs(B[l + 1, s]) / beta_s > tol
                deg_s = l
                break
            end
        end
        if deg_s > req_deg
            req_deg = deg_s
        end
    end
    return clamp(req_deg, nodesMin, nodesCurr)
end

# Section V-C (Liu 2015 Section 4.3.5 Eqs. 39-47): Merge adjacent converged intervals with matching polynomial
function _legendre_merge_intervals(newNodes::Vector{Int}, newMeshPts::Vector{Float64},
                                   seg_conv_idx::Vector{Int}, ps::PhaseSizes,
                                   sol::Vector{NamedTuple}, iphase::Int,
                                   state_beta::Vector{Float64}, tol::Float64, nodesMin::Int)
    K = length(newNodes)
    if K < 2
        return newNodes, newMeshPts
    end
    mergedNodes = Int[]
    mergedPts   = Float64[newMeshPts[1]]
    ny          = size(sol[iphase].state, 2)

    k = 1
    while k <= K
        if k < K && seg_conv_idx[k] > 0 && seg_conv_idx[k + 1] > 0 && newNodes[k] == newNodes[k + 1]
            seg_L = seg_conv_idx[k]
            seg_R = seg_conv_idx[k + 1]
            Nk_L  = ps.nodesPerInterval[iphase][seg_L]
            Nk_R  = ps.nodesPerInterval[iphase][seg_R]
            if Nk_L == Nk_R
                r_L = ps.rpm_data[iphase].seg_state_ranges[seg_L]
                r_R = ps.rpm_data[iphase].seg_state_ranges[seg_R]
                t_L = @view sol[iphase].time[r_L]
                t_R = @view sol[iphase].time[r_R]
                Y_L = @view sol[iphase].state[r_L, :]
                Y_R = @view sol[iphase].state[r_R, :]
                h_L = 0.5 * (t_L[end] - t_L[1])
                h_R = 0.5 * (t_R[end] - t_R[1])
                if h_L > 0.0 && h_R > 0.0
                    M_pts = Nk_L + 1
                    xi_L  = @. 2.0 * (t_L - t_L[1]) / (t_L[end] - t_L[1]) - 1.0
                    xi_R  = @. 2.0 * (t_R - t_R[1]) / (t_R[end] - t_R[1]) - 1.0
                    V_minus = [(xi_L[m] - 1.0)^l for m in 1:M_pts, l in 0:Nk_L]
                    V_plus  = [(xi_R[m] + 1.0)^l for m in 1:M_pts, l in 0:Nk_R]
                    C_L   = V_minus \ Y_L
                    C_R   = V_plus  \ Y_R
                    h_bar = min(h_L, h_R)
                    can_merge = true
                    for s in 1:ny
                        diff_sum = 0.0
                        for l in 0:Nk_L
                            b_L = C_L[l + 1, s] * (h_bar / h_L)^l
                            b_R = C_R[l + 1, s] * (h_bar / h_R)^l
                            diff_sum += (2.0^l) * abs(b_L - b_R)
                        end
                        if diff_sum / state_beta[s] >= tol
                            can_merge = false
                            break
                        end
                    end
                    if can_merge
                        push!(mergedNodes, newNodes[k])
                        push!(mergedPts, newMeshPts[k + 2])
                        k += 2
                        continue
                    end
                end
            end
        end
        push!(mergedNodes, newNodes[k])
        push!(mergedPts, newMeshPts[k + 1])
        k += 1
    end
    return mergedNodes, mergedPts
end

end # module
