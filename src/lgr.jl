"""
    lgr.jl

Legendre-Gauss-Radau (LGR) nodes, quadrature weights, and multi-interval
pseudospectral differentiation (`D`) and integration (`A`) operators.
"""
module LGR

using LinearAlgebra
using SparseArrays

export RPMPhaseData, get_lgr, colloc_d, rpm

"""
    RPMPhaseData

Precomputed Radau pseudospectral operators for one phase on `[-1, 1]`:
- `Points`:           composite LGR collocation points in `[-1, 1)` (length `N`)
- `Weights`:          composite LGR quadrature weights scaled to `[-1, 1]` (length `N`, sum = 2)
- `D`:                sparse `N × (N + 1)` differentiation matrix (`D * X ≈ dX/ds`)
- `A`:                sparse `N × N` block-diagonal integration matrix (`inv(D_seg[:, 2:end])`)
- `seg_row_ranges`:   row range `1:N` of each mesh interval
- `seg_state_ranges`: state row range `1:(N+1)` of each mesh interval (sharing boundary nodes)
- `meshPoints`:       interval breakpoints in `[-1, 1]`
- `nodesPerInterval`: number of LGR nodes in each interval
"""
struct RPMPhaseData
    Points::Vector{Float64}
    Weights::Vector{Float64}
    D::SparseMatrixCSC{Float64,Int}
    A::SparseMatrixCSC{Float64,Int}
    seg_row_ranges::Vector{UnitRange{Int}}
    seg_state_ranges::Vector{UnitRange{Int}}
    meshPoints::Vector{Float64}
    nodesPerInterval::Vector{Int}
end

"""
    (tau, w) = get_lgr(N)

Compute `N` Legendre-Gauss-Radau (LGR) points on `[-1, 1)` (`tau[1] == -1.0`,
`+1.0` excluded) and their quadrature weights `w` (`sum(w) == 2.0`).
"""
function get_lgr(N::Integer)
    n = N - 1
    n1 = N
    x = [-cos(2.0 * pi * k / (2 * n + 1)) for k in 0:n]
    P = zeros(n1, n1 + 1)
    xold = fill(2.0, n1)
    free = 2:n1

    iter = 0
    while iter < 25 && maximum(abs.(x .- xold)) > 4 * eps()
        iter += 1
        copyto!(xold, x)
        @inbounds for j in 0:n1
            P[1, j + 1] = iseven(j) ? 1.0 : -1.0
        end
        @inbounds for i in free
            P[i, 1] = 1.0
            P[i, 2] = x[i]
        end
        @inbounds for k in 2:n1
            c1 = 2 * k - 1
            c2 = k - 1
            invk = 1.0 / k
            for i in free
                P[i, k + 1] = (c1 * x[i] * P[i, k] - c2 * P[i, k - 1]) * invk
            end
        end
        @inbounds for i in free
            xi = xold[i]
            p_n  = P[i, n1]
            p_n1 = P[i, n1 + 1]
            x[i] = xi - ((1.0 - xi) / n1) * (p_n + p_n1) / (p_n - p_n1)
        end
    end

    w = zeros(n1)
    w[1] = 2.0 / (n1 * n1)
    @inbounds for i in free
        p_n = P[i, n1]
        w[i] = (1.0 - x[i]) / (n1 * p_n)^2
    end
    return x, w
end

"""
    D = colloc_d(x)

Compute the `(M - 1) × M` barycentric Lagrange differentiation matrix `D` for nodes `x`
(length `M = N + 1`, where `x[1:N]` are the LGR nodes and `x[M]` is the right endpoint).

Direct Berrut-Trefethen formula:
- Barycentric weights: `w_j = 1 / ∏_{k ≠ j} (x_j - x_k)`
- Off-diagonal (`i ≠ j`): `D[i, j] = (w_j / w_i) / (x_i - x_j)`
- Diagonal (`i == j`):    `D[i, i] = -∑_{j ≠ i} D[i, j]`
"""
function colloc_d(x::AbstractVector{Float64})
    M = length(x)
    N = M - 1
    w = ones(M)
    @inbounds for i in 1:M
        xi = x[i]
        prod_i = 1.0
        for j in 1:M
            if j != i
                prod_i *= (xi - x[j])
            end
        end
        w[i] = 1.0 / prod_i
    end

    D = zeros(N, M)
    @inbounds for i in 1:N
        xi = x[i]
        wi = w[i]
        row_sum = 0.0
        for j in 1:M
            if j != i
                val = (w[j] / wi) / (xi - x[j])
                D[i, j] = val
                row_sum += val
            end
        end
        D[i, i] = -row_sum
    end
    return D
end

"""
    psd = rpm(nodesPerInterval, meshPoints)

Build the composite Radau pseudospectral operators across all intervals in a phase.
"""
function rpm(nodesPerInterval::Vector{Int}, meshPoints::Vector{Float64})
    nint = length(nodesPerInterval)
    @assert length(meshPoints) == nint + 1 "meshPoints must have nintervals + 1 entries"

    total_nodes = sum(nodesPerInterval)
    Points  = Vector{Float64}(undef, total_nodes)
    Weights = Vector{Float64}(undef, total_nodes)
    seg_row_ranges   = Vector{UnitRange{Int}}(undef, nint)
    seg_state_ranges = Vector{UnitRange{Int}}(undef, nint)

    # Pre-count nonzeros for COO sparse assembly of D and A
    nnz_D = sum(n * (n + 1) for n in nodesPerInterval)
    nnz_A = sum(n * n       for n in nodesPerInterval)
    DI = Vector{Int}(undef, nnz_D); DJ = Vector{Int}(undef, nnz_D); DV = Vector{Float64}(undef, nnz_D)
    AI = Vector{Int}(undef, nnz_A); AJ = Vector{Int}(undef, nnz_A); AV = Vector{Float64}(undef, nnz_A)

    rshift = 0
    d_ptr  = 0
    a_ptr  = 0

    for seg in 1:nint
        ni = nodesPerInterval[seg]
        s0 = meshPoints[seg]
        sf = meshPoints[seg + 1]
        ds = sf - s0

        tau, w = get_lgr(ni)
        r_range = (rshift + 1):(rshift + ni)
        s_range = (rshift + 1):(rshift + ni + 1)
        seg_row_ranges[seg]   = r_range
        seg_state_ranges[seg] = s_range

        s_pts = Vector{Float64}(undef, ni + 1)
        @inbounds for k in 1:ni
            sk = 0.5 * ds * (tau[k] + 1.0) + s0
            Points[rshift + k]  = sk
            Weights[rshift + k] = 0.5 * ds * w[k]
            s_pts[k] = sk
        end
        s_pts[ni + 1] = sf

        D_seg = colloc_d(s_pts)                 # ni × (ni + 1)
        A_seg = inv(@view D_seg[:, 2:(ni + 1)]) # ni × ni

        @inbounds for col in 1:(ni + 1), row in 1:ni
            d_ptr += 1
            DI[d_ptr] = rshift + row
            DJ[d_ptr] = rshift + col
            DV[d_ptr] = D_seg[row, col]
        end
        @inbounds for col in 1:ni, row in 1:ni
            a_ptr += 1
            AI[a_ptr] = rshift + row
            AJ[a_ptr] = rshift + col
            AV[a_ptr] = A_seg[row, col]
        end

        rshift += ni
    end

    D = sparse(DI, DJ, DV, total_nodes, total_nodes + 1)
    A = sparse(AI, AJ, AV, total_nodes, total_nodes)
    return RPMPhaseData(Points, Weights, D, A, seg_row_ranges, seg_state_ranges,
                        meshPoints, nodesPerInterval)
end

end # module
