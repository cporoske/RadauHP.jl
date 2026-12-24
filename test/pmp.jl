using LinearAlgebra

# Return the LGR data and the costates implied by the NLP defect multipliers for
# a one-phase problem solved on a single interval.
function pmp_single_interval_data(res)
    @assert length(res.solution) == 1
    sol = only(res.solution)
    n = length(sol.time) - 1
    ns = size(sol.state, 2)
    @assert length(res.nlp.mult_g) == n * ns

    psd = RadauHP.LGR.rpm([n], [-1.0, 1.0])
    w = psd.Weights
    D = Matrix(psd.D)
    mu = reshape(res.nlp.mult_g, n, ns)
    lam = mu ./ w
    lam_terminal = vec(transpose(D[:, end]) * mu)
    return (; sol, n, ns, w, D, mu, lam, lam_terminal)
end

@testset "PMP costate mapping and optimality conditions" begin
    @testset "DarbySmoothAnalytic: closed-form state, control, and costate" begin
        prob = DarbySmoothAnalytic.build()
        res = solve(prob; tol=1e-12, initial_nodes=32, max_mesh_iter=0, max_iter=3000)
        @test res.status == :optimal

        d = pmp_single_interval_data(res)
        @test d.n == 32
        sol = d.sol
        T = sol.tf - sol.t0
        X = sol.state[:, 1]
        U = sol.control[1:d.n, 1]
        lam = d.lam[:, 1]
        mu = d.mu[:, 1]
        exact = DarbySmoothAnalytic.exact_solution(sol.time)

        @test abs(res.cost - exact.J) < 1e-9
        @test maximum(abs.(X .- exact.y)) < 1e-5
        @test maximum(abs.(U .- exact.u[1:d.n])) < 1e-4
        @test maximum(abs.(lam .- exact.costate[1:d.n])) < 1e-4
        @test abs(d.lam_terminal[1] - exact.costate[end]) < 1e-7

        # Regression for the sign of the transformed-adjoint map.
        @test maximum(abs.(sol.costate[1:d.n, :] .- d.lam)) < 1e-12
        @test maximum(abs.(sol.costate[end, :] .- d.lam_terminal)) < 1e-12

        Hu = U .+ 2 .* lam .* sqrt.(X[1:d.n])
        H = 0.5 .* (X[1:d.n] .+ U .^ 2) .+
            lam .* (2 .* X[1:d.n] .+ 2 .* U .* sqrt.(X[1:d.n]))
        @test maximum(abs.(Hu)) < 1e-8
        @test maximum(abs.(sol.Hamiltonian[1:d.n] .- H)) < 1e-8
        @test maximum(H) - minimum(H) < 1e-3

        # Full interior state and control KKT residuals.
        residual_x = [
            (T / 2) * d.w[j] * 0.5 - dot(d.D[:, j], mu) +
            (T / 2) * mu[j] * (2 + U[j] / sqrt(X[j]))
            for j in 1:d.n
        ]
        residual_u = (T / 2) .* (d.w .* U .+ mu .* (2 .* sqrt.(X[1:d.n])))
        @test maximum(abs.(residual_x[2:d.n])) < 1e-8
        @test maximum(abs.(residual_u)) < 1e-8
    end

    @testset "DubinsMotivating: free-time transversality on an active control bound" begin
        prob = DubinsMotivating.build()
        res = solve(prob; tol=1e-10, initial_nodes=24, max_mesh_iter=0, max_iter=3000)
        @test res.status == :optimal

        d = pmp_single_interval_data(res)
        sol = d.sol
        X = sol.state[1:d.n, :]
        U = sol.control[1:d.n, :]
        f = hcat(cos.(X[:, 3]), sin.(X[:, 3]), U[:, 1])
        H = vec(sum(d.lam .* f, dims=2))

        @test abs(sol.tf - 2 * pi) < 1e-6
        @test maximum(abs.(U[:, 1] .- 1.0)) < 1e-6
        @test maximum(abs.(sol.costate[1:d.n, :] .- d.lam)) < 1e-12
        @test maximum(abs.(sol.Hamiltonian[1:d.n] .- H)) < 1e-8
        # Mayer time objective, free final time: H = -1; u = 1 is at its upper
        # bound, so minimization requires H_u = lambda_theta <= 0.
        @test maximum(abs.(H .+ 1.0)) < 1e-6
        @test maximum(H) - minimum(H) < 1e-6
        @test maximum(d.lam[:, 3]) < -0.1
    end

    @testset "Brachistochrone: free-time transversality with interior control" begin
        prob = Brachistochrone.build()
        res = solve(prob; tol=1e-10, initial_nodes=32, max_mesh_iter=0, max_iter=3000)
        @test res.status == :optimal

        d = pmp_single_interval_data(res)
        sol = d.sol
        X = sol.state[1:d.n, :]
        U = sol.control[1:d.n, 1]
        v = X[:, 3]
        f = hcat(v .* sin.(U), -v .* cos.(U), 10.0 .* cos.(U))
        H = vec(sum(d.lam .* f, dims=2))
        Hu = d.lam[:, 1] .* v .* cos.(U) .+
             d.lam[:, 2] .* v .* sin.(U) .-
             d.lam[:, 3] .* 10.0 .* sin.(U)

        @test abs(sol.tf - 0.8164698961603185) < 1e-8
        @test maximum(abs.(sol.costate[1:d.n, :] .- d.lam)) < 1e-12
        @test maximum(abs.(sol.Hamiltonian[1:d.n] .- H)) < 1e-8
        # Mayer time objective, free final time: H = -1. The control is interior.
        @test maximum(abs.(H .+ 1.0)) < 1e-6
        @test maximum(H) - minimum(H) < 1e-6
        @test maximum(abs.(Hu)) < 1e-6
        @test all(abs.(U) .< pi / 2 - 0.1)
    end

    @testset "MoonLander: analytic bang-bang solution and complementary slackness" begin
        prob = MoonLander.build()
        res = solve(prob; tol=1e-10, initial_nodes=64, max_mesh_iter=0, max_iter=4000)
        @test res.status == :optimal

        d = pmp_single_interval_data(res)
        sol = d.sol
        X = sol.state[1:d.n, :]
        U = sol.control[1:d.n, 1]
        g = MoonLander.g
        f = hcat(X[:, 2], -g .+ U)
        H = U .+ vec(sum(d.lam .* f, dims=2))
        Hu = 1.0 .+ d.lam[:, 2]
        analytic = MoonLander.analytic_optimum()

        @test abs(res.cost - analytic.J) < 2e-3
        @test abs(sol.tf - analytic.tf) < 2e-3
        @test maximum(abs.(sol.costate[1:d.n, :] .- d.lam)) < 1e-12
        @test maximum(abs.(sol.Hamiltonian[1:d.n] .- H)) < 1e-8
        # Free final time with an autonomous Lagrangian and no terminal cost:
        # H = 0. The collocation approximation is intentionally tested loosely
        # because the optimal control is discontinuous at the switching time.
        @test maximum(abs.(H)) < 0.08
        @test maximum(H) - minimum(H) < 0.08

        # For an extremal of H = L + lambda'f, minimize over u in [0, 3]:
        # u = 0 requires H_u >= 0; u = 3 requires H_u <= 0.
        lower = findall(<(0.05), U)
        upper = findall(>(2.95), U)
        @test !isempty(lower)
        @test !isempty(upper)
        @test minimum(Hu[lower]) > 1e-3
        @test maximum(Hu[upper]) < -1e-3

        analytic_lambda_h = g / ((3.0 - g) * (analytic.tf - analytic.ts))
        @test maximum(abs.(d.lam[:, 1] .- analytic_lambda_h)) < 1e-2
        @test maximum(d.lam[:, 1]) - minimum(d.lam[:, 1]) < 1e-6
    end
end
