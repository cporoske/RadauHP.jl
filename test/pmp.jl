using LinearAlgebra

# Return the LGR data and the costates implied by the NLP defect multipliers for
# a one-phase problem solved on a single interval.
function pmp_single_interval_data(res)
    @assert length(res.solution) == 1
    @assert res.num_meshes == 1
    sol = only(res.solution)
    n = length(sol.time) - 1
    ns = size(sol.state, 2)
    @assert length(res.nlp.mult_g) == n * ns

    psd = RadauHP.LGR.rpm([n], [-1.0, 1.0])
    weights = psd.Weights
    diff_matrix = Matrix(psd.D)
    multipliers = reshape(res.nlp.mult_g, n, ns)
    costate_nodes = multipliers ./ weights
    costate_terminal = vec(transpose(diff_matrix[:, end]) * multipliers)
    return (; sol, n, ns, weights, diff_matrix, multipliers,
              costate_nodes, costate_terminal)
end

@testset "PMP costate mapping and optimality conditions" begin
    @testset "DarbySmoothAnalytic: closed-form state, control, and costate" begin
        prob = DarbySmoothAnalytic.build()
        n_nodes = 32
        res = solve(prob; tol=1e-12, initial_nodes=n_nodes, max_mesh_iter=0, max_iter=3000)
        @test res.status == :optimal

        data = pmp_single_interval_data(res)
        @test data.n == n_nodes
        (; sol, n, weights, diff_matrix, multipliers, costate_nodes) = data
        horizon = sol.tf - sol.t0

        y_all = sol.state[:, 1]
        y_nodes = @view y_all[1:n]
        u_nodes = sol.control[1:n, 1]
        state_multipliers = multipliers[:, 1]
        costate_from_multipliers = costate_nodes[:, 1]
        solution_costate = sol.costate[:, 1]
        terminal_costate_from_multipliers = data.costate_terminal[1]
        analytic = DarbySmoothAnalytic.exact_solution(sol.time)

        @test abs(res.cost - analytic.J) < 1e-9
        @test maximum(abs.(y_all .- analytic.y)) < 1e-5
        @test maximum(abs.(u_nodes .- analytic.u[1:n])) < 1e-4
        @test maximum(abs.(costate_from_multipliers .- analytic.costate[1:n])) < 1e-4
        @test abs(terminal_costate_from_multipliers - analytic.costate[end]) < 1e-7

        # Regression for the sign of the transformed-adjoint map.
        @test maximum(abs.(solution_costate[1:n] .- costate_from_multipliers)) < 1e-12
        @test abs(solution_costate[end] - terminal_costate_from_multipliers) < 1e-12

        control_stationarity = u_nodes .+ 2 .* costate_from_multipliers .* sqrt.(y_nodes)
        hamiltonian = 0.5 .* (y_nodes .+ u_nodes .^ 2) .+
                      costate_from_multipliers .* (2 .* y_nodes .+ 2 .* u_nodes .* sqrt.(y_nodes))
        @test maximum(abs.(control_stationarity)) < 1e-8
        @test maximum(abs.(sol.Hamiltonian[1:n] .- hamiltonian)) < 1e-8
        @test maximum(hamiltonian) - minimum(hamiltonian) < 1e-3

        # Full KKT residuals at the free interior state nodes. Both endpoint
        # states are fixed by variable bounds whose multipliers are not stored
        # in NLPResult, so only nodes 2:n are checked here.
        state_stationarity_residual = [
            (horizon / 2) * weights[j] * 0.5 -
            dot(diff_matrix[:, j], state_multipliers) +
            (horizon / 2) * state_multipliers[j] *
            (2 + u_nodes[j] / sqrt(y_nodes[j]))
            for j in 1:n
        ]
        control_stationarity_residual =
            (horizon / 2) .* (weights .* u_nodes .+
                              state_multipliers .* (2 .* sqrt.(y_nodes)))
        @test maximum(abs.(state_stationarity_residual[2:n])) < 1e-8
        @test maximum(abs.(control_stationarity_residual)) < 1e-8
    end

    @testset "DubinsMotivating: free-time transversality on an active control bound" begin
        prob = DubinsMotivating.build()
        n_nodes = 24
        res = solve(prob; tol=1e-10, initial_nodes=n_nodes, max_mesh_iter=0, max_iter=3000)
        @test res.status == :optimal

        data = pmp_single_interval_data(res)
        @test data.n == n_nodes
        (; sol, n, costate_nodes) = data
        states = sol.state[1:n, :]
        controls = sol.control[1:n, 1]
        dynamics = hcat(cos.(states[:, 3]), sin.(states[:, 3]), controls)
        hamiltonian = vec(sum(costate_nodes .* dynamics, dims=2))

        @test abs(sol.tf - 2 * pi) < 1e-6
        @test maximum(abs.(controls .- 1.0)) < 1e-6
        @test maximum(abs.(sol.costate[1:n, :] .- costate_nodes)) < 1e-12
        @test maximum(abs.(sol.Hamiltonian[1:n] .- hamiltonian)) < 1e-8
        # Mayer time objective, free final time: H = -1; u = 1 is at its upper
        # bound, so minimization requires H_u = λ_θ <= 0.
        @test maximum(abs.(hamiltonian .+ 1.0)) < 1e-6
        @test maximum(hamiltonian) - minimum(hamiltonian) < 1e-6
        control_stationarity = costate_nodes[:, 3]
        @test maximum(control_stationarity) < -0.1
    end

    @testset "Brachistochrone: free-time transversality with interior control" begin
        prob = Brachistochrone.build()
        n_nodes = 32
        res = solve(prob; tol=1e-10, initial_nodes=n_nodes, max_mesh_iter=0, max_iter=3000)
        @test res.status == :optimal

        data = pmp_single_interval_data(res)
        @test data.n == n_nodes
        (; sol, n, costate_nodes) = data
        states = sol.state[1:n, :]
        u_nodes = sol.control[1:n, 1]
        speed = states[:, 3]
        dynamics = hcat(speed .* sin.(u_nodes), -speed .* cos.(u_nodes),
                        10.0 .* cos.(u_nodes))
        hamiltonian = vec(sum(costate_nodes .* dynamics, dims=2))
        control_stationarity =
            costate_nodes[:, 1] .* speed .* cos.(u_nodes) .+
            costate_nodes[:, 2] .* speed .* sin.(u_nodes) .-
            costate_nodes[:, 3] .* 10.0 .* sin.(u_nodes)

        @test abs(sol.tf - 0.8164698961603185) < 1e-8
        @test maximum(abs.(sol.costate[1:n, :] .- costate_nodes)) < 1e-12
        @test maximum(abs.(sol.Hamiltonian[1:n] .- hamiltonian)) < 1e-8
        # Mayer time objective, free final time: H = -1. The control is interior.
        @test maximum(abs.(hamiltonian .+ 1.0)) < 1e-6
        @test maximum(hamiltonian) - minimum(hamiltonian) < 1e-6
        @test maximum(abs.(control_stationarity)) < 1e-6
        @test all(abs.(u_nodes) .< pi / 2 - 0.1)
    end

    @testset "MoonLander: analytic bang-bang solution and complementary slackness" begin
        prob = MoonLander.build()
        n_nodes = 64
        res = solve(prob; tol=1e-10, initial_nodes=n_nodes, max_mesh_iter=0, max_iter=4000)
        @test res.status == :optimal

        data = pmp_single_interval_data(res)
        @test data.n == n_nodes
        (; sol, n, costate_nodes) = data
        states = sol.state[1:n, :]
        u_nodes = sol.control[1:n, 1]
        gravity = MoonLander.g
        dynamics = hcat(states[:, 2], -gravity .+ u_nodes)
        hamiltonian = u_nodes .+ vec(sum(costate_nodes .* dynamics, dims=2))
        control_stationarity = 1.0 .+ costate_nodes[:, 2]
        analytic = MoonLander.analytic_optimum()

        @test abs(res.cost - analytic.J) < 2e-3
        @test abs(sol.tf - analytic.tf) < 2e-3
        @test maximum(abs.(sol.costate[1:n, :] .- costate_nodes)) < 1e-12
        @test maximum(abs.(sol.Hamiltonian[1:n] .- hamiltonian)) < 1e-8
        # Free final time with an autonomous Lagrangian and no terminal cost:
        # H = 0. The collocation approximation is intentionally tested loosely
        # because the optimal control is discontinuous at the switching time.
        @test maximum(abs.(hamiltonian)) < 0.08
        @test maximum(hamiltonian) - minimum(hamiltonian) < 0.08

        # For an extremal of H = L + λᵀf, minimize over u in [0, 3]:
        # u = 0 requires H_u >= 0; u = 3 requires H_u <= 0.
        lower_nodes = findall(<(0.05), u_nodes)
        upper_nodes = findall(>(2.95), u_nodes)
        @test !isempty(lower_nodes)
        @test !isempty(upper_nodes)
        @test minimum(control_stationarity[lower_nodes]) > 1e-3
        @test maximum(control_stationarity[upper_nodes]) < -1e-3

        analytic_costate_h = gravity / ((3.0 - gravity) * (analytic.tf - analytic.ts))
        @test maximum(abs.(costate_nodes[:, 1] .- analytic_costate_h)) < 1e-2
        @test maximum(costate_nodes[:, 1]) - minimum(costate_nodes[:, 1]) < 1e-6
    end
end
