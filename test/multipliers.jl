@testset "Structured KKT multipliers" begin
    @testset "control-bound multipliers and weighted KKT" begin
        # DubinsMotivating: u = 1 is active at its upper bound.
        res = solve(DubinsMotivating.build(); tol=1e-10, initial_nodes=24,
                    max_mesh_iter=0, max_iter=3000)
        @test res.status == :optimal
        m = res.multipliers
        sol = res.solution[1]
        n = length(sol.time) - 1
        w = RadauHP.LGR.rpm([n], [-1.0, 1.0]).Weights
        horizon = sol.tf - sol.t0
        stationarity = sol.costate[1:n, 3]
        signed_dual = m.control.lower[1][:, 1] .- m.control.upper[1][:, 1]
        @test maximum(abs.(signed_dual .- 0.5 * horizon .* w .* stationarity)) < 1e-8
        @test maximum(m.control.upper[1]) > 1e-4
        @test maximum(abs.(m.control.lower[1])) < 1e-12

        # MoonLander: both lower and upper control bounds are active.
        res = solve(MoonLander.build(); tol=1e-10, initial_nodes=64,
                    max_mesh_iter=0, max_iter=4000)
        @test res.status == :optimal
        m = res.multipliers
        sol = res.solution[1]
        n = length(sol.time) - 1
        w = RadauHP.LGR.rpm([n], [-1.0, 1.0]).Weights
        horizon = sol.tf - sol.t0
        u = sol.control[1:n, 1]
        stationarity = 1.0 .+ sol.costate[1:n, 2]
        signed_dual = m.control.lower[1][:, 1] .- m.control.upper[1][:, 1]
        @test maximum(abs.(signed_dual .- 0.5 * horizon .* w .* stationarity)) < 1e-8
        lower_nodes = findall(<(0.05), u)
        upper_nodes = findall(>(2.95), u)
        @test !isempty(lower_nodes)
        @test !isempty(upper_nodes)
        @test maximum(m.control.lower[1][lower_nodes, 1]) > 1e-4
        @test maximum(m.control.upper[1][upper_nodes, 1]) > 1e-4
        @test maximum(m.control.upper[1][lower_nodes, 1]) < 1e-12
        @test maximum(m.control.lower[1][upper_nodes, 1]) < 1e-12
    end

    @testset "state-bound multipliers" begin
        res = solve(BrysonDenham.build(); max_mesh_iter=0)
        @test res.status == :optimal
        m = res.multipliers
        sol = res.solution[1]
        n = length(sol.time) - 1
        x1 = sol.state[1:n, 1]
        lower_dual = m.state.lower[1][1:n, 1]
        upper_dual = m.state.upper[1][1:n, 1]
        interior = 2:n
        @test any(>(1e-4), upper_dual[interior])
        @test maximum(abs.(upper_dual[interior] .* (BrysonDenham.L_MAX .- x1[interior]))) < 1e-6
        @test maximum(lower_dual[interior]) < 1e-5
    end

    @testset "path multipliers and complementarity" begin
        res = solve(FreeFlyingRobot.build(); max_mesh_iter=0)
        @test res.status == :optimal
        m = res.multipliers
        sol = res.solution[1]
        n = length(sol.time) - 1
        path_value = sol.path[1:n, :]
        lower_dual = m.path.lower[1]
        upper_dual = m.path.upper[1]
        @test size(lower_dual) == (n, 2)
        @test size(upper_dual) == (n, 2)
        @test maximum(upper_dual) > 1e-3
        @test maximum(lower_dual) > 1e-3
        @test maximum(abs.(lower_dual .* path_value)) < 1e-6
        @test maximum(abs.(upper_dual .* (1.0 .- path_value))) < 1e-6

        # This example also has autoscale=true, so the row scaling must be removed.
        res = solve(RlvEntryHeating.build(); max_mesh_iter=0)
        @test res.status == :optimal
        prob = RlvEntryHeating.build()
        qmax = prob.limits[1].path_max[1]
        m = res.multipliers
        sol = res.solution[1]
        n = length(sol.time) - 1
        path_value = sol.path[1:n, 1]
        @test maximum(m.path.upper[1]) > 1e-5
        @test maximum(abs.(m.path.upper[1][:, 1] .* (qmax .- path_value))) < 1e-6
    end

    @testset "event, time, parameter, duration, and linkage multipliers" begin
        res = solve(DynamicSoaring.build(); max_mesh_iter=0)
        @test res.status == :optimal
        m = res.multipliers
        @test length(m.event.lower[1]) == 3
        @test length(m.event.upper[1]) == 3
        @test length(m.time.lower[1]) == 2
        @test length(m.time.upper[1]) == 2
        @test length(m.parameter.lower[1]) == 1
        @test length(m.parameter.upper[1]) == 1
        event_net = m.event.lower[1] .- m.event.upper[1]
        @test count(value -> abs(value) > 1e-4, event_net) >= 2

        res = solve(GoddardRocket.build(); max_mesh_iter=0)
        @test res.status == :optimal
        m = res.multipliers
        @test length(m.state.lower) == 3
        @test length(m.control.lower) == 3
        @test length(m.duration.lower) == 3
        @test length(m.duration.upper) == 3
        @test length(m.linkage.time) == 2
        @test length(m.linkage.lower) == 2
        @test length(m.linkage.lower[1]) == 3
        @test length(m.linkage.lower[2]) == 3
        @test maximum(abs.(m.linkage.time)) > 1e-9
        @test maximum(abs.(m.linkage.lower[1] .- m.linkage.upper[1])) > 1e-2
        @test all(isfinite, m.linkage.time)

        for result in (res,)
            for group in (result.multipliers.state, result.multipliers.control,
                          result.multipliers.path, result.multipliers.time,
                          result.multipliers.parameter, result.multipliers.event)
                for side in (group.lower, group.upper)
                    @test all(values -> all(value -> isfinite(value) && value >= 0.0, values), side)
                end
            end
            @test all(value -> isfinite(value) && value >= 0.0, result.multipliers.duration.lower)
            @test all(value -> isfinite(value) && value >= 0.0, result.multipliers.duration.upper)
            for pair in 1:length(result.multipliers.linkage.lower)
                @test all(value -> isfinite(value) && value >= 0.0,
                          result.multipliers.linkage.lower[pair])
                @test all(value -> isfinite(value) && value >= 0.0,
                          result.multipliers.linkage.upper[pair])
            end
        end
    end
end
