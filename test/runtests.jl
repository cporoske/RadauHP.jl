using Test
using Printf
using RadauHP
using CommonSolve: CommonSolve

# Include all 21 official GPOPS examples
const EXAMPLE_FILES = [
    ("brachistochrone",          "brachistochrone.jl",          :Brachistochrone),
    ("brysonDenham",             "bryson_denham.jl",            :BrysonDenham),
    ("brysonMaxrange",           "bryson_maxrange.jl",          :BrysonMaxrange),
    ("brysonMinimumClimb",       "bryson_minimum_climb.jl",     :BrysonMinimumClimb),
    ("catalystMixing",           "catalyst_mixing.jl",          :CatalystMixing),
    ("chemicalProcess",          "chemical_process.jl",         :ChemicalProcess),
    ("dynamicSoaring",           "dynamic_soaring.jl",          :DynamicSoaring),
    ("goddardRocket",            "goddard_rocket.jl",           :GoddardRocket),
    ("hohmannTransfer",          "hohmann_transfer.jl",         :HohmannTransfer),
    ("hyperSensitive",           "hyper_sensitive.jl",          :HyperSensitive),
    ("infHorizon",               "inf_horizon.jl",              :InfHorizon),
    ("launch",                   "launch.jl",                   :Launch),
    ("leeBioreactor",            "lee_bioreactor.jl",           :LeeBioreactor),
    ("linearTangentSteering",    "linear_tangent_steering.jl",  :LinearTangentSteering),
    ("minimumClimb",             "minimum_climb.jl",            :MinimumClimb),
    ("moonLander",               "moonlander.jl",               :MoonLander),
    ("orbitRaisingMaxRadius",    "orbit_raising_max_radius.jl", :OrbitRaisingMaxRadius),
    ("orbitRaisingMinTime",      "orbit_raising_min_time.jl",   :OrbitRaisingMinTime),
    ("rlvEntry",                 "rlv_entry.jl",                :RlvEntry),
    ("robotArm",                 "robot_arm.jl",                :RobotArm),
    ("tumorAntiAngiogenesis",    "tumor_anti_angiogenesis.jl",  :TumorAntiAngiogenesis),
    ("darbySmoothAnalytic",      "darby_smooth_analytic.jl",    :DarbySmoothAnalytic),
    ("dubinsMotivating",         "dubins_motivating.jl",        :DubinsMotivating),
    ("rlvEntryHeating",          "rlv_entry_heating.jl",        :RlvEntryHeating),
    ("freeFlyingRobot",          "free_flying_robot.jl",        :FreeFlyingRobot),
    ("tuberculosisModel",        "tuberculosis_model.jl",       :TuberculosisModel),
]

for (_, fname, _) in EXAMPLE_FILES
    include(joinpath(@__DIR__, "..", "examples", fname))
end

include("pmp.jl")
include("multipliers.jl")

@testset "Mesh refinement options" begin
    refinements = RadauHP.Problem.MESH_REFINEMENT_METHODS
    @test length(refinements) == 7
    for refinement in refinements
        @test MeshOptions(refinement=refinement).refinement === refinement
    end
    @test MeshOptions().refinement === :hp_curvature_uniform
    @test MeshOptions().tolerance == 1e-6
    @test MeshOptions().initial_nodes_per_interval == 5
    @test_throws ArgumentError MeshOptions(refinement=:not_a_refinement_strategy)
    @test_throws ArgumentError MeshOptions(tolerance=0.0)
    @test_throws ArgumentError MeshOptions(tolerance=NaN)
    @test_throws ArgumentError MeshOptions(max_refinements=-1)
    @test_throws ArgumentError MeshOptions(min_nodes_per_interval=1)
    @test_throws ArgumentError MeshOptions(min_nodes_per_interval=10,
                                           max_nodes_per_interval=9)
    @test_throws ArgumentError MeshOptions(initial_nodes_per_interval=3)
    @test_throws ArgumentError MeshOptions(initial_nodes_per_interval=13)
    @test_throws ArgumentError MeshOptions(split_factor=0.0)
    @test_throws ArgumentError MeshOptions(ratio_threshold=-1.0)
end

@testset "Solver configuration and diagnostics" begin
    prob = Brachistochrone.build()
    nodes_per_interval, _ = RadauHP.Solver._default_mesh(prob)
    @test nodes_per_interval == [[prob.mesh.initial_nodes_per_interval]]

    @test_throws ArgumentError solve(prob; tol=0.0, max_mesh_iter=0)
    @test_throws ArgumentError solve(prob; max_iter=-1, max_mesh_iter=0)
    @test_throws ArgumentError solve(prob; max_mesh_iter=-1)
    @test_throws ArgumentError solve(prob; initial_nodes=1, max_mesh_iter=0)
    @test_throws ArgumentError solve(prob; hessian=:unknown, max_mesh_iter=0)
    @test_throws ArgumentError solve(prob; max_mesh_iter=0,
                                     ipopt_options=(tol=1e-6,))

    res = solve(prob; tol=1e-6, initial_nodes=6, max_mesh_iter=0, max_iter=400,
                hessian=:exact, ipopt_options=(mu_strategy="adaptive",))
    @test res.status == :optimal
    entry = res.mesh_history[end]
    @test entry.iterations == res.nlp.iterations
    @test entry.num_variables == length(res.nlp.x)
    @test entry.num_constraints > 0
    @test entry.nlp_time_ms >= 0.0
    @test entry.elapsed_ms >= entry.nlp_time_ms
    @test entry.raw_status == res.nlp.raw_status

    limited = solve(prob; tol=1e-6, initial_nodes=6, max_mesh_iter=0,
                    max_iter=400, hessian=:limited_memory)
    @test limited.status == :optimal
end

@testset "RadauHP solver core — all registered examples" begin
    @testset "Core LGR Quadrature & Spectral Differentiation" begin
        @test RadauHP.solve === CommonSolve.solve
        @test hasmethod(CommonSolve.solve, Tuple{OCPProblem})
        x, w = RadauHP.LGR.get_lgr(5)
        @test isapprox(x, [-1.0, -0.7204802713, -0.1671808647, 0.4463139727, 0.8857916078]; atol=1e-9)
        @test isapprox(sum(w), 2.0; atol=1e-14)
        tau, _ = RadauHP.LGR.get_lgr(8)
        xx = [tau; 1.0]
        D = RadauHP.LGR.colloc_d(xx)
        for k in 1:6
            @test maximum(abs.(D * (xx .^ k) .- k .* (xx[1:end-1] .^ (k - 1)))) < 1e-12
        end
    end

    println("\n==============================================================================================")
    @printf("%-24s | %6s | %6s | %10s | %16s | %12s | %6s\n",
            "GPOPS Example", "Phases", "States", "Status", "Optimal Cost J*", "Max Defect", "Time")
    println("----------------------------------------------------------------------------------------------")

    for (key, _, modsym) in EXAMPLE_FILES
        @testset "$key" begin
            mod = getfield(Main, modsym)
            prob = mod.build()
            t_start = time()
            res = solve(prob; tol=1e-7, max_iter=500, max_mesh_iter=1)
            elapsed = time() - t_start
            np = length(prob.limits)
            ns = sum(size(L.state_min, 1) for L in prob.limits)
            @printf("%-24s | %6d | %6d | %10s | %16.8f | %12.3e | %5.2fs\n",
                    key, np, ns, string(res.status), res.cost, res.nlp.constraint_violation, elapsed)
            flush(stdout)
            @test res.status == :optimal
            @test isfinite(res.cost)
            @test res.nlp.constraint_violation < 1e-3
        end
    end
    println("==============================================================================================\n")
end
