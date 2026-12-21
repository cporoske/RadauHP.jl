"""
    microbench.jl

Micro-benchmarks of the solver core (LGR matrix build, transcription, DAE
evaluation, end-to-end solve). Pure Julia, single-threaded, after JIT warm-up,
over the registered examples:
1. LGR / RPM composite differentiation & integration matrix build (`rpm(4x12)`)
2. Problem transcription & setup (`get_sizes` + `get_bounds` + `rpm` + `get_guess`)
3. Single DAE evaluation (`dae(sol)` at all collocation points)
4. Complete end-to-end NLP solve (`solve(prob)` including JuMP reverse-mode AD,
   Ipopt interior-point linear solver, and PMP costate/Hamiltonian recovery).
"""

using RadauHP
using Printf

const ALL_PROBS = [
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
]

for (_, f, _) in ALL_PROBS
    include(joinpath(@__DIR__, "..", "examples", f))
end

# 1. Warm up & benchmark LGR.rpm(4x12)
RadauHP.LGR.rpm([12, 12, 12, 12], [-1.0, -0.5, 0.0, 0.5, 1.0])
t0 = time_ns()
for _ in 1:500
    RadauHP.LGR.rpm([12, 12, 12, 12], [-1.0, -0.5, 0.0, 0.5, 1.0])
end
t_rpm_ms = (time_ns() - t0) / 500 / 1e6
@printf("\nLGR + RPM Composite Matrix Build (4 intervals x 12 nodes): %.4f ms (vs Octave 18.68 ms -> %.1fx speedup)\n\n",
        t_rpm_ms, 18.6764 / t_rpm_ms)

# One-time session JIT warmup
solve(Brachistochrone.build(); tol=1e-6, initial_nodes=6, max_mesh_iter=0)

println("=====================================================================================================")
@printf("%-22s | %10s | %12s | %14s | %16s\n",
        "GPOPS Example", "Setup (ms)", "1 DAE (us)", "Warm Solve(ms)", "Optimal Cost J*")
println("-----------------------------------------------------------------------------------------------------")

for (nm, _, modsym) in ALL_PROBS
    prob = getfield(Main, modsym).build()
    solve(prob; tol=1e-7, max_mesh_iter=0, max_iter=400)

    npi, mp = RadauHP.Solver._default_mesh(prob)
    t_s0 = time_ns()
    for _ in 1:50
        ps = RadauHP.Sizes.get_sizes(prob, npi, mp)
        b  = RadauHP.Bounds.get_bounds(prob, ps)
        x0 = RadauHP.Guess.get_guess(prob, ps)
    end
    t_setup_ms = (time_ns() - t_s0) / 50 / 1e6

    t_e0 = time_ns()
    res = solve(prob; tol=1e-7, max_mesh_iter=0, max_iter=400)
    t_solve_ms = (time_ns() - t_e0) / 1e6

    sol_s = res.solution[1]
    n_pts = size(sol_s.state, 1) - 1
    U_s = size(sol_s.control, 2) > 0 ? sol_s.control[1:n_pts, :] : zeros(0, 0)
    t_f0 = time_ns()
    for _ in 1:500
        prob.funcs.dae((time=sol_s.time[1:n_pts], state=sol_s.state[1:n_pts, :],
                        control=U_s, parameter=sol_s.parameter, phase=1))
    end
    t_dae_us = (time_ns() - t_f0) / 500 / 1e3

    @printf("%-22s | %10.3f | %12.2f | %14.2f | %16.8f\n",
            nm, t_setup_ms, t_dae_us, t_solve_ms, res.cost)
    flush(stdout)
end
println("=====================================================================================================")
