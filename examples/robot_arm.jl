"""
Robot Arm Rotation Problem (GPOPS example `robotArm`, COPS benchmark).
"""
module RobotArm

using RadauHP

const L = 5.0

function dae(sol)
    x = sol.state
    u = sol.control
    Iphi   = ((L .- x[:, 1]) .^ 3 .+ x[:, 1] .^ 3) ./ 3.0
    Itheta = Iphi .* sin.(x[:, 5]) .^ 2
    x1dot = x[:, 2]
    x2dot = u[:, 1] ./ L
    x3dot = x[:, 4]
    x4dot = u[:, 2] ./ Itheta
    x5dot = x[:, 6]
    x6dot = u[:, 3] ./ Iphi
    return hcat(x1dot, x2dot, x3dot, x4dot, x5dot, x6dot)
end

function cost(sol)
    return sol.terminal.time, zeros(size(sol.time))
end

function build()
    x10 = 4.5; x1f = 4.5
    x20 = 0.0; x2f = 0.0
    x30 = 0.0; x3f = 2*pi/3
    x40 = 0.0; x4f = 0.0
    x50 = pi/4; x5f = pi/4
    x60 = 0.0; x6f = 0.0
    limits = [PhaseLimits(
        meshPoints = [-1.0, 1.0],
        nodesPerInterval = [10],
        time_min = [0.0, 0.1], time_max = [0.0, 10.0],
        state_min = [
            x10   0.0    x1f;
            x20 -10.0*L  x2f;
            x30  -pi     x3f;
            x40 -50.0    x4f;
            x50   1e-3   x5f;
            x60 -50.0    x6f
        ],
        state_max = [
            x10   L      x1f;
            x20  10.0*L  x2f;
            x30   pi     x3f;
            x40  50.0    x4f;
            x50   pi     x5f;
            x60  50.0    x6f
        ],
        control_min = [-1.0, -1.0, -1.0],
        control_max = [ 1.0,  1.0,  1.0],
    )]
    guess = [PhaseGuess(
        time = [0.0, 9.0],
        state = [x10 x20 x30 x40 x50 x60; x1f x2f x3f x4f x5f x6f],
        control = [0.0 0.0 0.0; 0.0 0.0 0.0],
    )]
    return OCPProblem(
        name = "Robot-Arm-Rotation",
        funcs = (dae = dae, cost = cost),
        limits = limits,
        guess = guess,
        mesh = MeshOptions(tolerance = 1e-6, max_refinements = 8, min_nodes_per_interval = 4, max_nodes_per_interval = 12),
    )
end

end # module


# ---------------------------------------------------------------------------
# Direct-execution guard: `julia --project=. examples/robot_arm.jl` solves and prints the result;
# including this file from another script (such as test/runtests.jl) does not trigger it.
# ---------------------------------------------------------------------------
if abspath(PROGRAM_FILE) == @__FILE__
    using RadauHP
    prob = RobotArm.build()
    res = solve(prob)
    println("="^60)
    println("Example : RobotArm")
    println("Status  : ", res.status)
    println("Cost J* : ", res.cost)
    println("Meshes  : ", res.num_meshes, "  (converged = ", res.converged, ")")
    println("Max defect residual : ", res.nlp.constraint_violation)
    println("="^60)
end
