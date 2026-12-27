"""
    problem.jl

Problem definition types and user-function helpers (`OCPProblem`, `PhaseLimits`,
`PhaseGuess`, `MeshOptions`). The field layout follows the GPOPS-family `setup`
conventions (`limits`, `guess`, `funcs`, `linkages`, `mesh`, `autoscale`)
so existing formulations port over directly.
"""
module Problem

using JuMP

export OCPProblem, PhaseLimits, PhaseGuess, MeshOptions, default_mesh,
       ocp_ifelse_lt, ocp_ifelse_ge

"""
    MeshOptions(; tolerance=1e-6, max_refinements=10,
                  min_nodes_per_interval=4, max_nodes_per_interval=12,
                  initial_nodes_per_interval=5,
                  split_factor=1.2, refinement=:hp_curvature_uniform,
                  ratio_threshold=2.0, legendre_control_decay=true)

hp-adaptive mesh refinement options. Canonical `refinement` strategies:
- `:hp_curvature_uniform` (default): Darby (2011) Sec. 5.3 curvature-ratio p/h
  criterion with uniform h-subdivision.
- `:hp_curvature_cdf`: single-state curvature ratio with curvature-density CDF
  breakpoints (Darby Sec. 5.3.3, Eqs. 5-14 & 5-15).
- `:hp_curvature_cdf_multistate`: take the maximum curvature ratio over **all**
  state components, then place CDF breakpoints on the sharpest state. This
  captures C⁰ velocity corners that the integrated position state hides.
- `:hp_error_peaks`: Darby Sec. 5.2 Algorithm 1 using state-error and path
  constraint error-to-mean ratios and peak-point subdivision.
- `:p_then_h_log`: Patterson, Hager & Rao (2015) p-then-h strategy; grow degree
  by `P_q = ceil(log_{N_q}(e_max/ϵ))` when within `max_nodes_per_interval`,
  otherwise split uniformly with `N_min` nodes per interval.
- `:hp_legendre_decay_uniform`: Liu, Hager & Rao (2018) Legendre decay-rate
  criterion, uniform h-refinement, and degree reduction / interval merging.
- `:hp_legendre_decay_cdf`: the same decay-rate criterion and mesh reduction,
  with multi-state max-curvature-density CDF breakpoint placement.

Unknown strategy names throw `ArgumentError`.

When a phase supplies no initial mesh, the solver starts with one interval and
`initial_nodes_per_interval` (default 5) LGR nodes. This is intentionally below
`max_nodes_per_interval`, leaving room for p-refinement. An explicit
`solve(...; initial_nodes=...)` overrides that default.
"""
struct MeshOptions
    tolerance::Float64
    max_refinements::Int
    min_nodes_per_interval::Int
    max_nodes_per_interval::Int
    initial_nodes_per_interval::Int
    split_factor::Float64
    refinement::Symbol
    ratio_threshold::Float64
    # :hp_legendre_decay_uniform / :hp_legendre_decay_cdf: also measure the
    # Legendre decay rate of the CONTROL (after PSOPT hp_refine.cxx). Catches
    # bang-bang switches that the integrated states hide; costs a few more nodes
    # on switching intervals. Set false to judge smoothness from the states alone.
    legendre_control_decay::Bool
end

const MESH_REFINEMENT_METHODS = (
    :hp_curvature_uniform,
    :hp_curvature_cdf,
    :hp_curvature_cdf_multistate,
    :hp_error_peaks,
    :p_then_h_log,
    :hp_legendre_decay_uniform,
    :hp_legendre_decay_cdf,
)

function validate_refinement(refinement::Symbol)
    refinement in MESH_REFINEMENT_METHODS ||
        throw(ArgumentError("unknown mesh refinement strategy :$refinement; expected one of " *
                            join(string.(MESH_REFINEMENT_METHODS), ", ", " and ")))
    return refinement
end

function MeshOptions(; tolerance=1e-6, max_refinements=10,
                     min_nodes_per_interval=4, max_nodes_per_interval=12,
                     initial_nodes_per_interval=5,
                     split_factor=1.2, refinement=:hp_curvature_uniform,
                     ratio_threshold=2.0, legendre_control_decay=true)
    tolerance = Float64(tolerance)
    max_refinements = Int(max_refinements)
    min_nodes_per_interval = Int(min_nodes_per_interval)
    max_nodes_per_interval = Int(max_nodes_per_interval)
    initial_nodes_per_interval = Int(initial_nodes_per_interval)
    split_factor = Float64(split_factor)
    ratio_threshold = Float64(ratio_threshold)
    isfinite(tolerance) && tolerance > 0 ||
        throw(ArgumentError("MeshOptions.tolerance must be finite and positive; got $tolerance"))
    max_refinements >= 0 ||
        throw(ArgumentError("MeshOptions.max_refinements must be nonnegative; got $max_refinements"))
    min_nodes_per_interval >= 2 ||
        throw(ArgumentError("MeshOptions.min_nodes_per_interval must be at least 2; got $min_nodes_per_interval"))
    max_nodes_per_interval >= min_nodes_per_interval ||
        throw(ArgumentError("MeshOptions.max_nodes_per_interval must be at least min_nodes_per_interval " *
                            "($min_nodes_per_interval); got $max_nodes_per_interval"))
    min_nodes_per_interval <= initial_nodes_per_interval <= max_nodes_per_interval ||
        throw(ArgumentError("MeshOptions.initial_nodes_per_interval must lie between " *
                            "min_nodes_per_interval ($min_nodes_per_interval) and " *
                            "max_nodes_per_interval ($max_nodes_per_interval); got $initial_nodes_per_interval"))
    isfinite(split_factor) && split_factor > 0 ||
        throw(ArgumentError("MeshOptions.split_factor must be finite and positive; got $split_factor"))
    isfinite(ratio_threshold) && ratio_threshold > 0 ||
        throw(ArgumentError("MeshOptions.ratio_threshold must be finite and positive; got $ratio_threshold"))
    refinement = validate_refinement(refinement)
    return MeshOptions(tolerance, max_refinements,
                       min_nodes_per_interval, max_nodes_per_interval,
                       initial_nodes_per_interval, split_factor, refinement, ratio_threshold,
                       Bool(legendre_control_decay))
end

default_mesh() = MeshOptions()

"""
    PhaseLimits

Per-phase bounds and optional initial mesh (GPOPS-style `limits(iphase)` semantics):
- `time_min`, `time_max`: 2-vectors `[t0, tf]`
- `state_min`, `state_max`: `nstates × 3` matrices `[initial, path, terminal]`
- `control_min`, `control_max`: `ncontrols`-vectors (or empty when `ncontrols == 0`)
- `parameter_min`, `parameter_max`: `nparameters`-vectors (or empty)
- `path_min`, `path_max`: `npaths`-vectors (or empty)
- `event_min`, `event_max`: `nevents`-vectors (or empty)
- `duration_min`, `duration_max`: scalars or `nothing`
- `meshPoints`: optional user-specified mesh interval endpoints in `[-1, 1]`
- `nodesPerInterval`: optional user-specified LGR nodes per mesh interval
"""
Base.@kwdef struct PhaseLimits
    time_min::Vector{Float64}
    time_max::Vector{Float64}
    state_min::Matrix{Float64}
    state_max::Matrix{Float64}
    control_min::Vector{Float64} = Float64[]
    control_max::Vector{Float64} = Float64[]
    parameter_min::Vector{Float64} = Float64[]
    parameter_max::Vector{Float64} = Float64[]
    path_min::Vector{Float64} = Float64[]
    path_max::Vector{Float64} = Float64[]
    event_min::Vector{Float64} = Float64[]
    event_max::Vector{Float64} = Float64[]
    duration_min::Union{Nothing,Float64} = nothing
    duration_max::Union{Nothing,Float64} = nothing
    meshPoints::Vector{Float64} = Float64[]
    nodesPerInterval::Vector{Int} = Int[]
end

"""
    PhaseGuess

Per-phase initial guess (`setup.guess(iphase)`):
- `time`: vector length >= 2 (monotonic)
- `state`: `npts × nstates` matrix
- `control`: `npts × ncontrols` matrix (or `zeros(0, 0)` when `ncontrols == 0`)
- `parameter`: `nparameters`-vector (or empty)
"""
Base.@kwdef struct PhaseGuess
    time::Vector{Float64}
    state::Matrix{Float64}
    control::Matrix{Float64} = zeros(0, 0)
    parameter::Vector{Float64} = Float64[]
end

"""
    OCPProblem(; name, funcs, limits, guess, mesh, autoscale, linkages)

Top-level optimal control problem definition:
- `funcs`: NamedTuple `(dae=..., cost=..., event=..., link=...)` (`event` and `link` optional)
- `limits`: `Vector{PhaseLimits}`
- `guess`: `Vector{PhaseGuess}`
- `mesh`: `MeshOptions`
- `autoscale`: `Bool`
- `linkages`: Vector of NamedTuples `(left_phase=..., right_phase=..., min=[...], max=[...])`
"""
Base.@kwdef struct OCPProblem
    name::String = "OCP"
    funcs::NamedTuple
    limits::Vector{PhaseLimits}
    guess::Vector{PhaseGuess}
    mesh::MeshOptions = default_mesh()
    autoscale::Bool = false
    linkages::Vector{<:NamedTuple} = NamedTuple[]
end

"""
    ocp_ifelse_lt(x, thresh::Real, if_true, if_false)

Branch-free conditional compatible with both `Real` numbers and `JuMP` symbolic
expressions (used for quadrant fixes in `rv2oe` and piecewise aerodynamic tables).
"""
function ocp_ifelse_lt(x::Real, thresh::Real, if_true, if_false)
    return x < thresh ? if_true : if_false
end
function ocp_ifelse_lt(x, thresh::Real, if_true, if_false)
    return JuMP.NonlinearExpr(:ifelse, Any[JuMP.NonlinearExpr(:<, Any[x, Float64(thresh)]), if_true, if_false])
end

function ocp_ifelse_ge(x::Real, thresh::Real, if_true, if_false)
    return x >= thresh ? if_true : if_false
end
function ocp_ifelse_ge(x, thresh::Real, if_true, if_false)
    return JuMP.NonlinearExpr(:ifelse, Any[JuMP.NonlinearExpr(:>=, Any[x, Float64(thresh)]), if_true, if_false])
end
# Old names kept as aliases for one release cycle.
const gpops_ifelse_lt = ocp_ifelse_lt
const gpops_ifelse_ge = ocp_ifelse_ge

end # module
