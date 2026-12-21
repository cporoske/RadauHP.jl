"""
    problem.jl

Problem definition types and user-function helpers (`OCPProblem`, `PhaseLimits`,
`PhaseGuess`, `MeshOptions`). The field layout follows the GPOPS-family `setup`
conventions (`limits`, `guess`, `funcs`, `linkages`, `mesh`, `autoscale`, `derivatives`)
so existing formulations port over directly.
"""
module Problem

using JuMP

export OCPProblem, PhaseLimits, PhaseGuess, MeshOptions, default_mesh,
       ocp_ifelse_lt, ocp_ifelse_ge

"""
    MeshOptions(; tolerance=1e-3, iteration=10, nodes_min=4, nodes_max=12,
                  splitmult=1.2, method=:hp_curvature, rho=2.0)

hp-adaptive mesh refinement options:
- `method`:
  - `:hp_curvature` (default, alias `:hp_gpops1`): Darby (2011) Sec. 5.3 curvature-ratio p/h criterion with uniform h-subdivision
  - `:hp_darby2_cdf`:         Darby Sec. 5.3 verbatim (`whichstate` curvature + Eqs. 5-14 & 5-15 curvature-density CDF breakpoints)
  - `:hp_darby2_cdf_maxcurv`: Enhanced Sec. 5.3 (max curvature-ratio across ALL state components to capture C⁰ velocity corners + CDF breakpoints)
  - `:hp_residual_peak` (alias `:hp_darby1`): Darby Sec. 5.2 Algorithm 1 (state error + path constraint violation, β_i = e_i/ē < ρ, peak-point subdivision)
  - `:ph_log` (alias `:ph_patterson`): Patterson (2015) p-then-h (`P_q = ceil(log_{N_q}(e_max/ϵ))`, split into `B_q = max(ceil(Ñ_q/N_min), 2)` subintervals of degree `N_min`)
  - `:hp_legendre_decay` (alias `:hp_legendre`): Liu, Hager & Rao (2018) decay rate `σ` of Legendre coefficients (`σ > σ̄` -> p-refine; else h-refine) + degree reduction & interval merging
  - `:hp_legendre_curvature` (alias `:hp_legendre_cdf`): Liu (2018) decay-rate criterion + multi-state max-curvature-density CDF breakpoint placement
"""
Base.@kwdef struct MeshOptions
    tolerance::Float64 = 1e-3
    iteration::Int = 10
    nodes_min::Int = 4
    nodes_max::Int = 12
    splitmult::Float64 = 1.2
    method::Symbol = :hp_curvature
    rho::Float64 = 2.0
    # :hp_legendre_decay / :hp_legendre_curvature: also measure the Legendre decay rate of the
    # CONTROL (after PSOPT hp_refine.cxx). Catches bang-bang switches that the (integrated) states
    # hide; costs a few more nodes on switching intervals. Set false to judge smoothness from the
    # states alone (Liu 2018).
    legendre_control_decay::Bool = true
end

# Canonical names for the mesh-refinement strategies; older aliases are resolved in Refine.
const MESH_METHOD_ALIASES = Dict{Symbol,Symbol}(
    :hp_gpops1      => :hp_curvature,
    :hp_darby1      => :hp_residual_peak,
    :ph_patterson   => :ph_log,
    :hp_legendre    => :hp_legendre_decay,
    :hp_legendre_cdf => :hp_legendre_curvature,
)
canonical_method(m::Symbol) = get(MESH_METHOD_ALIASES, m, m)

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
    OCPProblem(; name, funcs, limits, guess, mesh, derivatives, autoscale, linkages)

Top-level optimal control problem definition:
- `funcs`: NamedTuple `(dae=..., cost=..., event=..., link=...)` (`event` and `link` optional)
- `limits`: `Vector{PhaseLimits}`
- `guess`: `Vector{PhaseGuess}`
- `mesh`: `MeshOptions`
- `derivatives`: `:finite_difference` | `:forward_ad` | `:complex`
- `autoscale`: `Bool`
- `linkages`: Vector of NamedTuples `(left_phase=..., right_phase=..., min=[...], max=[...])`
"""
Base.@kwdef struct OCPProblem
    name::String = "OCP"
    funcs::NamedTuple
    limits::Vector{PhaseLimits}
    guess::Vector{PhaseGuess}
    mesh::MeshOptions = default_mesh()
    derivatives::Symbol = :finite_difference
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
