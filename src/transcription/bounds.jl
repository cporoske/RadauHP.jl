"""
    bounds.jl

Assemble the flat NLP decision-variable vector layout, variable bounds, and per-phase slice indices.

Per-phase decision-variable layout (column-major):
  [ state(1:nodes+1, 1:nstates) ; control(1:nodes, 1:ncontrols) ; t0 ; tf ; parameter(1:nparameters) ]
"""
module Bounds

using ..Problem: OCPProblem
using ..Sizes: PhaseSizes

export PhaseIndices, NLPBounds, get_bounds

struct PhaseIndices
    state::UnitRange{Int}
    control::UnitRange{Int}
    time::Vector{Int}          # [t0_index, tf_index]
    parameter::UnitRange{Int}
end

struct NLPBounds
    numvars::Int
    numphases::Int
    var_min::Vector{Float64}
    var_max::Vector{Float64}
    indices::Vector{PhaseIndices}
end

function get_bounds(prob::OCPProblem, ps::PhaseSizes)
    np = ps.numphases
    nodes = ps.nodes

    # Pre-calculate exact total number of decision variables
    total_vars = sum((nodes[i] + 1) * ps.nstates[i] + nodes[i] * ps.ncontrols[i] + 2 + ps.nparameters[i]
                     for i in 1:np)
    var_min = Vector{Float64}(undef, total_vars)
    var_max = Vector{Float64}(undef, total_vars)
    indices = Vector{PhaseIndices}(undef, np)

    offset = 0
    for i in 1:np
        L    = prob.limits[i]
        ns   = ps.nstates[i]
        nc   = ps.ncontrols[i]
        npar = ps.nparameters[i]
        n    = nodes[i]
        n1   = n + 1

        # 1. State bounds: (n + 1) × ns -> [initial; path; terminal]
        state_idx = (offset + 1):(offset + n1 * ns)
        @inbounds for s in 1:ns
            base = offset + (s - 1) * n1
            var_min[base + 1]  = L.state_min[s, 1]
            var_max[base + 1]  = L.state_max[s, 1]
            lo_path = L.state_min[s, 2]
            hi_path = L.state_max[s, 2]
            for k in 2:n
                var_min[base + k] = lo_path
                var_max[base + k] = hi_path
            end
            var_min[base + n1] = L.state_min[s, 3]
            var_max[base + n1] = L.state_max[s, 3]
        end
        offset += n1 * ns

        # 2. Control bounds: n × nc
        control_idx = nc > 0 ? ((offset + 1):(offset + n * nc)) : (1:0)
        @inbounds for c in 1:nc
            base = offset + (c - 1) * n
            lo_c = L.control_min[c]
            hi_c = L.control_max[c]
            for k in 1:n
                var_min[base + k] = lo_c
                var_max[base + k] = hi_c
            end
        end
        offset += n * nc

        # 3. Phase initial & terminal time bounds: [t0, tf]
        t0_idx = offset + 1
        tf_idx = offset + 2
        var_min[t0_idx] = L.time_min[1]; var_max[t0_idx] = L.time_max[1]
        var_min[tf_idx] = L.time_min[2]; var_max[tf_idx] = L.time_max[2]
        offset += 2

        # 4. Static parameter bounds
        param_idx = (offset + 1):(offset + npar)
        @inbounds for p in 1:npar
            var_min[offset + p] = L.parameter_min[p]
            var_max[offset + p] = L.parameter_max[p]
        end
        offset += npar

        indices[i] = PhaseIndices(state_idx, control_idx, [t0_idx, tf_idx], param_idx)
    end

    return NLPBounds(total_vars, np, var_min, var_max, indices)
end

end # module
