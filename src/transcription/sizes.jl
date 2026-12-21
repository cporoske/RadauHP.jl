"""
    sizes.jl

Per-phase problem dimensions and precomputed `RPMPhaseData` operators for the current mesh.
"""
module Sizes

using ..Problem: OCPProblem
using ..LGR: RPMPhaseData, rpm

export PhaseSizes, get_sizes

struct PhaseSizes
    numphases::Int
    nstates::Vector{Int}
    ncontrols::Vector{Int}
    nparameters::Vector{Int}
    npaths::Vector{Int}
    nevents::Vector{Int}
    nodes::Vector{Int}
    nodesPerInterval::Vector{Vector{Int}}
    meshPoints::Vector{Vector{Float64}}
    rpm_data::Vector{RPMPhaseData}
    numlinkpairs::Int
    numlinks::Vector{Int}
end

function get_sizes(prob::OCPProblem, nodesPerInterval::Vector{Vector{Int}},
                   meshPoints::Vector{Vector{Float64}})
    np = length(prob.limits)
    nstates     = Vector{Int}(undef, np)
    ncontrols   = Vector{Int}(undef, np)
    nparameters = Vector{Int}(undef, np)
    npaths      = Vector{Int}(undef, np)
    nevents     = Vector{Int}(undef, np)
    nodes       = Vector{Int}(undef, np)
    rpm_data    = Vector{RPMPhaseData}(undef, np)

    for i in 1:np
        L = prob.limits[i]
        @assert size(L.state_min) == size(L.state_max) "state min/max size mismatch in phase $i"
        @assert size(L.state_min, 2) == 3 "state bounds must be nstates × 3 in phase $i"
        nstates[i]     = size(L.state_min, 1)
        ncontrols[i]   = length(L.control_min)
        nparameters[i] = length(L.parameter_min)
        npaths[i]      = length(L.path_min)
        nevents[i]     = length(L.event_min)
        nodes[i]       = sum(nodesPerInterval[i])
        rpm_data[i]    = rpm(nodesPerInterval[i], meshPoints[i])
    end

    numlinkpairs = length(prob.linkages)
    numlinks = [length(prob.linkages[k].min) for k in 1:numlinkpairs]
    return PhaseSizes(np, nstates, ncontrols, nparameters, npaths, nevents,
                      nodes, nodesPerInterval, meshPoints, rpm_data, numlinkpairs, numlinks)
end

end # module
