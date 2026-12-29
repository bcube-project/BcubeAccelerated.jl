using Bcube
using TimerOutputs

include("../test/linear_transport_gpu.jl")
include("../test/covo_gpu.jl")

function covo_case(n)
    (; u, V, params) = CovoGpu.setup_covo(CovoGpu.backend; nx = n, ny = n)
    l = CovoGpu.residual_form(u, params)
    return () -> assemble_linear(l, V)
end

function transport_case(n)
    disable_timer!(LinearTransportGpu.to)
    problem = LinearTransportGpu.setup_transport(
        n,
        n,
        LinearTransportGpu.degree,
        LinearTransportGpu.backend,
    )
    # Exercise volume and face fluxes with a fixed nonzero state and inflow.
    fill!(problem.u.dofValues, 1.0)
    return () -> problem.assemble!(0.25)
end
